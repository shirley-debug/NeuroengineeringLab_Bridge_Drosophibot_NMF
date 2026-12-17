"""
servo_stage_sweep.py

Sweep of servo gain and damping on the chosen IK plan (run D of compare_ik.py), torque limits ON
(MX-28 2.5, XM540 10.6 N m; they are the hardware's, not tuned). Scored on the same metrics as
every other stage, per setting:
  M1 claw   fly vs simulation, from the leg base, mean over legs (mm)
  M2 stance share of the fly's stance with the foot down / share of its swing with the foot
            down (drag), mean over legs; hind-leg swing contact
  M3 plane  leg plane error of the simulation, mid and hind legs (deg)
  M4 track  worst joint's RMS plan-vs-real angle (deg)
  M5 limit  share of time a joint is at its torque limit (worst joint; mean over joints)
  M6 sink   body lower than with ideal servos (%), and forward travel over the clip (mm)

Two one-at-a-time sweeps around the servos as built (the XM540, CTr, is the other servo type):
  MX-28 (TrF, FTi, front ThC)  gain 8.4-48 N m/rad x damping 0.41-2 N m s/rad
  XM540 (CTr)                  gain 49-150 x damping 3.37-6.7
Writes outputs/servo_sweep_stage.csv.

Part C (--mx-fixed): every MX-28 held at the gain the robot can take (P 2000 = 8.4 x 2000/850 = 19.8 N m/rad
if stiffness scales with P), sweeping only the XM540 gain: is a stiffer XM540 still worth it?

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_b_retargeting/servo_stage_sweep.py
    .venv/bin/python shirley-testing/part_b_retargeting/servo_stage_sweep.py --mx-fixed 19.8 --slow 30
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import argparse
import csv
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PATHS.PART_B, "quickik"))
import compare_mappings as cm                                   # noqa: E402
import compare_ik as ci                                         # noqa: E402
from compare_mappings import LEG_ORDER, LEGS, limit_of, resample, leg_plane_angle   # noqa: E402

PLAN = os.path.join(PATHS.OUTPUTS, "compare_ik", "quickik2_claw3_dofs.npz")
OUT_CSV = os.path.join(PATHS.OUTPUTS, "servo_sweep_stage.csv")
MX_GAIN, MX_DAMP = [8.4, 12, 16, 24, 32, 48], [0.41, 1.0, 2.0]
XM_GAIN, XM_DAMP = [49, 75, 100, 150], [3.37, 6.7]
G = {}


def setup():
    fly, fps = cm.fly_points()
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        R1 = cm.retarget("cad", fly, fps)
    fk_all, lo, hi = ci.make_fk(R1["dofs"])
    theta = np.clip(savgol_filter(np.load(PLAN)["dof_values"], int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)
    G.update(fps=fps, R0=dict(theta=theta, dofs=R1["dofs"], x=R1["x"], x_ik=fk_all(theta), scale=R1["scale"]))
    G["stance"] = {l: cm.fly_stance(l) for l in LEGS}


def metrics(S):
    R0, t_plan = G["R0"], S["t_plan"]
    rel = lambda P: P - P[:, :1]
    claw, plane, down, up = [], [], [], []
    hind_up = []
    for l in LEG_ORDER:
        xr = resample(S["t"], rel(S["xr"][l]), t_plan)
        ok = np.isfinite(R0["x"][l]).all(axis=(1, 2))
        claw.append(np.median(np.linalg.norm(rel(R0["x"][l]) - xr, axis=2)[ok][:, 4]) * 1000)
        if l[1] != "f":
            a_sim = leg_plane_angle(resample(S["t"], S["xr"][l], t_plan), l[0] == "r")
            plane.append(np.nanmean(np.abs(a_sim - leg_plane_angle(R0["x"][l], l[0] == "r"))))
        touch = S["touch"][:, LEG_ORDER.index(l)]
        fd = resample(t_plan, G["stance"][l], S["t"])
        down.append(touch[fd].mean())
        up.append(touch[~fd].mean())
        if l[1] == "h":
            hind_up.append(touch[~fd].mean())
    err = np.degrees(np.sqrt(np.mean((S["plan"] - S["real"]) ** 2, axis=0)))
    lim = np.array([limit_of(d) for d in S["dofs"]])
    at = np.mean(np.abs(S["torque"]) >= 0.98 * lim, axis=0)
    return dict(claw_mm=np.mean(claw), stance=np.mean(down), swing=np.mean(up), hind_swing=np.mean(hind_up),
                plane_mh_deg=np.mean(plane), track_worst_deg=err.max(), track_mean_deg=err.mean(),
                at_limit_worst=at.max(), at_limit_mean=at.mean(),
                height_mm=float(np.median(S["torso"][:, 3]) * 1000), forward_mm=float(S["torso"][-1, 1] * 1000))


def run(job):
    name, cfg, slow = job
    if slow:                                     # robot time / fly time (each worker process sets its own)
        cm.ROBOT_STEP_S = cm.FLY_STEP_S * slow
    if not G:
        setup()
    S = cm.simulate("cad", G["R0"], G["fps"], servo=cfg)
    return dict(name=name, **{k: cfg.get(k) for k in ("mx_kp", "mx_d", "xm_kp", "xm_d")}, **metrics(S))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow", type=float, default=None, help="robot time / fly time (default 22.2, the report)")
    ap.add_argument("--mx-fixed", type=float, default=None, metavar="KP",
                    help="Part C: hold every MX-28 at this gain (damping 0.41) and sweep only the XM540 gain")
    ap.add_argument("--xm", type=float, nargs="+", default=[49, 75, 100, 150, 200, 300])
    a = ap.parse_args()
    global OUT_CSV
    if a.mx_fixed:
        jobs = [("ideal", "perfect"), ("as built", {}),
                ("stiffest 48/150", dict(mx_kp=48, mx_d=0.41, xm_kp=150, xm_d=3.37))]
        jobs += [(f"MX {a.mx_fixed:g} + XM {kp:g}", dict(mx_kp=a.mx_fixed, mx_d=0.41, xm_kp=kp, xm_d=3.37)) for kp in a.xm]
        OUT_CSV = OUT_CSV.replace(".csv", f"_mx{a.mx_fixed:g}" + (f"_slow{a.slow:g}" if a.slow else "") + ".csv")
    else:
        jobs = [("ideal", "perfect"), ("as built", {})]
        jobs += [(f"MX {kp:g}/{d:g}", dict(mx_kp=kp, mx_d=d)) for kp, d in itertools.product(MX_GAIN, MX_DAMP) if (kp, d) != (8.4, 0.41)]
        jobs += [(f"XM {kp:g}/{d:g}", dict(xm_kp=kp, xm_d=d)) for kp, d in itertools.product(XM_GAIN, XM_DAMP) if (kp, d) != (49, 3.37)]
        if a.slow:
            OUT_CSV = OUT_CSV.replace(".csv", f"_slow{a.slow:g}.csv")
    jobs = [(n, c if isinstance(c, dict) else {**cm.SERVOS[c]}, a.slow) for n, c in jobs]
    with ProcessPoolExecutor(min(len(jobs), 8)) as ex:
        res = list(ex.map(run, jobs))
    ref = res[0]["height_mm"]
    for r in res:
        r["sink"] = (ref - r["height_mm"]) / ref
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    print(f"{'setting':18s} {'claw':>5s} {'stance':>6s} {'swing':>6s} {'hindSw':>6s} {'plane':>5s} {'track':>5s} {'@limit':>12s} {'sink':>6s} {'fwd':>6s}")
    print(f"{'':18s} {'mm':>5s} {'':>6s} {'':>6s} {'':>6s} {'deg':>5s} {'deg':>5s} {'worst/mean':>12s} {'':>6s} {'mm':>6s}")
    for r in res:
        print(f"{r['name']:18s} {r['claw_mm']:5.0f} {r['stance']:6.0%} {r['swing']:6.0%} {r['hind_swing']:6.0%} {r['plane_mh_deg']:5.0f} "
              f"{r['track_worst_deg']:5.1f} {r['at_limit_worst']:6.0%}/{r['at_limit_mean']:4.0%} {r['sink']:6.1%} {r['forward_mm']:6.0f}")
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
