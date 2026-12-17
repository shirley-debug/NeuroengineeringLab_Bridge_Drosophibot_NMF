"""
knee48_stage.py   (Part C: the plan and simulation for the real robot, Dec 2026)

On the robot (Dec 7) both hind knees (FTi_hind1/2) fold only to about -50 deg, while the model
allowed -61 (widened from the tibia's +-45 because the solver gaits needed it). Clarus agreed to
-48 deg as the hind FTi limit. This stage:

  1. re-solves plan D (QuickIK 2, claw x3, same targets) with the hind FTi lower limit at -48 deg,
     so the other joints make up for the knee (instead of the plain clamp run_robot.py applies);
  2. simulates it at the robot's speed (30x) and real gains: MX-28 19.8 N m/rad (P 2000, if
     stiffness scales with P: 8.4 x 2000/850), XM540 at P 2449, 3000, 4000, 5000
     (= 150, 184, 245, 306 N m/rad, 49 x P/800), hind FTi range -48 in the model too;
  3. adds references: plan D clamped at -48 (what the robot played on Dec 7) and plan D unclamped
     (-61) at the same gains, and the re-solved plan on ideal servos.

Writes outputs/knee48/quickik2_claw3_knee48_dofs.npz (the new plan; part_c_real_robot/export_plan.py
--knee48 turns it into robot goals) and outputs/knee48/summary.csv.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_c_real_robot/knee48_stage.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PATHS.PART_B, "quickik"))
import compare_mappings as cm                                   # noqa: E402
import compare_ik as ci                                         # noqa: E402
import servo_stage_sweep as sw                                  # noqa: E402

OUT = os.path.join(PATHS.OUTPUTS, "knee48")
KNEE_LO = np.radians(-48.0)
HIND_KNEES = ("FTi_hind1", "FTi_hind2")
SLOW = 30.0
MX_KP, MX_D, XM_D = 19.8, 0.41, 3.37
XM_P = [2449, 3000, 4000, 5000]
xm_kp = lambda p: 49.0 * p / 800                                  # P -> N m/rad, scaled from the as-built 49 at 800
PLAN_D = os.path.join(PATHS.OUTPUTS, "compare_ik", "quickik2_claw3_dofs.npz")
PLAN_NEW = os.path.join(OUT, "quickik2_claw3_knee48_dofs.npz")


def smooth_clip(Q, fps, lo, hi):
    return np.clip(savgol_filter(Q, int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)


def solve():
    """Re-solve plan D with the hind FTi lower limit at -48 deg (QuickIK 2, in its own Python)."""
    os.makedirs(OUT, exist_ok=True)
    plan = json.load(open(os.path.join(cm.OUT, "body_plan_cad.json")))
    for j in plan["joints"]:
        if j["name"] in HIND_KNEES:
            j["dofs"][0]["limits"][0] = float(KNEE_LO)
    plan_json = os.path.join(OUT, "body_plan_cad_knee48.json")
    json.dump(plan, open(plan_json, "w"))
    tgt = os.path.join(PATHS.OUTPUTS, "compare_ik", "quickik2_claw3_targets.npz")   # plan D's targets
    subprocess.run([ci.QUICKIK2_PY, os.path.join(PATHS.PART_B, "quickik", "solve_quickik2.py"), plan_json, tgt, PLAN_NEW],
                   check=True)


def run(job):
    name, which, servo = job
    cm.ROBOT_STEP_S = cm.FLY_STEP_S * SLOW
    cm.RANGE_OVERRIDE.update({k: (KNEE_LO, np.radians(45.0)) for k in HIND_KNEES})
    if not sw.G:
        sw.setup()                                                # fly targets, stance, plan D (unused here)
        fly, fps = cm.fly_points()
        dofs = sw.G["R0"]["dofs"]
        _, lo, hi = ci.make_fk(dofs)
        lo48 = lo.copy()
        for k in HIND_KNEES:
            lo48[dofs.index(k)] = KNEE_LO
        sw.G["plans"] = {"D (-61)": smooth_clip(np.load(PLAN_D)["dof_values"], fps, lo, hi),
                         "D clamped -48": smooth_clip(np.load(PLAN_D)["dof_values"], fps, lo48, hi),
                         "D re-solved -48": smooth_clip(np.load(PLAN_NEW)["dof_values"], fps, lo48, hi)}
    R = dict(sw.G["R0"], theta=sw.G["plans"][which])
    if which == "D (-61)":
        cm.RANGE_OVERRIDE.clear()                                 # the model's own range, as in Part B
    S = cm.simulate("cad", R, sw.G["fps"], servo=servo)
    saved = sw.G["R0"]
    sw.G["R0"] = R
    m = sw.metrics(S)
    sw.G["R0"] = saved
    return dict(name=name, plan=which, **m)


def ik_error():
    """Claw error of each plan with no dynamics (plan vs fly targets, median over frames, mean over legs)."""
    fly, fps = cm.fly_points()
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        R1 = cm.retarget("cad", fly, fps)
    dofs, x = R1["dofs"], R1["x"]
    fk_all, lo, hi = ci.make_fk(dofs)
    lo48 = lo.copy()
    for k in HIND_KNEES:
        lo48[dofs.index(k)] = KNEE_LO
    plans = {"D (-61)": smooth_clip(np.load(PLAN_D)["dof_values"], fps, lo, hi),
             "D clamped -48": smooth_clip(np.load(PLAN_D)["dof_values"], fps, lo48, hi),
             "D re-solved -48": smooth_clip(np.load(PLAN_NEW)["dof_values"], fps, lo48, hi)}
    rel = lambda P: P - P[:, :1]
    out = {}
    for n, th in plans.items():
        xi = fk_all(th)
        per = {l: float(np.median(np.linalg.norm(rel(x[l]) - rel(xi[l]), axis=2)[:, 4]) * 1000) for l in cm.LEGS}
        out[n] = per
    return out


def main():
    solve()
    ik = ik_error()
    print("\nIK only (no dynamics): claw error vs the fly, mm (median over frames)")
    print(f"{'plan':18s} " + " ".join(f"{l:>5s}" for l in cm.LEG_ORDER) + "   mean")
    for n, per in ik.items():
        print(f"{n:18s} " + " ".join(f"{per[l]:5.1f}" for l in cm.LEG_ORDER) + f"  {np.mean(list(per.values())):5.1f}")

    real = lambda p: dict(mx_kp=MX_KP, mx_d=MX_D, xm_kp=xm_kp(p), xm_d=XM_D)
    jobs = [("re-solved, ideal servos", "D re-solved -48", {**cm.SERVOS["perfect"]})]
    jobs += [(f"re-solved, XM P{p}", "D re-solved -48", real(p)) for p in XM_P]
    jobs += [("D clamped (Dec 7), XM P5000", "D clamped -48", real(5000)),
             ("D -61 (sim only), XM P5000", "D (-61)", real(5000))]
    with ProcessPoolExecutor(len(jobs)) as ex:
        res = list(ex.map(run, jobs))
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    print(f"\nSimulation at {SLOW:g}x, MX-28 {MX_KP} N m/rad (P 2000); hind FTi range -48 deg (except the -61 row)")
    print(f"{'setting':30s} {'claw':>5s} {'track':>6s} {'worst':>6s} {'stance':>6s} {'swing':>6s} {'hindSw':>6s} {'sink':>6s} {'fwd':>6s}")
    print(f"{'':30s} {'mm':>5s} {'deg':>6s} {'deg':>6s}")
    for r in res:
        print(f"{r['name']:30s} {r['claw_mm']:5.1f} {r['track_mean_deg']:6.2f} {r['track_worst_deg']:6.2f} "
              f"{r['stance']:6.0%} {r['swing']:6.0%} {r['hind_swing']:6.0%} {r['height_mm']:6.1f} {r['forward_mm']:6.0f}")
    print("(sink column = median body height, mm)")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
