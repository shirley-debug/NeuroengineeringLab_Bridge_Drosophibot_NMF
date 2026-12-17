"""
compare_ik.py   (Results B5, Test 1 and Test 2)

Turns the fly's leg points into robot joint angles in four ways, everything else fixed (fly
recording rawpred_egoxyz, CAD robot points, scale x170 from the mid lower leg, joint limits,
the same smoothing and time stretch), each leg matched from its own base, body held still:

  A  lsq_own          our per-leg weighted least squares (retarget_fly_recording.py --method
                      own-base --keypoints raw): points 2-5 weighted 1, 1, 1, 3 (claw x3), each
                      error divided by the length of the segment before the point
  B  quickik1         QuickIK 1 (flygym's .venv), all points weight 1 (= compare_mappings.py, CAD)
  C  quickik2         QuickIK 2 (FlyRobotics/quickik2/.venv), same targets and weights as B
  D  quickik2_claw3   QuickIK 2 with the claw weighted x3 (the chosen plan, used by every later stage)

Also prints the robot's leg bases against the scaled fly's body-coxa points (Discussion) and the
QuickIK 1 / 2 solve times.

Scored on the standard metrics (compare_mappings.report): point error of the plan (points 2-5),
leg plane, floor contact (plan played on ideal servos, foot down by ground reaction force during
the fly's stance), torque the motion needs. Run E (D with the claw target on the floor) is in
test_floor_quickik2.py.

Outputs (outputs/compare_ik/): quickik2_*_dofs.npz (D = quickik2_claw3_dofs.npz), the standard
report set (joints_<leg>.png, points_<leg>.png, foot_paths.png, leg_plane.png, summary.csv) and
floor_summary.csv (every run, every metric).

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_b_retargeting/compare_ik.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import csv
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PATHS.PART_B, "quickik"))
import compare_mappings as cm                                          # noqa: E402
from compare_mappings import (LEG_ORDER, LEGS, POINTS, POINT_NAME, DOWN_MM, GAIT_COLUMNS,   # noqa: E402
                              leg_plane_angle, resample, limit_of, leg_dofs, shade)
from keypoints_cad import robot_keypoints                              # noqa: E402
from build_body_plan import MODEL_XML                                  # noqa: E402
from gait_versions import gait_angles_dir                              # noqa: E402

OUT = os.path.join(PATHS.OUTPUTS, "compare_ik")
QUICKIK2_PY = PATHS.QUICKIK2_PY
METHODS = {"lsq_own": ("Our least squares (claw 3)", "#2ca02c"), "quickik1": ("QuickIK 1", "#e8710a"),
           "quickik2": ("QuickIK 2", "#1f77b4"),
           "quickik2_claw3": ("QuickIK 2, claw x3", "#e377c2")}
SHOWN = ("lsq_own", "quickik1", "quickik2_claw3")   # in summary.csv and the figures (QuickIK 2 = QuickIK 1)
WINDOW = (10.0, 18.0)


def make_fk(dofs):
    model = mujoco.MjModel.from_xml_path(MODEL_XML)
    data = mujoco.MjData(model)
    rk = {l: robot_keypoints(model, data, sl, sf, "cad") for l, (sl, sf) in LEGS.items()}
    torso = model.body("torso").id
    adr = [model.joint(d).qposadr[0] for d in dofs]

    def fk_all(Q):
        out = {l: np.zeros((len(Q), 5, 3)) for l in LEGS}
        for k, q in enumerate(Q):
            data.qpos[:] = 0
            data.qpos[adr] = q
            mujoco.mj_kinematics(model, data)
            for l in LEGS:
                out[l][k] = [data.xmat[b].reshape(3, 3) @ p + data.xpos[b] - data.xpos[torso]
                             for b, p in (rk[l][key] for key in POINTS)]
        return out
    lo, hi = model.jnt_range[[model.joint(d).id for d in dofs]].T
    return fk_all, lo, hi


def load_gait(name, dofs):
    """theta (n, ndof) in `dofs` order from solver_runs/<name>/gait_angles/<LEG>.csv."""
    Q = None
    for l, (sleg, suffix) in LEGS.items():
        a = np.loadtxt(os.path.join(gait_angles_dir(name), f"{sleg}.csv"), delimiter=",")
        if Q is None:
            Q = np.zeros((len(a), len(dofs)))
        for ci, c in enumerate(GAIT_COLUMNS["f" if l[1] == "f" else "m"]):
            if f"{c}_{suffix}" in dofs:
                Q[:, dofs.index(f"{c}_{suffix}")] = a[:, 1 + ci]
    return Q


def main():
    os.makedirs(OUT, exist_ok=True)
    fly, fps = cm.fly_points()
    h_fly = cm.fly_claw_height(fly)

    # QuickIK 1 (also gives the shared targets x, the DOF order and the scale)
    R1 = cm.retarget("cad", fly, fps)
    dofs, x, scale = R1["dofs"], R1["x"], R1["scale"]
    fk_all, lo, hi = make_fk(dofs)
    plans = {"quickik1": R1["theta"]}

    # A: our least squares (claw x3 is the script's default weighting)
    subprocess.run([sys.executable, os.path.join(HERE, "retarget_fly_recording.py"), "--keypoints", "raw",
                    "--method", "own-base", "--out-gait", "fly_lsq_own"],
                   check=True, cwd=PATHS.FLYGYM, stdout=subprocess.DEVNULL)
    plans["lsq_own"] = load_gait("fly_lsq_own", dofs)

    # QuickIK 2, same body plan and targets, in its own Python
    plan_json = os.path.join(cm.OUT, "body_plan_cad.json")
    import json
    names = [j["name"] for j in json.load(open(plan_json))["joints"]]
    n = len(R1["theta"])
    targets, weights = np.zeros((n, len(names), 3)), np.zeros((n, len(names)))
    for l in LEGS:
        for i, key in enumerate(POINTS):
            j = names.index(f"{l}_{POINT_NAME[key]}")
            targets[:, j], weights[:, j] = x[l][:, i], 1.0
    claw3 = weights.copy()
    for l in LEGS:
        claw3[:, names.index(f"{l}_claw")] = 3.0
    import time
    t0 = time.perf_counter()
    cm.retarget("cad", fly, fps)
    print(f"Time, QuickIK 1 (whole retarget call, {n} frames): {time.perf_counter() - t0:.2f} s")
    for m, w in (("quickik2", weights), ("quickik2_claw3", claw3)):
        tgt = os.path.join(OUT, f"{m}_targets.npz")
        np.savez(tgt, targets=targets, weights=w)
        out = os.path.join(OUT, f"{m}_dofs.npz")
        t0 = time.perf_counter()
        subprocess.run([QUICKIK2_PY, os.path.join(PATHS.PART_B, "quickik", "solve_quickik2.py"), plan_json, tgt, out], check=True)
        if m == "quickik2":
            print(f"Time, QuickIK 2 (separate process incl. start-up, {n} frames): {time.perf_counter() - t0:.2f} s")
        Q = np.load(out)["dof_values"]
        plans[m] = np.clip(savgol_filter(Q, int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)
        print(f"{METHODS[m][0]}: solved; largest difference from QuickIK 1 "
              f"{np.degrees(np.abs(plans[m] - plans['quickik1']).max()):.2f} deg")
    # where the robot's leg bases sit against the scaled fly's body-coxa points (one shift puts the
    # fly's mid-leg bases on the robot's)
    shift = np.mean([x[l][0, 0] - (fly[l][:, 0] * scale).mean(axis=0) for l in ("lm", "rm")], axis=0)
    print("Robot leg base vs the scaled fly's body-coxa point (mm; right, forward, up): " + "  ".join(
        f"{l} {np.round((x[l][0, 0] - (fly[l][:, 0] * scale + shift).mean(axis=0)) * 1000).astype(int)}" for l in LEGS))

    # score every plan
    R = {m: dict(theta=plans[m], dofs=dofs, x=x, x_ik=fk_all(plans[m]), scale=scale) for m in METHODS}
    S = {m: cm.simulate("cad", R[m], fps) for m in METHODS}
    t_plan = S["quickik1"]["t_plan"]
    stretch = cm.ROBOT_STEP_S / cm.FLY_STEP_S
    rel = lambda P: P - P[:, :1]
    rows = []
    for m, (name, _) in METHODS.items():
        for l in LEG_ORDER:
            right = l[0] == "r"
            Sm = S[m]
            e = np.linalg.norm(rel(x[l]) - rel(R[m]["x_ik"][l]), axis=2) * 1000
            a_fly, a_ik = leg_plane_angle(x[l], right), leg_plane_angle(R[m]["x_ik"][l], right)
            hf = h_fly[l] * scale * 1000
            fly_down = cm.fly_stance(l)
            fd = resample(t_plan, fly_down, Sm["t"])
            touch = Sm["touch"][:, LEG_ORDER.index(l)]
            claw = resample(Sm["t"], Sm["claw_z"][l], t_plan) * 1000
            ld = leg_dofs(Sm["dofs"], l)
            idx = [Sm["dofs"].index(d) for d in ld]
            cols = [dofs.index(d) for d in ld]
            peak = {d.split("_")[0]: float(np.percentile(np.abs(Sm["load"][:, i]), 99)) for d, i in zip(ld, idx)}
            rows.append(dict(
                method=name, leg=l,
                ctr_mm=float(np.median(e[:, 1])), fti_mm=float(np.median(e[:, 2])),
                titar_mm=float(np.median(e[:, 3])), claw_mm=float(np.median(e[:, 4])),
                plane_err_deg=float(np.nanmean(np.abs(a_ik - a_fly))),
                claw_height_err_mm=float(np.median(np.abs(claw - hf))),
                foot_down_when_fly_down=float(touch[fd].mean()), foot_down_when_fly_up=float(touch[~fd].mean()),
                worst_torque_over_limit=max(peak[j] / limit_of(j) for j in peak),
                CTr_peak_Nm=peak["CTr"],
                at_joint_limit=float(np.mean((plans[m][:, cols] <= lo[cols] + 1e-3) | (plans[m][:, cols] >= hi[cols] - 1e-3))),
                max_joint_speed_rad_s=float(np.abs(np.diff(plans[m][:, cols], axis=0)).max() * fps / stretch)))
    shown = {m: METHODS[m] for m in SHOWN}
    cm.report(R, S, shown, OUT, h_fly, WINDOW, "IK runs A, B = C, D (CAD points, ideal servos)")
    with open(os.path.join(OUT, "floor_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # figures: claw height above the floor, leg plane tilt
    mk = (t_plan >= WINDOW[0]) & (t_plan <= WINDOW[1])
    for fname, title, ylabel in (("foot_height.png", "Claw height above the floor, ideal servos: fly (black) vs the three IKs",
                                  "claw above floor (mm)"),):
        fig, axes = plt.subplots(3, 2, figsize=(15, 9), sharex=True)
        for k, l in enumerate(LEG_ORDER):
            ax = axes[k // 2, k % 2]
            hf = h_fly[l] * scale * 1000
            if fname == "foot_height.png":
                ax.plot(t_plan[mk], hf[mk], "-", color="k", lw=1.5, alpha=0.7, label="fly (scaled)")
                for m, (name, c) in shown.items():
                    ax.plot(t_plan[mk], resample(S[m]["t"], S[m]["claw_z"][l], t_plan[mk]) * 1000, "-", color=c, lw=1.3,
                            alpha=0.8, label=name)
            else:
                ax.plot(t_plan[mk], leg_plane_angle(x[l], l[0] == "r")[mk], "-", color="k", lw=1.5, alpha=0.7, label="fly")
                for m, (name, c) in METHODS.items():
                    ax.plot(t_plan[mk], leg_plane_angle(R[m]["x_ik"][l], l[0] == "r")[mk], "-", color=c, lw=1.3, alpha=0.8,
                            label=name)
            yl = ax.get_ylim()
            shade(ax, t_plan[mk], cm.fly_stance(l)[mk], *yl)
            ax.set_ylim(yl)
            ax.grid(alpha=0.3)
            ax.set_ylabel(f"{l.upper()} {ylabel}")
        axes[0, 0].legend(fontsize=7, ncol=3)
        for ax in axes[-1]:
            ax.set_xlabel("robot time (s); grey = fly's stance")
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, fname), dpi=100)
        plt.close(fig)

    print("\nPer leg: point error x vs x_IK, mm (points 2/3/4/claw) | leg plane err, deg | claw height err vs fly, mm | "
          "foot down when fly down / up | worst torque / limit | at joint limit")
    for r in rows:
        print(f"{r['method']:24s} {r['leg']:3s} {r['ctr_mm']:4.0f}/{r['fti_mm']:4.0f}/{r['titar_mm']:4.0f}/{r['claw_mm']:4.0f} | "
              f"{r['plane_err_deg']:4.0f} | {r['claw_height_err_mm']:4.0f} | {r['foot_down_when_fly_down']:4.0%} / "
              f"{r['foot_down_when_fly_up']:4.0%} | {r['worst_torque_over_limit']:4.1f}x | {r['at_joint_limit']:4.0%}")
    print("\nAll legs (mean):")
    for name, _ in METHODS.values():
        rs = [r for r in rows if r["method"] == name]
        f = lambda k: np.mean([r[k] for r in rs])
        print(f"{name:24s} claw {f('claw_mm'):4.0f} mm, knee {f('fti_mm'):4.0f} mm | plane {f('plane_err_deg'):4.0f} deg | "
              f"claw height {f('claw_height_err_mm'):4.0f} mm | down/down {f('foot_down_when_fly_down'):4.0%}, "
              f"down/up {f('foot_down_when_fly_up'):4.0%} | torque {f('worst_torque_over_limit'):4.1f}x limit | "
              f"max joint speed {max(r['max_joint_speed_rad_s'] for r in rs):.1f} rad/s")
    d = np.degrees(np.abs(plans["lsq_own"] - plans["quickik1"]))
    print("\nLeast squares vs QuickIK 1, joint angle difference (deg, median / 95th pct) per joint type:")
    for j in ("ThC1", "ThC3", "CTr", "TrF", "FTi"):
        c = [i for i, n in enumerate(dofs) if n.split("_")[0] == j]
        print(f"  {j:5s} {np.median(d[:, c]):5.1f} / {np.percentile(d[:, c], 95):5.1f}")
    print(f"\nWrote {OUT}/")


if __name__ == "__main__":
    main()
