"""
servo_stiff_stage.py

Results B6, the stiffest setting tested in the servo sweep (servo_stage_sweep.py, step 3):
MX-28 gain 48 N m/rad, XM540 gain 150, damping as built (0.41, 3.37), torque limits on
(2.5, 10.6 N m). The chosen plan (run D) played with three servo settings, scored on every
metric with the standard figure set, as servo_stage.py does for ideal vs as built:

  ideal      very stiff, no torque limit (compare_mappings.SERVOS["perfect"])
  as built   MX-28 8.4 / 0.41, XM540 49 / 3.37, limits on
  stiffest   MX-28 48 / 0.41, XM540 150 / 3.37, limits on

Writes outputs/servo_stiff/: joints_<leg>.png (theta vs theta', torque), points_<leg>.png
(x vs x', points 2-5), foot_paths.png, leg_plane.png, summary.csv (per leg, every metric),
whole_body.csv (M5 time at the limit, M6 sink and travel).

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_b_retargeting/servo_stiff_stage.py
    .venv/bin/python shirley-testing/part_b_retargeting/servo_stiff_stage.py --slow 40   # the real robot's speed (Part C);
                                                                       # writes outputs/servo_stiff_slow40/
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import argparse
import csv
import os
import sys

import numpy as np
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_mappings as cm                                   # noqa: E402
import compare_ik as ci                                         # noqa: E402
from compare_mappings import limit_of                           # noqa: E402

PLAN = os.path.join(PATHS.OUTPUTS, "compare_ik", "quickik2_claw3_dofs.npz")
OUT = os.path.join(PATHS.OUTPUTS, "servo_stiff")
STIFF = dict(mx_kp=48.0, mx_d=0.41, xm_kp=150.0, xm_d=3.37)
METHODS = {"ideal": ("Ideal servos", "#7f7f7f"),
           "current": ("Servos as built", "#c0392b"),
           "stiff": ("Stiffest tested (48 / 150)", "#1baf7a")}
SERVO = {"ideal": "perfect", "current": "current", "stiff": STIFF}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow", type=float, default=None,
                    help="robot time / fly time; default 22.2 (2.02 s per step, the report)")
    a = ap.parse_args()
    if a.slow is not None:
        cm.ROBOT_STEP_S = cm.FLY_STEP_S * a.slow
        OUT = OUT + f"_slow{a.slow:g}"
    os.makedirs(OUT, exist_ok=True)
    fly, fps = cm.fly_points()
    h_fly = cm.fly_claw_height(fly)
    R1 = cm.retarget("cad", fly, fps)
    dofs, x, scale = R1["dofs"], R1["x"], R1["scale"]
    fk_all, lo, hi = ci.make_fk(dofs)
    theta = np.clip(savgol_filter(np.load(PLAN)["dof_values"], int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)
    R0 = dict(theta=theta, dofs=dofs, x=x, x_ik=fk_all(theta), scale=scale)
    S = {m: cm.simulate("cad", R0, fps, servo=SERVO[m]) for m in METHODS}
    cm.report({m: R0 for m in METHODS}, S, METHODS, OUT, h_fly, ci.WINDOW,
              "run D plan: ideal servos, as built, stiffest tested")

    z_ideal = np.median(S["ideal"]["torso"][:, 3])
    rows = []
    for m, (name, _) in METHODS.items():
        Sm = S[m]
        lim = np.array([limit_of(d) for d in Sm["dofs"]])
        at = np.mean(np.abs(Sm["torque"]) >= 0.98 * lim, axis=0) if m != "ideal" else np.zeros(len(lim))
        err = np.degrees(np.sqrt(np.mean((Sm["plan"] - Sm["real"]) ** 2, axis=0)))
        z = np.median(Sm["torso"][:, 3])
        rows.append(dict(servos=name, track_mean_deg=err.mean(), track_worst_deg=err.max(),
                         at_limit_worst=at.max(), at_limit_mean=at.mean(),
                         torso_height_mm=z * 1000, sink=(z_ideal - z) / z_ideal,
                         forward_mm=Sm["torso"][-1, 1] * 1000, right_mm=Sm["torso"][-1, 0] * 1000,
                         feet_down_mean=Sm["touch"].sum(axis=1).mean()))
    with open(os.path.join(OUT, "whole_body.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'servos':28s} track mean/worst (deg) | at limit worst | sink  | forward mm | feet down")
    for r in rows:
        print(f"{r['servos']:28s} {r['track_mean_deg']:5.1f} / {r['track_worst_deg']:4.1f}        | "
              f"{r['at_limit_worst']:6.0%}         | {r['sink']:5.1%} | {r['forward_mm']:6.0f}     | {r['feet_down_mean']:.1f}")
    print(f"\nWrote {OUT}/")


if __name__ == "__main__":
    main()
