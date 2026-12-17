"""
servo_stage.py

Servo stage of the retargeting: the chosen IK plan (run D of compare_ik.py: QuickIK 2,
CAD points, body held, claw weight 3) played with the real servos, and compared with the
same plan on ideal servos, on the same six metrics as every other stage (M1-M6).

  ideal    very stiff, no torque limit (compare_mappings.SERVOS["perfect"])
  current  the model as built: MX-28 kp 8.4 N m/rad, damping 0.41; XM540 (CTr) kp 49,
           damping 3.37; torque limits 2.5 and 10.6 N m ON

M5 for the real servo is the torque the servo actually gave (it cannot exceed its limit),
so it is reported as the share of time a joint sits at its limit. M6: sink = how much lower the body walks than with ideal servos,
(median torso height ideal - median torso height) / median torso height ideal; forward and
sideways travel of the torso over the clip.

Also the torque-limit test (Results B6, Hypothesis 1): the servos as built rerun with their torque
limits removed, printed beside the run with the limits on.

Needs compare_ik.py to have run (reads outputs/compare_ik/quickik2_claw3_dofs.npz).
Writes outputs/servo_current/ (the standard set of figures, summary.csv) and prints M6.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_b_retargeting/servo_stage.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import sys

import numpy as np
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PATHS.PART_B, "quickik"))
import compare_mappings as cm                                   # noqa: E402
import compare_ik as ci                                         # noqa: E402
from compare_mappings import LEG_ORDER, limit_of                # noqa: E402

PLAN = os.path.join(PATHS.OUTPUTS, "compare_ik", "quickik2_claw3_dofs.npz")
OUT = os.path.join(PATHS.OUTPUTS, "servo_current")
METHODS = {"ideal": ("Ideal servos", "#7f7f7f"), "current": ("Current servos, torque limit on", "#c0392b")}


def main():
    os.makedirs(OUT, exist_ok=True)
    fly, fps = cm.fly_points()
    h_fly = cm.fly_claw_height(fly)
    R1 = cm.retarget("cad", fly, fps)                           # targets x, DOF order, scale
    dofs, x, scale = R1["dofs"], R1["x"], R1["scale"]
    fk_all, lo, hi = ci.make_fk(dofs)
    theta = np.clip(savgol_filter(np.load(PLAN)["dof_values"], int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)
    R0 = dict(theta=theta, dofs=dofs, x=x, x_ik=fk_all(theta), scale=scale)
    R = {m: R0 for m in METHODS}
    S = {"ideal": cm.simulate("cad", R0, fps, servo="perfect"), "current": cm.simulate("cad", R0, fps, servo="current")}
    cm.report(R, S, METHODS, OUT, h_fly, ci.WINDOW, "run D plan, ideal vs current servos")

    # ---- M5 for the real servo, and M6
    print("\nM5, current servos: share of time at the torque limit (|torque| >= 98% of it), per joint type, max over legs")
    Sc = S["current"]
    at = {}
    for i, d in enumerate(Sc["dofs"]):
        j = d.split("_")[0]
        share = float(np.mean(np.abs(Sc["torque"][:, i]) >= 0.98 * limit_of(d)))
        at[j] = max(at.get(j, 0), share)
    print("  " + "  ".join(f"{j} {v:4.0%}" for j, v in at.items()))
    print("  per leg (any joint of the leg at its limit):")
    for l in LEG_ORDER:
        ld = cm.leg_dofs(Sc["dofs"], l)
        idx = [Sc["dofs"].index(d) for d in ld]
        lim = np.array([limit_of(d) for d in ld])
        print(f"   {l}: " + " ".join(f"{d.split('_')[0]} {np.mean(np.abs(Sc['torque'][:, i]) >= 0.98 * L):3.0%}" for d, i, L in zip(ld, idx, lim)))
    print("\nM6, whole body (walking part of the clip)")
    z = {m: np.median(S[m]["torso"][:, 3]) for m in S}
    for m, (name, _) in METHODS.items():
        tp = S[m]["torso"]
        print(f"  {name:34s} torso height {z[m] * 1000:6.1f} mm | sink {(z['ideal'] - z[m]) / z['ideal']:5.1%} | "
              f"moved forward {tp[-1, 1] * 1000:6.0f} mm, right {tp[-1, 0] * 1000:6.0f} mm over {S[m]['t'][-1]:.0f} s")

    # ---- Hypothesis 1 (Results B6): is the torque limit the cause? The same run with the limits removed.
    from compare_mappings import MODEL
    Sn = cm.simulate("cad", R0, fps, servo=dict(MODEL, mx_torque=1000.0, xm_torque=1000.0))
    print("\nTorque-limit test: servos as built, with and without their torque limits")
    for name, Sm in (("limits on", Sc), ("limits removed", Sn)):
        err = np.degrees(np.sqrt(np.mean((Sm["plan"] - Sm["real"]) ** 2, axis=0)))
        zm = np.median(Sm["torso"][:, 3])
        print(f"  {name:15s} tracking {err.mean():.1f} deg mean, {err.max():.1f} worst | sink {(z['ideal'] - zm) / z['ideal']:5.1%}")
    print(f"\nWrote {OUT}/")


if __name__ == "__main__":
    main()
