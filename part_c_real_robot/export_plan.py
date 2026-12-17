"""
export_plan.py   (run on your laptop, in the flygym environment)

Turns plan D (QuickIK 2, claw x3; the plan used in B6) into goal positions for the real
Drosophibot II, one row per control tick, in servo units and servo-ID order. The robot
script (run_robot.py) only needs this CSV, numpy and the Dynamixel SDK.

Conversions (the same as Clarus's runDrosophibot2_InvKin.m):
  - our model uses the BRDF-Solver's joint-angle convention (solver_convention.py), so a
    plan angle is a solver angle:  position = round(deg(angle) / 0.088) + 2048
  - servo IDs 0..21, legs in the solver's order LH, RH, LM, RM, LF, RF;
    mid/hind legs CTr, TrF, FTi; front legs ThC1, ThC3, CTr, TrF, FTi.
    The CTr servos (IDs 0, 3, 6, 9, 14, 19) are the XM540s, the rest MX-28s.
  - no torque/stiffness bias on the goal (Clarus's script adds one; the simulation did not)

Speed: the simulation (Part B) plays the fly 22.2x slower (2.02 s per step). At that speed
the CTr needs up to about 3.9 rad/s, more than the XM540-W270 reaches with no load (3.33 rad/s
measured, Part C1), so the robot plays it 30x slower (the default here).

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_c_real_robot/export_plan.py [--slow 30] [--hz 25] [--knee48]
Writes shirley-testing/part_c_real_robot/plan_D_slow<slow>.csv
With --knee48: plan D re-solved with the hind knees limited to -48 deg (the real robot's range,
Part C3; from knee48_stage.py), written to plan_D48_slow<slow>.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import argparse
import os
import sys

import numpy as np
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import compare_mappings as cm                                          # noqa: E402
import compare_ik as ci                                                # noqa: E402

# servo ID -> our model's joint name (solver leg order LH, RH, LM, RM, LF, RF)
ID_TO_JOINT = (
    ["CTr_hind1", "TrF_hind1", "FTi_hind1",                            # LH  0-2
     "CTr_hind2", "TrF_hind2", "FTi_hind2",                            # RH  3-5
     "CTr_mid1", "TrF_mid1", "FTi_mid1",                               # LM  6-8
     "CTr_mid2", "TrF_mid2", "FTi_mid2",                               # RM  9-11
     "ThC1_frontL", "ThC3_frontL", "CTr_frontL", "TrF_frontL", "FTi_frontL",   # LF 12-16
     "ThC1_frontR", "ThC3_frontR", "CTr_frontR", "TrF_frontR", "FTi_frontR"])  # RF 17-21
XM540_IDS = [0, 3, 6, 9, 14, 19]
XM540_NO_LOAD_RAD_S = 30 * 2 * np.pi / 60                              # 30 rpm at 12 V
MX28_NO_LOAD_RAD_S = 55 * 2 * np.pi / 60                               # 55 rpm at 12 V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow", type=float, default=30.0, help="robot time / fly time (robot: 30; simulation: 22.2)")
    ap.add_argument("--hz", type=float, default=25.0, help="control ticks per second (Clarus: 25)")
    ap.add_argument("--knee48", action="store_true",
                    help="use plan D re-solved with the hind knees limited to -48 deg (knee48_stage.py); "
                         "writes plan_D48_slow<slow>.csv")
    a = ap.parse_args()

    fly, fps = cm.fly_points()
    R1 = cm.retarget("cad", fly, fps)
    dofs = R1["dofs"]
    _, lo, hi = ci.make_fk(dofs)
    src = ("knee48", "quickik2_claw3_knee48_dofs.npz") if a.knee48 else ("compare_ik", "quickik2_claw3_dofs.npz")
    if a.knee48:
        for j in ("FTi_hind1", "FTi_hind2"):
            lo[dofs.index(j)] = np.radians(-48.0)
    q = np.load(os.path.join(PATHS.OUTPUTS, *src))["dof_values"]
    q = np.clip(savgol_filter(q, int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)   # as played in B5/B6

    cols = [dofs.index(j) for j in ID_TO_JOINT]
    q = q[:, cols]
    t_src = np.arange(len(q)) / fps * a.slow
    t = np.arange(0, t_src[-1], 1 / a.hz)
    q_t = np.stack([np.interp(t, t_src, q[:, i]) for i in range(q.shape[1])], axis=1)
    pos = np.round(np.degrees(q_t) / 0.088).astype(int) + 2048

    # speed check against the servos' no-load speed
    v = np.abs(np.diff(q, axis=0)) * fps / a.slow
    lim = np.array([XM540_NO_LOAD_RAD_S if i in XM540_IDS else MX28_NO_LOAD_RAD_S for i in range(len(ID_TO_JOINT))])
    print(f"slow x{a.slow:g}: {t[-1]:.1f} s of walking, {len(t)} ticks at {a.hz:g} Hz")
    for i in np.argsort(-(v.max(0) / lim))[:6]:
        print(f"  ID {i:2d} {ID_TO_JOINT[i]:12s} peak {v[:, i].max():.2f} rad/s = {v[:, i].max() / lim[i]:.0%} of no-load speed")
    if (v.max(0) > 0.7 * lim).any():
        print("  WARNING: some joints need more than 70% of the no-load speed; under load the servo may not keep up")

    out = os.path.join(HERE, f"plan_D{'48' if a.knee48 else ''}_slow{a.slow:g}.csv")
    header = "t_s," + ",".join(f"id{i}_{j}" for i, j in enumerate(ID_TO_JOINT))
    np.savetxt(out, np.column_stack([t, pos]), delimiter=",", header=header, comments="",
               fmt=["%.4f"] + ["%d"] * pos.shape[1])
    print("wrote", out)


if __name__ == "__main__":
    main()
