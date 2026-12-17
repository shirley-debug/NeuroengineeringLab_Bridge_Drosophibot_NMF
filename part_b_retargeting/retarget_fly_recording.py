"""
retarget_fly_recording.py   (run A of Results B5: our least squares)

Turns the NeuroMechFly fly recording into robot joint angles by matching leg POSITIONS, each
leg on its own, with a per-leg weighted least squares (scipy). compare_ik.py calls it as
    retarget_fly_recording.py --keypoints raw --method own-base --out-gait fly_lsq_own

  1. Fly points per frame: rawpred_egoxyz (raw tracking, as the QuickIK runs), 5 per leg
     (body-coxa, coxa-femur, knee, tibia-tarsus, claw), fly frame -> robot frame.
  2. Per leg, relative to its own body-coxa point, scaled by robot / fly mid lower leg
     (knee -> tibia-tarsus -> claw), x170.
  3. Per frame, the robot joint angles (within the joint limits) that put the robot's points
     2-5 closest to the fly's: each point's error divided by the length of the segment before
     it and weighted 1, 1, 1, 3 (claw x3).
  4. Smoothed (Savitzky-Golay, 30 ms of fly time, order 3), time stretched so one fly step
     (0.091 s) takes 2.02 s, saved as solver_runs/<out-gait>/gait_angles/<LEG>.csv.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_b_retargeting/retarget_fly_recording.py --keypoints raw --method own-base --out-gait fly_lsq_own
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import sys
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from retarget_explore import FLY_TO_ROBOT, LEGS, ROBOT_JOINTS
from keypoints_cad import robot_keypoints   # the robot's 5 points per leg (CAD-based)
from flygym_demo.spotlight_data import MotionSnippet

MODEL_XML = os.path.join(PATHS.PART_A, "full_fly_physics.xml")
FLY_STEP_PERIOD_S = 0.091      # this clip: most legs step every ~91 ms
STEP_PERIOD_S = 2.02           # robot step period (same as the solver gait)
POINT_WEIGHTS = {"ctr": 1.0, "fti": 1.0, "titar": 1.0, "tip": 3.0}   # 3 on the claw, the end of the leg
SMOOTH_WINDOW_S = 0.03         # of fly time, as MotionSnippet
SOLVER_COLUMNS = {"f": ["ThC1", "ThC3", "CTr", "TrF", "FTi", "TiTar"],
                  "m": ["ThC", "CTr", "TrF", "FTi", "TiTar"],
                  "h": ["ThC", "CTr", "TrF", "FTi", "TiTar"]}
ORDER = ["thc", "ctr", "fti", "titar", "tip"]
POINTS = ORDER[1:]             # matched points (the body-coxa point is the origin)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["own-base"], default="own-base", help="each leg from its own base")
    ap.add_argument("--keypoints", choices=["raw"], default="raw", help="fly points: rawpred_egoxyz")
    ap.add_argument("--out-gait", default="fly_lsq_own", help="gait folder to write (solver_runs/<name>)")
    args = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(MODEL_XML)
    data = mujoco.MjData(model)
    snip = MotionSnippet()
    fly = snip.rawpred_egoxyz                                 # (frames, 30, 3), mm
    n, fps = fly.shape[0], float(snip.data_fps)
    kp = snip.keypoints

    # robot keypoints (body id, local point) per leg, and the overall scale
    rk = {leg: robot_keypoints(model, data, sleg, suffix)
          for leg, (sleg, suffix) in LEGS.items()}

    def world(leg, key):
        b, p = rk[leg][key]
        return data.xmat[b].reshape(3, 3) @ p + data.xpos[b]

    def fly_points(leg):
        idx = [i for i, k in enumerate(kp) if k[0] == leg]        # prox -> dist
        return np.einsum("ij,tkj->tki", FLY_TO_ROBOT, fly[:, idx, :])

    mujoco.mj_resetData(model, data)
    mujoco.mj_kinematics(model, data)
    # scale: mid lower leg (knee -> tibia-tarsus -> claw), robot / fly
    robot_seg = np.mean([np.linalg.norm(world(l, "titar") - world(l, "fti")) +
                         np.linalg.norm(world(l, "tip") - world(l, "titar")) for l in ("lm", "rm")])
    fly_seg = np.mean([(np.linalg.norm(fly_points(l)[:, 3] - fly_points(l)[:, 2], axis=1) +
                        np.linalg.norm(fly_points(l)[:, 4] - fly_points(l)[:, 3], axis=1)).mean()
                       for l in ("lm", "rm")])
    scale = robot_seg / (fly_seg / 1000.0)
    print(f"Scale from mid-leg lower leg: robot {robot_seg * 1000:.1f} mm / fly "
          f"{fly_seg:.3f} mm = {scale:.0f}x")

    # fly points per leg: m, robot scale, relative to that leg's body-coxa joint
    fly_abs = {l: fly_points(l) / 1000.0 * scale for l in LEGS}
    fp = {l: fly_abs[l] - fly_abs[l][:, :1, :] for l in LEGS}

    # per-leg joint bookkeeping
    legs = {}
    for leg, (sleg, suffix) in LEGS.items():
        joints = ROBOT_JOINTS[leg[1]]
        jids = [model.joint(f"{j}_{suffix}").id for j in joints]
        lo, hi = model.jnt_range[jids, 0].copy(), model.jnt_range[jids, 1].copy()
        legs[leg] = dict(joints=joints, adr=np.array([model.jnt_qposadr[j] for j in jids]),
                         lo=lo, hi=hi)

    def set_q(qmap):
        data.qpos[:] = 0
        for leg, x in qmap.items():
            data.qpos[legs[leg]["adr"]] = x
        mujoco.mj_kinematics(model, data)

    # segment lengths (robot) for normalising each point's error
    set_q({l: np.clip(0.0, legs[l]["lo"], legs[l]["hi"]) for l in LEGS})
    seg_len = {}
    for l in LEGS:
        rp = {k: world(l, k) for k in ORDER}
        seg_len[l] = {k: np.linalg.norm(rp[k] - rp[ORDER[i]]) for i, k in enumerate(POINTS)}

    def shape_resid(leg, k):
        base = world(leg, "thc")
        return np.concatenate([POINT_WEIGHTS[key] / seg_len[leg][key] *
                               ((world(leg, key) - base) - fp[leg][k, i + 1])
                               for i, key in enumerate(POINTS)])

    def point_errs(leg, k):
        base = world(leg, "thc")
        return [np.linalg.norm((world(leg, key) - base) - fp[leg][k, i + 1]) * 1000
                for i, key in enumerate(POINTS)]

    sol = {l: np.zeros((n, len(legs[l]["joints"]))) for l in LEGS}
    errs = {l: np.zeros((n, 4)) for l in LEGS}

    for leg in LEGS:
        L = legs[leg]
        q = np.clip(np.zeros(len(L["joints"])), L["lo"], L["hi"])
        for k in range(n):
            def resid(x):
                set_q({leg: x})
                return shape_resid(leg, k)
            q = least_squares(resid, q, bounds=(L["lo"] - 1e-9, L["hi"] + 1e-9)).x
            sol[leg][k] = q
            set_q({leg: q})
            errs[leg][k] = point_errs(leg, k)

    from gait_versions import run_dir
    out_dir = run_dir(args.out_gait)
    os.makedirs(os.path.join(out_dir, "gait_angles"), exist_ok=True)
    stretch = STEP_PERIOD_S / FLY_STEP_PERIOD_S
    t_robot = np.arange(n) / fps * stretch
    win = int(SMOOTH_WINDOW_S * fps) | 1
    print(f"\nMethod {args.method}. Time stretch {stretch:.1f}x: {n} frames over "
          f"{n / fps:.2f} s of fly time -> {t_robot[-1] + stretch / fps:.1f} s on the robot\n")
    print("leg  point errors, robot scale (mm, median / 90th pct)              "
          "joints at a limit")
    print("      coxa-femur    femur-tibia   tibia-tarsus   claw tip")

    for leg, (sleg, suffix) in LEGS.items():
        L, s, e = legs[leg], sol[leg], errs[leg]
        at_lim = np.mean((s <= L["lo"] + 1e-3) | (s >= L["hi"] - 1e-3), axis=0)
        print(f"{leg:3s}  " + "  ".join(f"{np.median(e[:, i]):5.1f} / {np.percentile(e[:, i], 90):5.1f}"
                                         for i in range(4)) +
              "   " + ", ".join(f"{j} {a:.0%}" for j, a in zip(L["joints"], at_lim) if a > 0.01))
        # smooth, then write in the solver gait format (time + solver columns)
        s = np.clip(savgol_filter(s, win, 3, axis=0), L["lo"], L["hi"])
        cols = SOLVER_COLUMNS[leg[1]]
        out = np.zeros((n, 1 + len(cols)))
        out[:, 0] = t_robot
        for ci, c in enumerate(cols):
            if c in L["joints"]:
                out[:, 1 + ci] = s[:, L["joints"].index(c)]
        np.savetxt(os.path.join(out_dir, "gait_angles", f"{sleg}.csv"), out, delimiter=",")
        speed = np.max(np.abs(np.diff(s, axis=0)), axis=0) / (stretch / fps)
        if np.any(speed > 5.0):
            print(f"      fastest joint {L['joints'][int(np.argmax(speed))]}: {speed.max():.1f} rad/s")

    from soft_limits import soft_limit_report
    print("\nSoft joint limits (current hardware, not enforced):")
    soft_names = [f"{j}_{LEGS[l][1]}" for l in LEGS for j in legs[l]["joints"]]
    soft_angles = np.concatenate([sol[l] for l in LEGS], axis=1)
    for line in soft_limit_report(soft_names, soft_angles, what="of frames"):
        print(line)
    print(f"\nWrote {out_dir}/gait_angles/*.csv  (play with --gait {args.out_gait})")


if __name__ == "__main__":
    main()
