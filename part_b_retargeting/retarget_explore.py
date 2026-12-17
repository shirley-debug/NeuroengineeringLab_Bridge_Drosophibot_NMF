"""
retarget_explore.py

Exploratory step 2 of retargeting: how do NeuroMechFly fly joint angles relate
to Drosophibot joint angles?

1. Robot keypoints: the same 5 points per leg the fly recording has
   (body-coxa joint, coxa-femur joint, femur-tibia joint, tibia-tarsus point,
   foot tip), taken from the BRDF-Solver's kinematics (uniform-floor run) and
   pinned to the model body that carries each one.
2. For every frame of the NeuroMechFly Spotlight clip, solve the robot joint
   angles whose coxa (front legs), femur and tibia point the same way as the
   fly's (directions only: size and proportions differ).
3. For each robot joint, fit robot angle = sign * fly angle + offset against the
   fly DOF it is labelled with and report how good a straight line it is.

Its constants (FLY_TO_ROBOT, LEGS, ROBOT_JOINTS, MODEL_XML) are shared by the Part B scripts;
the straight-line fits are drawn by report_figures.py (Results B3, angle copy).

Frames: fly keypoints are x forward, y left, z up (mm); the robot model is
x right, y forward, z up (m). Only directions are compared.

USAGE (from flygym/):  .venv/bin/python shirley-testing/part_b_retargeting/retarget_explore.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import sys
import numpy as np
import scipy.io as sio
import mujoco
from scipy.optimize import least_squares

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from gait_versions import solver_kinematics_mat, gait_angles_dir
from solver_convention import _tip_in_tibia, P
from flygym_demo.spotlight_data import MotionSnippet

MODEL_XML = os.path.join(PATHS.PART_A, "full_fly_physics.xml")
FLY_TO_ROBOT = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])   # fly xyz -> robot xyz
LEGS = {"lf": ("LF", "frontL"), "lm": ("LM", "mid1"), "lh": ("LH", "hind1"),
        "rf": ("RF", "frontR"), "rm": ("RM", "mid2"), "rh": ("RH", "hind2")}
ROBOT_JOINTS = {"f": ["ThC1", "ThC3", "CTr", "TrF", "FTi"],
                "m": ["CTr", "TrF", "FTi"], "h": ["CTr", "TrF", "FTi"]}
# fly DOF index in MotionSnippet.dofs_per_leg each robot joint is labelled with
FLY_DOF_FOR = {"ThC1": ("thorax", "coxa", "pitch"), "ThC3": ("thorax", "coxa", "yaw"),
               "CTr": ("coxa", "trochanterfemur", "pitch"),
               "TrF": ("coxa", "trochanterfemur", "roll"),
               "FTi": ("trochanterfemur", "tibia", "pitch")}


def robot_keypoints_local(model, data, sleg, suffix):
    """Five robot keypoints, each as (body id, point in that body's frame), from
    the solver kinematics. Solver joint points per leg:
      mid/hind: ThC, CTr, TrF, FTi, TiTar, TarTip; front: ThC1, ThC3, CTr, TrF, FTi, TiTar, TarTip."""
    S = sio.loadmat(solver_kinematics_mat("uniform"), squeeze_me=True,
                    struct_as_record=False)["S"]
    s = getattr(S, sleg)
    front = sleg.endswith("F")
    cols = {"thc": 0, "ctr": 2 if front else 1, "fti": 4 if front else 3,
            "titar": 5 if front else 4, "tip": 6 if front else 5}
    names = ["ThC", "CTr", "TrF", "FTi", "TiTar"] if not front else \
            ["ThC1", "ThC3", "CTr", "TrF", "FTi", "TiTar"]
    theta = np.loadtxt(os.path.join(gait_angles_dir("uniform"), f"{sleg}.csv"),
                       delimiter=",")[:, 1:]
    tip_local, tibia = _tip_in_tibia(model, data, suffix)
    bodies = {"thc": model.body("torso").id,
              "ctr": model.body(f"{suffix}_trochanter_link").id,
              "fti": tibia, "titar": tibia, "tip": tibia}
    acc = {k: [] for k in cols}
    shift = []
    for k in range(len(theta)):
        data.qpos[:] = 0
        for jt, a in zip(names, theta[k]):
            if jt not in ("ThC", "TiTar"):
                data.qpos[model.joint(f"{jt}_{suffix}").qposadr[0]] = a
        mujoco.mj_kinematics(model, data)
        tip_w = data.xmat[tibia].reshape(3, 3) @ tip_local + data.xpos[tibia]
        shift.append(tip_w - P @ s.foot[k])
    shift = np.mean(shift, axis=0)               # solver frame -> model frame
    for k in range(len(theta)):
        data.qpos[:] = 0
        for jt, a in zip(names, theta[k]):
            if jt not in ("ThC", "TiTar"):
                data.qpos[model.joint(f"{jt}_{suffix}").qposadr[0]] = a
        mujoco.mj_kinematics(model, data)
        for key, col in cols.items():
            w = P @ s.jointPts[k, :, col] + shift
            b = bodies[key]
            acc[key].append(data.xmat[b].reshape(3, 3).T @ (w - data.xpos[b]))
    return {key: (bodies[key], np.mean(v, axis=0)) for key, v in acc.items()}


def directions(points):
    """Unit coxa, femur, tibia vectors from 5 keypoints [thc, ctr, fti, titar, tip]."""
    thc, ctr, fti, titar, tip = points
    v = [ctr - thc, fti - ctr, titar - fti]
    return [x / np.linalg.norm(x) for x in v]


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_XML)
    data = mujoco.MjData(model)
    snip = MotionSnippet()
    kp = snip.keypoints
    fly_pts = snip.fwdkin_egoxyz                       # (frames, 30, 3)
    n = fly_pts.shape[0]
    print(f"Fly clip: {n} frames at {snip.data_fps} Hz\n")
    print("leg  joint  fly DOF                          sign  offset(deg)  R^2   "
          "robot range (deg)   fit dir err (deg, median)")
    for leg, (sleg, suffix) in LEGS.items():
        rk = robot_keypoints_local(model, data, sleg, suffix)
        order = ["thc", "ctr", "fti", "titar", "tip"]
        fly_idx = [kp.index(k) for k in kp if k[0] == leg]      # 5 per leg, prox->dist
        joints = ROBOT_JOINTS[leg[1]]
        adr = [model.joint(f"{j}_{suffix}").qposadr[0] for j in joints]
        lo = np.array([model.jnt_range[model.joint(f"{j}_{suffix}").id][0] for j in joints])
        hi = np.array([model.jnt_range[model.joint(f"{j}_{suffix}").id][1] for j in joints])
        use = [0, 1, 2] if leg[1] == "f" else [1, 2]            # coxa is fixed on mid/hind
        q = np.clip(np.zeros(len(joints)), lo, hi)
        sol, err = [], []
        for k in range(n):
            target = directions([FLY_TO_ROBOT @ fly_pts[k, i] for i in fly_idx])

            def resid(x):
                data.qpos[:] = 0
                data.qpos[adr] = x
                mujoco.mj_kinematics(model, data)
                pts = [data.xmat[b].reshape(3, 3) @ p + data.xpos[b]
                       for b, p in (rk[o] for o in order)]
                got = directions(pts)
                return np.concatenate([got[u] - target[u] for u in use])

            r = least_squares(resid, q, bounds=(lo - 1e-9, hi + 1e-9))
            q = r.x
            sol.append(q.copy())
            angs = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(
                r.fun.reshape(-1, 3), axis=1) / 2, 0, 1)))
            err.append(angs.max())
        sol = np.array(sol)
        li = snip.legs.index(leg)
        for ji, jt in enumerate(joints):
            fly = snip.joint_angles[:, li, snip.dofs_per_leg.index(FLY_DOF_FOR[jt])]
            A = np.c_[fly, np.ones(n)]
            (a, b), *_ = np.linalg.lstsq(A, sol[:, ji], rcond=None)
            pred = A @ [a, b]
            r2 = 1 - np.sum((sol[:, ji] - pred) ** 2) / max(np.sum((sol[:, ji] - sol[:, ji].mean()) ** 2), 1e-12)
            dof = "-".join(FLY_DOF_FOR[jt])
            at_limit = np.mean((sol[:, ji] <= lo[ji] + 1e-3) | (sol[:, ji] >= hi[ji] - 1e-3))
            print(f"{leg:3s}  {jt:5s}  {dof:31s}  {a:+5.2f}  {np.degrees(b):9.1f}  {r2:5.2f}  "
                  f"[{np.degrees(sol[:, ji].min()):6.1f}, {np.degrees(sol[:, ji].max()):6.1f}]"
                  f"{'  at limit %d%%' % (100 * at_limit) if at_limit > 0.01 else '':16s}"
                  f"  {np.median(err):5.1f}")
        print()


if __name__ == "__main__":
    main()
