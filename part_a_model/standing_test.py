"""
standing_test.py

Checks whether the robot can hold itself up under gravity. Loads
full_fly_physics_gravity.xml (free torso, gravity, floor, foot contacts;
written by add_floor_and_gravity.py), starts from its "standing" keyframe
(every servo holding the BRDF-Solver resting posture, lowest foot 0.5 mm above
the floor) and lets go.

Prints, over time: how far the torso drops, how much it tilts, the joint
furthest from its commanded angle, how many servos are at their torque limit,
and which feet touch the floor.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_a_model/standing_test.py            # print results
    .venv/bin/mjpython shirley-testing/part_a_model/standing_test.py --view   # watch it
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import sys
import time
import argparse
import numpy as np
import mujoco

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from gait_versions import STANDING_KEYFRAME, DEFAULT_GAIT, add_gait_argument
MODEL_XML = os.path.join(PATHS.PART_A, "full_fly_physics_gravity.xml")

LEGS = {"LH": "hind1", "RH": "hind2", "LM": "mid1", "RM": "mid2",
        "LF": "frontL", "RF": "frontR"}
REPORT_TIMES = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0]


def load_standing(gait=DEFAULT_GAIT):
    """Model and data reset to the gait's standing keyframe ('standing' for the
    uniform-floor gait, 'standing_per_leg' for the per-leg one), plus
    {joint name: commanded angle} for every actuated joint."""
    model = mujoco.MjModel.from_xml_path(MODEL_XML)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(STANDING_KEYFRAME[gait]).id)
    mujoco.mj_forward(model, data)
    targets = {model.actuator(i).name: float(data.ctrl[i]) for i in range(model.nu)}
    return model, data, targets


def foot_geoms(model):
    feet = {}
    for leg, suffix in LEGS.items():
        mesh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, f"{suffix}_tarsus_tip")
        feet[leg] = int(np.where((model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
                                 & (model.geom_dataid == mesh))[0][0])
    return feet


def feet_on_floor(model, data, feet):
    floor = model.geom("floor").id
    touching = set()
    for c in data.contact[:data.ncon]:
        for leg, g in feet.items():
            if {c.geom1, c.geom2} == {g, floor}:
                touching.add(leg)
    return touching


def tilt_deg(R, R0):
    """Torso tilt since the start, in the world frame (x right, y forward, z up):
    pitch > 0 = nose up, roll > 0 = right side up."""
    Rw = R @ R0.T
    pitch = np.degrees(np.arcsin(np.clip((Rw @ [0, 1, 0])[2], -1, 1)))
    roll = np.degrees(np.arcsin(np.clip((Rw @ [1, 0, 0])[2], -1, 1)))
    return roll, pitch


def report_line(model, data, feet, z0, R0, targets):
    torso = model.body("torso").id
    touching = feet_on_floor(model, data, feet)
    roll, pitch = tilt_deg(data.xmat[torso].reshape(3, 3), R0)
    errs = {n: abs(data.qpos[model.joint(n).qposadr[0]] - a) for n, a in targets.items()}
    worst = max(errs, key=errs.get)
    lim = model.actuator_forcerange[:, 1]
    sat = int(np.sum(np.abs(data.actuator_force) >= 0.99 * lim))
    feet_str = " ".join(l if l in touching else "--" for l in LEGS)
    return (f"{data.time:5.2f}  {(data.xpos[torso][2] - z0) * 1000:8.1f}  {roll:6.1f}  "
            f"{pitch:6.1f}  {np.degrees(errs[worst]):5.1f} {worst:12s} {sat:3d}   {feet_str}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--view", action="store_true", help="watch in the viewer (mjpython on macOS)")
    p.add_argument("--duration", type=float, default=10.0)
    add_gait_argument(p)
    args = p.parse_args()

    model, data, targets = load_standing(args.gait)
    feet = foot_geoms(model)
    torso = model.body("torso").id
    z0, R0 = data.xpos[torso][2], data.xmat[torso].reshape(3, 3).copy()
    mass = model.body_subtreemass[torso]
    print(f"Robot mass {mass:.2f} kg (weight {mass * 9.81:.1f} N). Servos holding the "
          f"solver resting posture, {args.gait}-floor gait "
          f"('{STANDING_KEYFRAME[args.gait]}' keyframe).\n")
    print("    t  torso dz  roll   pitch   worst joint error    servos   feet on floor")
    print("  (s)      (mm)  (deg)  (deg)  (deg)               at limit")

    if args.view:
        from mujoco import viewer as mj_viewer
        with mj_viewer.launch_passive(model, data) as viewer:
            wall0 = time.time()
            while viewer.is_running():
                while data.time < time.time() - wall0:
                    mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(0.005)
        return

    pending = list(REPORT_TIMES)
    while data.time <= args.duration + 1e-9:
        if pending and data.time >= pending[0] - 1e-9:
            print(report_line(model, data, feet, z0, R0, targets))
            pending.pop(0)
        mujoco.mj_step(model, data)


if __name__ == "__main__":
    main()
