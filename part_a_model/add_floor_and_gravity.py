"""
add_floor_and_gravity.py

Step 4 (last script): turns full_fly_physics.xml (torso fixed in space, no
gravity, no contacts: for checking joint motion in the air) into
full_fly_physics_gravity.xml, a free-standing robot for standing and walking
tests. Run AFTER add_physical_props.py.

What it changes
  1. Free joint on the torso: the whole robot can move, tilt and fall as one
     piece; the legs stay attached by their hinges.
  2. Gravity on: (0, 0, -9.81) m/s^2.
  3. A flat floor at z = 0.
  4. Contacts between the floor and the six tarsus tips only (every other
     geom still has contacts off: legs overlap their mounts as convex hulls).
  5. Timestep 1 ms (instead of MuJoCo's 2 ms default), for stable contacts.
  6. Two keyframes, one per BRDF-Solver gait (see gait_versions.py):
     "standing" (uniform floor) and "standing_per_leg" (per-leg floor). Each
     puts every joint and servo command at that run's resting posture
     (anglesRest), with the robot placed so its lowest foot is 0.5 mm above the
     floor. The fixed-torso keyframes of
     full_fly_physics.xml are dropped (they no longer fit: the free joint adds
     7 numbers to qpos).

The resting posture is the solver's standing pose: each joint near the middle
of its range with each foot at the solver's ground height (floorLevel). The
uniform-floor gait puts every foot at -0.19 m (simulation); the per-leg gait
uses hind -0.165, mid -0.190, front -0.180 m to pre-compensate the physical
robot's sag and gear play (dissertation Table 3.8), so with it not all feet
touch a flat floor at first.

INPUTS
  full_fly_physics.xml
  solver_runs/<gait>/solver_rest_pose.mat   (matlab/export_solver_results.m)

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_a_model/add_floor_and_gravity.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import numpy as np
import scipy.io as sio
import mujoco

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_XML = os.path.join(PATHS.PART_A, "full_fly_physics.xml")
OUTPUT_XML = os.path.join(PATHS.PART_A, "full_fly_physics_gravity.xml")
import sys
sys.path.insert(0, SCRIPT_DIR)
from gait_versions import SOLVER_GAITS, STANDING_KEYFRAME, solver_rest_pose_mat

LEGS = {"LH": "hind1", "RH": "hind2", "LM": "mid1", "RM": "mid2",
        "LF": "frontL", "RF": "frontR"}
SOLVER_JOINTS = {"mid_hind": ["ThC", "CTr", "TrF", "FTi", "TiTar"],
                 "front": ["ThC1", "ThC3", "CTr", "TrF", "FTi", "TiTar"]}
NOT_IN_MODEL = {"ThC", "TiTar"}
GRAVITY = [0.0, 0.0, -9.81]
TIMESTEP = 0.001          # s
DROP_CLEARANCE = 0.0005   # m; lowest foot starts this far above the floor


def rest_targets(gait):
    """{model joint name: resting angle (rad)} from that gait's solver_rest_pose.mat."""
    d = sio.loadmat(solver_rest_pose_mat(gait), squeeze_me=True)
    out = {}
    for i, (leg, suffix) in enumerate(LEGS.items()):
        angles = np.atleast_1d(d["anglesRest"][i])
        names = SOLVER_JOINTS["front" if leg.endswith("F") else "mid_hind"]
        for jt, a in zip(names, angles):
            if jt not in NOT_IN_MODEL:
                out[f"{jt}_{suffix}"] = float(a)
    return out


def lowest_foot_z(model, data):
    """World z of the lowest tarsus-tip vertex over all six feet."""
    z = []
    for suffix in LEGS.values():
        mesh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, f"{suffix}_tarsus_tip")
        g = int(np.where((model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
                         & (model.geom_dataid == mesh))[0][0])
        a, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        w = model.mesh_vert[a:a + n] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        z.append(w[:, 2].min())
    return float(min(z))


def main():
    spec = mujoco.MjSpec.from_file(INPUT_XML)
    spec.option.gravity = GRAVITY
    spec.option.timestep = TIMESTEP
    for key in list(spec.keys):
        spec.delete(key)
    spec.body("torso").add_freejoint(name="torso_free")
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[3, 3, 0.1], contype=1, conaffinity=1,
                            rgba=[0.85, 0.85, 0.82, 1])
    for g in spec.geoms:
        if g.meshname.endswith("_tarsus_tip"):
            g.contype, g.conaffinity = 1, 1

    # one standing keyframe per gait: rest pose, servos commanded to it,
    # lowest foot just above the floor
    model = spec.compile()
    for gait in SOLVER_GAITS:
        data = mujoco.MjData(model)
        for name, a in rest_targets(gait).items():
            data.qpos[model.joint(name).qposadr[0]] = a
            data.ctrl[model.actuator(name).id] = a
        mujoco.mj_kinematics(model, data)
        free = model.joint("torso_free").qposadr[0]
        data.qpos[free + 2] -= lowest_foot_z(model, data) - DROP_CLEARANCE
        spec.add_key(name=STANDING_KEYFRAME[gait], time=0,
                     qpos=data.qpos.tolist(), ctrl=data.ctrl.tolist())

    spec.compile()
    with open(OUTPUT_XML, "w") as f:
        f.write(spec.to_xml())

    check = mujoco.MjModel.from_xml_path(OUTPUT_XML)
    torso = check.body("torso").id
    print(f"Wrote {os.path.basename(OUTPUT_XML)}: free joint on the torso, gravity "
          f"{GRAVITY[2]} m/s^2, floor, foot contacts, timestep {TIMESTEP * 1000:.0f} ms, "
          f"keyframes {', '.join(STANDING_KEYFRAME.values())}. Robot mass {check.body_subtreemass[torso]:.2f} kg.")


if __name__ == "__main__":
    main()
