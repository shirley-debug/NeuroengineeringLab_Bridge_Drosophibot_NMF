"""
build_body_plan.py

Writes Drosophibot II's QuickIK body plan (drosophibot_body_plan.json) from the
MuJoCo model, so the robot can be retargeted with the lab's IK pipeline: the
same pipeline that fits NeuroMechFly to tracked fly keypoints
(QuickIK's benchmark/assets/neuromechfly_ypr_legs.json), with the robot's body
plan in place of the fly's.

QuickIK body plan (https://nely-epfl.github.io/quickik/getting-started/body-plan/):
a tree of joints; each joint has an offset (position + rotation) from its parent
and a list of DOFs, and every joint doubles as a keypoint. QuickIK applies, per
joint: origin = parent origin + parent rotation * offset_pos; rotation = parent
rotation * offset_quat; then each hinge DOF rotates about its axis in that local
frame (src/forward.rs).

How the robot maps onto it
  - root "torso": floating base, frame = world axes at the torso origin with
    every joint at 0 (x right, y forward, z up; the fly keypoints are rotated
    into the same axes by FLY_TO_ROBOT).
  - one node per hinge joint (22), at the hinge anchor, oriented like its MuJoCo
    body, axis = the MuJoCo joint axis. Built at qpos = 0, so a QuickIK DOF
    angle IS the model's joint angle (solver convention), and limits = the
    model's enforced joint ranges (joint_limits.csv). Neutral = the standing
    keyframe (uniform-floor rest pose).
  - five zero-DOF keypoint nodes per leg, the same five points as the fly
    recording and NeuroMechFly's body plan: <leg>_thc (body-coxa), _ctr
    (coxa-femur), _fti (femur-tibia), _titar (tibia-tarsus), _claw (tarsus tip),
    placed by keypoints_cad.robot_keypoints (CAD-based: on the hinges;
    mid/hind body-coxa one scaled-fly coxa length in from the CTr hinge).

The joint nodes are not tracked (give them weight 0 / missing); only the
<leg>_<point> nodes are.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_b_retargeting/quickik/build_body_plan.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import json
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTING = PATHS.PART_A
sys.path.insert(0, TESTING)
from retarget_explore import LEGS   # noqa: E402
from keypoints_cad import robot_keypoints   # the robot's 5 points per leg (CAD-based)

MODEL_XML = os.path.join(TESTING, "full_fly_physics.xml")
GRAVITY_XML = os.path.join(TESTING, "full_fly_physics_gravity.xml")
OUT_JSON = os.path.join(HERE, "drosophibot_body_plan.json")
POINTS = ["thc", "ctr", "fti", "titar", "tip"]
POINT_NAME = {"thc": "thc", "ctr": "ctr", "fti": "fti", "titar": "titar", "tip": "claw"}


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def rest_angles():
    """{joint name: angle} from the uniform-floor standing keyframe."""
    m = mujoco.MjModel.from_xml_path(GRAVITY_XML)
    key = m.key("standing")
    return {m.joint(j).name: float(key.qpos[m.jnt_qposadr[j]])
            for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}


def build(source=None, fixed_base=False):
    """source: robot point set (keypoints_cad.robot_keypoints: "cad" default, or "animatlab").
    fixed_base: torso held still in the IK (per-leg targets)."""
    model = mujoco.MjModel.from_xml_path(MODEL_XML)
    data = mujoco.MjData(model)
    rk = {leg: robot_keypoints(model, data, sleg, suffix, source)
          for leg, (sleg, suffix) in LEGS.items()}
    data.qpos[:] = 0
    mujoco.mj_kinematics(model, data)
    torso = model.body("torso").id
    neutral = rest_angles()

    # frames (origin, rotation) of every node, world coordinates at qpos = 0
    frames = {"torso": (data.xpos[torso].copy(), np.eye(3))}
    body_node = {torso: "torso"}         # body id -> node carrying that body's motion
    nodes = [{"name": "torso", "parent": None, "offset_pos": [0.0, 0.0, 0.0],
              "offset_quat": [1.0, 0.0, 0.0, 0.0], "weight_scaler": 1.0, "dofs": []}]

    def parent_node_of(body):
        b = body
        while b not in body_node:
            b = model.body_parentid[b]
        return body_node[b]

    def add_node(name, parent, origin, R, dofs):
        p_origin, p_R = frames[parent]
        nodes.append({
            "name": name, "parent": parent,
            "offset_pos": (p_R.T @ (origin - p_origin)).tolist(),
            "offset_quat": mat2quat(p_R.T @ R).tolist(),
            "weight_scaler": 1.0, "dofs": dofs})
        frames[name] = (origin, R)

    # bodies in tree order (MuJoCo body ids are parents-first)
    for b in range(1, model.nbody):
        jnts = [j for j in range(model.njnt) if model.jnt_bodyid[j] == b
                and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        if not jnts:
            continue
        assert len(jnts) == 1, f"body {model.body(b).name} has {len(jnts)} hinges"
        j = jnts[0]
        name = model.joint(j).name
        lo, hi = (float(x) for x in model.jnt_range[j])
        add_node(name, parent_node_of(model.body_parentid[b]),
                 data.xanchor[j].copy(), data.xmat[b].reshape(3, 3).copy(),
                 [{"type": "hinge", "axis": model.jnt_axis[j].tolist(),
                   "neutral": neutral[name],
                   "limits": [lo, hi] if model.jnt_limited[j] else None,
                   "weight_scaler": 1.0, "x-name": name}])
        body_node[b] = name

    # the five tracked keypoints per leg, as zero-DOF nodes
    for leg in LEGS:
        for key in POINTS:
            b, p = rk[leg][key]
            parent = parent_node_of(b)
            origin = data.xmat[b].reshape(3, 3) @ p + data.xpos[b]
            add_node(f"{leg}_{POINT_NAME[key]}", parent, origin, frames[parent][1], [])

    return {"fixed_base": fixed_base,
            "x-name": "drosophibot_ii",
            "x-source": "shirley-testing/part_b_retargeting/quickik/build_body_plan.py from full_fly_physics.xml; "
                        "units m; axes x right, y forward, z up; DOF angle = model joint angle",
            "joints": nodes}


def main():
    plan = build()
    with open(OUT_JSON, "w") as f:
        json.dump(plan, f, indent=2)
    n_dof = sum(len(j["dofs"]) for j in plan["joints"])
    tracked = [j["name"] for j in plan["joints"] if not j["dofs"] and j["parent"]]
    print(f"Wrote {OUT_JSON}: {len(plan['joints'])} nodes, {n_dof} DOFs, "
          f"{len(tracked)} tracked keypoints ({', '.join(tracked[:5])}, ...)")


if __name__ == "__main__":
    main()
