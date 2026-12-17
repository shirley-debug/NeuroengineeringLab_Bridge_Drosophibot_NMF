"""
keypoints_cad.py

The robot's 5 points per leg, defined from the CAD (the MuJoCo model) instead of
from the BRDF-Solver's AnimatLab model, and a check of how well each version
matches the fly before any retargeting.

Why: retarget_explore.robot_keypoints_local takes the points from the solver's
simplified AnimatLab model, lined up with the MuJoCo model only at the foot. Its
coxa-femur and knee points end up 2-8.5 mm off the robot's real CTr and FTi
hinge lines, its segment lengths change as the joints move, and its mid/hind coxa is 13 mm (fly: 29-32 mm). No IK solver can fix points that
are defined in the wrong place.

CAD-based definitions (all on the model with every joint at 0; each point is
pinned to the robot part it belongs to, so it moves with it):
  5 claw          the tip of the tarsus-tip part: its vertex farthest from the knee.
  4 tibia-tarsus  no joint on the robot (the tarsus is fixed), so its place along
                  the rigid lower leg is a choice. Used: along knee -> start of the
                  tarsus part -> claw, at the fly's tibia : tarsus ratio for that leg
                  ("fly ratio"). Alternative: where the tarsus part starts in the CAD
                  ("CAD junction"), which gives a short tibia and a long tarsus.
  3 femur-tibia   the FTi hinge: the point on its axis closest to point 4, so it
                  sits in the middle of the leg, not at the side of the servo.
  2 coxa-femur    the CTr hinge: the point on its axis closest to point 3.
  1 body-coxa     front legs: the ThC1 hinge, the point on its axis closest to point 2.
                  mid/hind legs (no joint): options --
                    "fly-mean" (used) point 2 minus the fly's average coxa vector
                            (scaled, left/right mirrored and averaged): the body-coxa
                            point sits where the fly's does relative to its coxa-femur
                            joint, so the coxa points the way the fly's does on average
                    "zero"  the same spot as point 2 (the robot has no coxa)
                    "fly"   point 2 moved straight in toward the body midline by the
                            fly's coxa length. Rejected: the fly's coxa hangs down and
                            forward, so this shifted every target by a coxa length
A hinge is a line, so "on the hinge" needs a rule: closest point to the next point
down the leg puts it on the leg's centre line.

Checks that need no retargeting (printed):
  segment lengths between consecutive points (coxa 1-2, femur 2-3, tibia 3-4,
  tarsus 4-5) vs the scaled fly (x170), left/right symmetry, distance of each
  point from the hinge it stands for.

robot_keypoints() (CAD, "fly-mean" coxa) is what retarget_fly_recording.py and the
QuickIK scripts (quickik/) use; set KEYPOINT_SOURCE = "animatlab" for the old points.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_b_retargeting/keypoints_cad.py
Writes shirley-testing/outputs/keypoints/segment_lengths.png.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import functools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from retarget_explore import robot_keypoints_local, FLY_TO_ROBOT, LEGS   # noqa: E402

MODEL_XML = os.path.join(PATHS.PART_A, "full_fly_physics.xml")
OUT = os.path.join(PATHS.OUTPUTS, "keypoints")
POINTS = ["thc", "ctr", "fti", "titar", "tip"]
SEGMENTS = ["coxa (1-2)", "femur (2-3)", "tibia (3-4)", "tarsus (4-5)"]
SCALE = 200.6 / 1.181    # fly -> robot length scale (x170): robot / fly mid lower leg, as in Methods B2
TARSUS_END_MM = 3.0      # vertices within this of the tarsus part's near end define point 4


def _mesh_world(model, data, mesh_name):
    mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, mesh_name)
    g = int(np.where((model.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (model.geom_dataid == mid))[0][0])
    a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
    return model.mesh_vert[a:a + n] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]


def _closest_on_axis(data, j, p):
    a, u = data.xanchor[j], data.xaxis[j] / np.linalg.norm(data.xaxis[j])
    return a + np.dot(p - a, u) * u


KEYPOINT_SOURCE = "cad"   # the robot points every retargeting script uses: "cad" or "animatlab"


def robot_keypoints(model, data, sleg, suffix, source=None):
    """The robot's 5 points per leg used by all retargeting scripts:
    {point: (body id, point in that body's frame)}. Default: CAD-based, mid/hind
    body-coxa point one scaled-fly coxa length in from the CTr hinge ("fly coxa").
    source="animatlab" gives the old solver-based points (retarget_explore)."""
    source = source or KEYPOINT_SOURCE
    if source == "animatlab":
        return robot_keypoints_local(model, data, sleg, suffix)
    leg = next(l for l, (sl, sf) in LEGS.items() if sf == suffix)
    return robot_keypoints_cad(model, data, suffix, "fly-mean", fly_coxa_vec_m=fly_mean_coxa_vector_m(leg),
                               tibia_fraction=fly_tibia_fraction(leg))


@functools.lru_cache(maxsize=None)
def fly_mean_coxa_vector_m(leg):
    """The fly's average coxa (body-coxa -> coxa-femur point) for this leg pair, in
    robot axes, scaled x170, metres. Left and mirrored right legs are averaged so
    the robot stays symmetric; returned for `leg`'s side."""
    from flygym_demo.spotlight_data import MotionSnippet
    s = MotionSnippet()
    def mean_vec(l):
        idx = [i for i, k in enumerate(s.keypoints) if k[0] == l]
        P = s.fwdkin_egoxyz[:, idx, :] @ FLY_TO_ROBOT.T
        return (P[:, 1] - P[:, 0]).mean(axis=0) * SCALE / 1000
    left, right = mean_vec("l" + leg[1]), mean_vec("r" + leg[1])
    mirror = np.array([-1.0, 1.0, 1.0])            # robot x = right
    v = 0.5 * (left + right * mirror)               # left-side vector
    return tuple(v if leg[0] == "l" else v * mirror)


@functools.lru_cache(maxsize=None)
def fly_tibia_fraction(leg):
    """The fly's tibia / (tibia + tarsus) for this leg pair (left and right averaged)."""
    from flygym_demo.spotlight_data import MotionSnippet
    s = MotionSnippet()
    fr = []
    for l in ("l" + leg[1], "r" + leg[1]):
        idx = [i for i, k in enumerate(s.keypoints) if k[0] == l]
        P = s.fwdkin_egoxyz[:, idx, :]
        tib = np.linalg.norm(P[:, 3] - P[:, 2], axis=1).mean()
        tar = np.linalg.norm(P[:, 4] - P[:, 3], axis=1).mean()
        fr.append(tib / (tib + tar))
    return float(np.mean(fr))


@functools.lru_cache(maxsize=None)
def fly_coxa_length_mm(leg):
    from flygym_demo.spotlight_data import MotionSnippet
    s = MotionSnippet()
    idx = [i for i, k in enumerate(s.keypoints) if k[0] == leg]
    P = s.fwdkin_egoxyz[:, idx, :]
    return float(np.linalg.norm(P[:, 1] - P[:, 0], axis=1).mean() * SCALE)


def robot_keypoints_cad(model, data, suffix, coxa="zero", fly_coxa_mm=None, fly_coxa_vec_m=None,
                        tibia_fraction=None):
    """{point: (body id, point in that body's frame)}, like robot_keypoints_local."""
    data.qpos[:] = 0
    mujoco.mj_kinematics(model, data)
    j = lambda name: model.joint(f"{name}_{suffix}").id
    fti_j, ctr_j = j("FTi"), j("CTr")
    tib = model.jnt_bodyid[fti_j]
    knee0 = data.xanchor[fti_j].copy()
    tip_v = _mesh_world(model, data, f"{suffix}_tarsus_tip")
    p5 = tip_v[np.argmax(np.linalg.norm(tip_v - knee0, axis=1))]
    tv = _mesh_world(model, data, f"{suffix}_tarsus")
    u = (p5 - knee0) / np.linalg.norm(p5 - knee0)
    s = (tv - knee0) @ u
    p4 = tv[s <= s.min() + TARSUS_END_MM / 1000].mean(axis=0)     # where the tarsus part starts
    p3 = _closest_on_axis(data, fti_j, p4)
    if tibia_fraction is not None:
        # no joint here: place point 4 along knee -> tarsus start -> claw so that
        # tibia : tarsus splits the lower leg in the fly's ratio
        a, b = np.linalg.norm(p4 - p3), np.linalg.norm(p5 - p4)
        d = tibia_fraction * (a + b)
        p4 = p3 + (p4 - p3) * d / a if d <= a else p4 + (p5 - p4) * (d - a) / b
    p2 = _closest_on_axis(data, ctr_j, p3)
    torso = model.body("torso").id
    if suffix.startswith("front"):
        p1 = _closest_on_axis(data, j("ThC1"), p2)
    elif coxa == "zero":
        p1 = p2.copy()
    elif coxa == "fly-mean":
        p1 = p2 - np.asarray(fly_coxa_vec_m)     # where the fly's body-coxa point sits, on average
    else:
        inward = np.array([-np.sign(p2[0] - data.xpos[torso][0]), 0.0, 0.0])
        p1 = p2 + inward * fly_coxa_mm / 1000
    world = {"thc": (torso, p1), "ctr": (model.jnt_bodyid[ctr_j], p2), "fti": (tib, p3),
             "titar": (tib, p4), "tip": (tib, p5)}
    return {k: (b, data.xmat[b].reshape(3, 3).T @ (p - data.xpos[b])) for k, (b, p) in world.items()}


def segment_lengths(model, data, kp, suffix, n_samples=200, seed=0):
    """(mean, min, max) of each segment length in mm over random joint angles."""
    rng = np.random.default_rng(seed)
    jids = [jj for jj in range(model.njnt) if model.joint(jj).name.endswith("_" + suffix)]
    L = []
    for _ in range(n_samples):
        data.qpos[:] = 0
        for jj in jids:
            lo, hi = model.jnt_range[jj]
            data.qpos[model.jnt_qposadr[jj]] = rng.uniform(lo, hi)
        mujoco.mj_kinematics(model, data)
        W = [data.xmat[b].reshape(3, 3) @ p + data.xpos[b] for b, p in (kp[k] for k in POINTS)]
        L.append([np.linalg.norm(W[i + 1] - W[i]) * 1000 for i in range(4)])
    L = np.array(L)
    return L.mean(0), L.min(0), L.max(0)


def main():
    from flygym_demo.spotlight_data import MotionSnippet
    model = mujoco.MjModel.from_xml_path(MODEL_XML)
    data = mujoco.MjData(model)
    snip = MotionSnippet()
    versions = {}
    fly_len = {}
    for leg, (sleg, suffix) in LEGS.items():
        idx = [i for i, k in enumerate(snip.keypoints) if k[0] == leg]
        P = snip.fwdkin_egoxyz[:, idx, :] * SCALE
        fly_len[leg] = np.array([np.linalg.norm(P[:, i + 1] - P[:, i], axis=1).mean() for i in range(4)])
        cox = fly_coxa_length_mm(leg)
        versions.setdefault("AnimatLab (old)", {})[leg] = robot_keypoints_local(model, data, sleg, suffix)
        versions.setdefault("CAD, zero coxa", {})[leg] = robot_keypoints_cad(model, data, suffix, "zero")
        versions.setdefault("CAD, fly coxa", {})[leg] = robot_keypoints_cad(model, data, suffix, "fly", cox)
        versions.setdefault("CAD, used", {})[leg] = robot_keypoints(model, data, sleg, suffix)

    print("Segment lengths (mm, mean over random poses; [min-max] if the length changes with the joints)\n")
    rows = {}
    for leg in LEGS:
        print(f"{leg}: fly x{SCALE:.0f} " + "  ".join(f"{s.split()[0]} {v:5.0f}" for s, v in zip(SEGMENTS, fly_len[leg])))
        for name, V in versions.items():
            mean, lo, hi = segment_lengths(model, data, V[leg], LEGS[leg][1])
            rows[(name, leg)] = mean
            cells = []
            for i in range(4):
                c = f"{mean[i]:5.0f}"
                if hi[i] - lo[i] > 1:
                    c += f" [{lo[i]:.0f}-{hi[i]:.0f}]"
                cells.append(f"{SEGMENTS[i].split()[0]} {c}")
            print(f"     {name:16s} " + "  ".join(cells))
    print("\nLeft/right mismatch of the same segment (mm, largest over the 4 segments):")
    for name in versions:
        print(f"  {name:16s} " + "  ".join(
            f"{p}: {np.max(np.abs(rows[(name, 'l' + p)] - rows[(name, 'r' + p)])):4.1f}" for p in ("f", "m", "h")))
    print("\nDistance of points 2 and 3 from the CTr / FTi hinge axes (mm), qpos = 0:")
    data.qpos[:] = 0
    mujoco.mj_kinematics(model, data)
    for name, V in versions.items():
        out = []
        for leg, (sleg, suffix) in LEGS.items():
            dd = []
            for key, jn in (("ctr", "CTr"), ("fti", "FTi")):
                b, p = V[leg][key]
                w = data.xmat[b].reshape(3, 3) @ p + data.xpos[b]
                jj = model.joint(f"{jn}_{suffix}").id
                dd.append(np.linalg.norm(w - _closest_on_axis(data, jj, w)) * 1000)
            out.append(f"{leg} {dd[0]:4.1f}/{dd[1]:4.1f}")
        print(f"  {name:16s} " + "  ".join(out))

    # figure: segment lengths per leg pair (left legs; right legs mirror them)
    os.makedirs(OUT, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), tight_layout=True)
    names = [f"fly x{SCALE:.0f}"] + list(versions)
    colors = ["#555555", "#e53935", "#1e88e5", "#43a047", "#8e24aa"]
    for ax, (leg, title) in zip(axes, [("lf", "Front leg"), ("lm", "Mid leg"), ("lh", "Hind leg")]):
        x = np.arange(4)
        for i, (nm, c) in enumerate(zip(names, colors)):
            vals = fly_len[leg] if nm == names[0] else rows[(nm, leg)]
            ax.bar(x + (i - 2) * 0.16, vals, 0.16, label=nm, color=c)
        ax.set_xticks(x, SEGMENTS)
        ax.set_title(f"{title} (left)")
        ax.set_ylabel("length between points (mm)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    path = os.path.join(OUT, "segment_lengths.png")
    fig.savefig(path, dpi=120)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
