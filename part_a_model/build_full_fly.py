"""
build_full_fly.py

Builds the whole 6-legged robot as a MuJoCo model (full_fly.xml) from the
Fusion 360 export, with every joint in the BRDF-Solver's joint-angle
convention: qpos = the solver's angle for that joint (thetaPlot), and the
dissertation's Table 4.1 limits apply as given.

WHAT IT DOES
  1. Places every part from fusion_tree.csv (world = R @ local + t).
  2. Finds each servo's output axis on its STL (find_output_axis.py) and
     puts a hinge there; each moving link becomes a <body> whose frame sits
     on the joint with local z along the hinge axis.
  3. Sets each hinge's axis direction and zero (ref=) from the solver
     (solver_convention.py): the XML is built once with every hinge on +z and
     ref 0, the solver's own leg poses are fitted to find each joint's sign
     and offset, and the XML is rebuilt with those.

INPUTS
  - fusion_tree.csv, stls/*.stl              (Fusion 360 export)
  - solver_kinematics.mat, gait_angles/*.csv (MATLAB export from BRDF-Solver)
  - find_output_axis.py, solver_convention.py (helpers, same folder)

BODY TREE: a shared thorax-mount body per leg pair, with two sibling leg
chains branching off it, all nested under the torso.

WHY BRANCHING, NOT 6 INDEPENDENT TREES:
Checking fusion_tree.csv confirms each side-pair (front, mid, hind) is
built around ONE physically shared mounting part with a servo bolted to
each of its two faces -- not two separate copies of that part:
  - mid:   ONE "Middle Legs Thorax Attachment_XSeries", two XM-540s
  - hind:  ONE "Hind Legs Thorax Attachment Alt_XSeries", two XM-540s
  - front: ONE "Thorax Front", plus per-side FR07-S101 + MX-28T_R
So each pair is modeled as one "unit": a single anchor body carrying BOTH
sides' fixed-mount geoms, with two sibling <body> chains (left/right leg)
branching off of it -- mirroring the real assembly, not duplicating parts.

LEG SHAPES:
  mid / hind (4 bodies):   base -> trochanter -> femur -> tibia
  front (6 bodies):        base -> thc_bridge -> coxa -> trochanter -> femur -> tibia
  (front has an extra 2-body "ThC" gimbal stage -- two hinges in series,
  via MX-28T_R #1 then MX-28T_R #2 -- giving the front leg 2 DOF at the
  thorax instead of the 1 DOF hip mid/hind legs have)

MISSING STLs: a leg-pair unit whose STLs are not all in stls/ is skipped
and listed at the end, instead of crashing.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_a_model/build_full_fly.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import pandas as pd, numpy as np, trimesh
from scipy.spatial.transform import Rotation
from find_output_axis import find_output_axis

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FUSION_TREE_CSV = os.path.join(PATHS.PART_A, "fusion_tree.csv")
STL_MESHDIR = "stls"
OUTPUT_XML = os.path.join(PATHS.PART_A, "full_fly.xml")

t = pd.read_csv(FUSION_TREE_CSV)


# ---------------------------------------------------------------- helpers
# (same math as the single-leg prototype in archive/build_mid_leg.py)

def get_transform(path):
    row = t[t.path == path].iloc[0]
    R = np.array([[row.r00, row.r01, row.r02],
                  [row.r10, row.r11, row.r12],
                  [row.r20, row.r21, row.r22]])
    p = np.array([row.x_mm, row.y_mm, row.z_mm])
    return R, p


def get_servo_local_axis(stl_filename):
    mesh = trimesh.load(os.path.join(PATHS.PART_A, STL_MESHDIR, stl_filename))
    if hasattr(mesh, "dump"):
        mesh = trimesh.util.concatenate(mesh.dump())
    local_point, local_axis, _ = find_output_axis(mesh)
    return local_point, local_axis


def rotation_aligning_z_to(target_axis_world):
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, target_axis_world)
    c = np.dot(z, target_axis_world)
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3) if c > 0 else Rotation.from_rotvec(np.pi * np.array([1, 0, 0])).as_matrix()
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def quat_xyzw_to_wxyz(q):
    return [q[3], q[0], q[1], q[2]]


# ------------------------------------------- joint convention (axis, ref=)
# Every joint's axis direction and zero come from the BRDF-Solver, so the
# model uses the solver's joint-angle convention: a solver angle (thetaPlot)
# is sent to the model unchanged, and Table 4.1 limits (given in that
# convention) apply directly. See solver_convention.py.
#
# main() builds the XML twice: first with every hinge on +z and ref = 0
# (qpos 0 = CAD pose), fits sign s and offset c per joint so that
# qpos = s * solver_angle + c reproduces the solver's leg poses, then
# rebuilds with axis = s * z and ref = -s * c, which makes qpos = solver_angle.
JOINT_CONVENTION = {}   # joint name -> (axis_sign, ref_rad); empty = first pass


def fmt(v):
    return " ".join(f"{x:.5f}" for x in v)


# ------------------------------------------------------- shared state
asset_lines = []
seen_meshes = set()
missing_files = set()


def mesh_path_ok(stl_filename):
    """Check the STL exists before trying to load/tessellate it."""
    p = os.path.join(PATHS.PART_A, STL_MESHDIR, stl_filename)
    return os.path.isfile(p)


def register_mesh(stl, meshname):
    if meshname not in seen_meshes:
        asset_lines.append(f'<mesh name="{meshname}" file="{stl}" scale="0.001 0.001 0.001"/>')
        seen_meshes.add(meshname)


# --------------------------------------------- straight-chain builder
# One leg chain, built body by body (from archive/build_mid_leg.py), so
# it can be reused for EVERY leg (front/mid/hind), and so a shared base
# unit can call it twice (once per sibling side) instead of once.

def build_chain_xml(chain, i, parent_R, parent_t):
    entry = chain[i]
    joint = entry["joint"]

    if joint is None:
        # only used for a chain's own first link when it has NO shared
        # base above it (not used by mid/hind/front here, since all three
        # now hang off a shared unit body instead -- kept for completeness)
        _, ref_path, _ = entry["geoms"][0]
        body_R, body_t = get_transform(ref_path)
        joint_xml = ""
    else:
        R_servo, t_servo = get_transform(joint["servo_path"])
        local_pt, local_axis = get_servo_local_axis(joint["servo_stl"])
        joint_world = R_servo @ local_pt + t_servo
        R_align = rotation_aligning_z_to(local_axis / np.linalg.norm(local_axis))
        body_R = R_servo @ R_align
        body_t = joint_world
        # axis sign and ref= put the joint in the solver's convention
        # (see JOINT_CONVENTION); the body pos/quat stay the CAD pose.
        axis_sign, joint_ref = JOINT_CONVENTION.get(joint["name"], (1, 0.0))
        joint_xml = (f'<joint name="{joint["name"]}" type="hinge" pos="0 0 0" '
                     f'axis="0 0 {axis_sign}" ref="{joint_ref:.5f}" range="-1.57 1.57"/>')

    body_pos = parent_R.T @ (body_t - parent_t)
    body_quat = quat_xyzw_to_wxyz(Rotation.from_matrix(parent_R.T @ body_R).as_quat())

    geom_lines = []
    for stl, path, meshname in entry["geoms"]:
        register_mesh(stl, meshname)
        R_part, t_part = get_transform(path)
        R_in_body = body_R.T @ R_part
        t_in_body = body_R.T @ (t_part - body_t)
        q_in_body = quat_xyzw_to_wxyz(Rotation.from_matrix(R_in_body).as_quat())
        geom_lines.append(
            f'<geom type="mesh" mesh="{meshname}" '
            f'pos="{fmt(t_in_body / 1000.0)}" quat="{fmt(q_in_body)}"/>'
        )

    inner = ""
    if i + 1 < len(chain):
        inner = build_chain_xml(chain, i + 1, body_R, body_t)

    return (
        f'<body name="{entry["name"]}" pos="{fmt(body_pos / 1000.0)}" quat="{fmt(body_quat)}">\n'
        + joint_xml + "\n"
        + "\n".join(geom_lines) + "\n"
        + inner
        + "</body>\n"
    )


# --------------------------------------------------------- unit builder
# A "unit" = one shared, non-moving mount body (anchored the same
# one-time way base_link always was) with N sibling leg-chains branching
# off of it as separate <body> children -- not nested inside each other.

def build_unit_xml(unit, parent_R, parent_t):
    """A leg-pair unit (mid/hind/front), now nested under whatever parent
    frame it's given -- the torso body, not necessarily the world."""
    anchor_R, anchor_t = get_transform(unit["anchor_path"])

    geom_lines = []
    for stl, path, meshname in unit["base_geoms"]:
        register_mesh(stl, meshname)
        R_part, t_part = get_transform(path)
        R_in_body = anchor_R.T @ R_part
        t_in_body = anchor_R.T @ (t_part - anchor_t)
        q_in_body = quat_xyzw_to_wxyz(Rotation.from_matrix(R_in_body).as_quat())
        geom_lines.append(
            f'<geom type="mesh" mesh="{meshname}" '
            f'pos="{fmt(t_in_body / 1000.0)}" quat="{fmt(q_in_body)}"/>'
        )

    children_xml = ""
    for leg_chain in unit["legs"]:
        children_xml += build_chain_xml(leg_chain, 0, anchor_R, anchor_t)

    # this unit's OWN pos/quat, relative to whatever body it's nested inside
    unit_pos = parent_R.T @ (anchor_t - parent_t)
    unit_quat = quat_xyzw_to_wxyz(Rotation.from_matrix(parent_R.T @ anchor_R).as_quat())

    return (
        f'<body name="{unit["name"]}" pos="{fmt(unit_pos / 1000.0)}" quat="{fmt(unit_quat)}">\n'
        + "\n".join(geom_lines) + "\n"
        + children_xml
        + "</body>\n"
    )


def try_build_unit(unit, parent_R, parent_t):
    """Skip a whole unit gracefully if any of its STLs aren't on disk yet."""
    needed = list(unit["base_geoms"])
    for leg in unit["legs"]:
        for entry in leg:
            needed += entry["geoms"]
    absent = sorted({stl for stl, _, _ in needed if not mesh_path_ok(stl)})
    if absent:
        missing_files.update(absent)
        print(f"SKIPPING unit '{unit['name']}' -- missing STL(s): {', '.join(absent)}")
        return ""
    return build_unit_xml(unit, parent_R, parent_t)


# =====================================================================
# UNIT 1: MIDDLE LEGS  (both sides share one Thorax Attachment)
# =====================================================================
MID_PREFIX = "Middle Legs (Assembly):1+Full Leg (Assembly):{side}+"


def mid_leg_chain(side):
    prefix = MID_PREFIX.format(side=side)
    return [
        {
            "name": f"mid{side}_trochanter_link",
            "joint": {"name": f"CTr_mid{side}",
                      "servo_stl": "XM-540.N101.I101.stl",
                      "servo_path": prefix + "XM-540.N101.I101:1"},
            "geoms": [
                ("Trochanter_XSeries.stl", prefix + "Trochanter_XSeries:1", f"mid{side}_trochanter"),
                ("HN07-N101.stl", prefix + "HN07-N101:1", f"mid{side}_hn07_1"),
            ],
        },
        {
            "name": f"mid{side}_femur_link",
            "joint": {"name": f"TrF_mid{side}",
                      "servo_stl": "MX-28T_R.stl",
                      "servo_path": prefix + "MX-28T_R:1"},
            "geoms": [
                ("MX-28T_R.stl", prefix + "MX-28T_R:1", f"mid{side}_mx28_trf"),
                ("Femur.stl", prefix + "Femur:1", f"mid{side}_femur"),
                ("MX-28T_R.stl", prefix + "MX-28T_R:2", f"mid{side}_mx28_fti"),
            ],
        },
        {
            "name": f"mid{side}_tibia_link",
            "joint": {"name": f"FTi_mid{side}",
                      "servo_stl": "MX-28T_R.stl",
                      "servo_path": prefix + "MX-28T_R:2"},
            "geoms": [
                ("HN07-N101.stl", prefix + "HN07-N101:2", f"mid{side}_hn07_2"),
                ("HN07-i101.stl", prefix + "HN07-i101:1", f"mid{side}_hn07i_1"),
                ("Tibia_Roomier.stl", prefix + "Tibia Roomier:1", f"mid{side}_tibia"),
                ("Tarsus_Roomier.stl", prefix + "Tarsus Roomier:1", f"mid{side}_tarsus"),
                ("Plastic_Tarsus_Tip.stl",
                 prefix + "Plastic Tarsus Tip (Assembly):1+Plastic Tarsus Tip:1", f"mid{side}_tarsus_tip"),
            ],
        },
    ]


MID_UNIT = {
    "name": "mid_thorax_mount",
    "anchor_path": "Middle Legs (Assembly):1+Middle Legs Thorax Attachment_XSeries:1",
    "base_geoms": [
        ("Middle_Legs_Thorax_Attachment_XSeries.stl",
         "Middle Legs (Assembly):1+Middle Legs Thorax Attachment_XSeries:1", "mid_thorax"),
        ("XM-540.N101.I101.stl", MID_PREFIX.format(side=1) + "XM-540.N101.I101:1", "mid1_xm540"),
        ("XM-540.N101.I101.stl", MID_PREFIX.format(side=2) + "XM-540.N101.I101:1", "mid2_xm540"),
    ],
    "legs": [mid_leg_chain(1), mid_leg_chain(2)],
}


# =====================================================================
# UNIT 2: HIND LEGS  (same shape as mid, one part renamed: tarsus)
# =====================================================================
HIND_PREFIX = "Hind Legs (Assembly):1+Full Leg Hind (Assembly):{side}+"


def hind_leg_chain(side):
    prefix = HIND_PREFIX.format(side=side)
    return [
        {
            "name": f"hind{side}_trochanter_link",
            "joint": {"name": f"CTr_hind{side}",
                      "servo_stl": "XM-540.N101.I101.stl",
                      "servo_path": prefix + "XM-540.N101.I101:1"},
            "geoms": [
                ("Trochanter_XSeries.stl", prefix + "Trochanter_XSeries:1", f"hind{side}_trochanter"),
                ("HN07-N101.stl", prefix + "HN07-N101:1", f"hind{side}_hn07_1"),
            ],
        },
        {
            "name": f"hind{side}_femur_link",
            "joint": {"name": f"TrF_hind{side}",
                      "servo_stl": "MX-28T_R.stl",
                      "servo_path": prefix + "MX-28T_R:1"},
            "geoms": [
                ("MX-28T_R.stl", prefix + "MX-28T_R:1", f"hind{side}_mx28_trf"),
                ("Femur.stl", prefix + "Femur:1", f"hind{side}_femur"),
                ("MX-28T_R.stl", prefix + "MX-28T_R:2", f"hind{side}_mx28_fti"),
            ],
        },
        {
            "name": f"hind{side}_tibia_link",
            "joint": {"name": f"FTi_hind{side}",
                      "servo_stl": "MX-28T_R.stl",
                      "servo_path": prefix + "MX-28T_R:2"},
            "geoms": [
                ("HN07-N101.stl", prefix + "HN07-N101:2", f"hind{side}_hn07_2"),
                ("HN07-i101.stl", prefix + "HN07-i101:1", f"hind{side}_hn07i_1"),
                ("Tibia_Roomier.stl", prefix + "Tibia Roomier:1", f"hind{side}_tibia"),
                # hind uses its OWN tarsus part -- everything else matches mid
                ("Tarsus_Hind_Roomier.stl", prefix + "Tarsus Hind Roomier:1", f"hind{side}_tarsus"),
                ("Plastic_Tarsus_Tip.stl",
                 prefix + "Plastic Tarsus Tip (Assembly):1+Plastic Tarsus Tip:1", f"hind{side}_tarsus_tip"),
            ],
        },
    ]


HIND_UNIT = {
    "name": "hind_thorax_mount",
    "anchor_path": "Hind Legs (Assembly):1+Hind Legs Thorax Attachment Alt_XSeries:1",
    "base_geoms": [
        ("Hind_Legs_Thorax_Attachment_Alt_XSeries.stl",
         "Hind Legs (Assembly):1+Hind Legs Thorax Attachment Alt_XSeries:1", "hind_thorax"),
        ("XM-540.N101.I101.stl", HIND_PREFIX.format(side=1) + "XM-540.N101.I101:1", "hind1_xm540"),
        ("XM-540.N101.I101.stl", HIND_PREFIX.format(side=2) + "XM-540.N101.I101:1", "hind2_xm540"),
    ],
    "legs": [hind_leg_chain(1), hind_leg_chain(2)],
}


# =====================================================================
# UNIT 3: FRONT LEGS  (extra 2-body ThC gimbal stage before the familiar
# trochanter/femur/tibia pattern; L/R are separate top-level assemblies,
# but both share the one "Thorax Front" mount + get an FR07-S101 bracket
# each, bolted to opposite faces of it)
# =====================================================================
FRONT_SIDES = {"L": "Front Leg L (Assembly):1+", "R": "Front Leg R (Assembly):1+"}
FRONT_FR07 = {"L": "FR07-S101:1", "R": "FR07-S101:2"}


def front_leg_chain(side):
    prefix = FRONT_SIDES[side]
    return [
        {
            # stage 1 of the 2-hinge ThC gimbal
            "name": f"front{side}_thc_bridge_link",
            "joint": {"name": f"ThC1_front{side}",
                      "servo_stl": "MX-28T_R.stl",
                      "servo_path": prefix + "MX-28T_R:1"},
            "geoms": [
                ("HN07-N101.stl", prefix + "HN07-N101:1", f"front{side}_hn07_1"),
                ("ThC_Bridge.stl", prefix + "ThC Bridge:1", f"front{side}_thc_bridge"),
                # 2nd ThC servo's case rides along on the bridge
                ("MX-28T_R.stl", prefix + "MX-28T_R:2", f"front{side}_mx28_thc2"),
            ],
        },
        {
            # stage 2 of the ThC gimbal (numbered ThC3 to match your convention
            # -- ThC2 isn't used)
            "name": f"front{side}_coxa_link",
            "joint": {"name": f"ThC3_front{side}",
                      "servo_stl": "MX-28T_R.stl",
                      "servo_path": prefix + "MX-28T_R:2"},
            "geoms": [
                ("HN07-N101.stl", prefix + "HN07-N101:2", f"front{side}_hn07_2"),
                ("Front_Coxa_XSeries.stl", prefix + "Front Coxa_XSeries:1", f"front{side}_coxa"),
                ("XM-540.N101.I101.stl", prefix + "XM-540.N101.I101:1", f"front{side}_xm540"),
            ],
        },
        {
            "name": f"front{side}_trochanter_link",
            "joint": {"name": f"CTr_front{side}",
                      "servo_stl": "XM-540.N101.I101.stl",
                      "servo_path": prefix + "XM-540.N101.I101:1"},
            "geoms": [
                ("Trochanter_Front_XSeries.stl", prefix + "Trochanter Front_XSeries:1", f"front{side}_trochanter"),
                ("HN07-N101.stl", prefix + "HN07-N101:3", f"front{side}_hn07_3"),
            ],
        },
        {
            "name": f"front{side}_femur_link",
            "joint": {"name": f"TrF_front{side}",
                      "servo_stl": "MX-28T_R.stl",
                      "servo_path": prefix + "MX-28T_R:3"},
            "geoms": [
                ("MX-28T_R.stl", prefix + "MX-28T_R:3", f"front{side}_mx28_trf"),
                ("Front_Femur.stl", prefix + "Front Femur:1", f"front{side}_femur"),
                ("MX-28T_R.stl", prefix + "MX-28T_R:4", f"front{side}_mx28_fti"),
            ],
        },
        {
            "name": f"front{side}_tibia_link",
            "joint": {"name": f"FTi_front{side}",
                      "servo_stl": "MX-28T_R.stl",
                      "servo_path": prefix + "MX-28T_R:4"},
            "geoms": [
                ("HN07-i101.stl", prefix + "HN07-i101:1", f"front{side}_hn07i_1"),
                ("HN07-N101.stl", prefix + "HN07-N101:4", f"front{side}_hn07_4"),
                ("Tibia_Front_Roomier.stl", prefix + "Tibia Front Roomier:1", f"front{side}_tibia"),
                ("Tarsus_Front_Roomier.stl", prefix + "Tarsus Front Roomier:1", f"front{side}_tarsus"),
                ("Plastic_Tarsus_Tip.stl",
                 prefix + "Plastic Tarsus Tip (Assembly):1+Plastic Tarsus Tip:1", f"front{side}_tarsus_tip"),
            ],
        },
    ]


FRONT_UNIT = {
    "name": "front_thorax_mount",
    "anchor_path": "Thorax Front:1",
    "base_geoms": [
        ("Thorax_Front.stl", "Thorax Front:1", "front_thorax"),
        ("FR07-S101.stl", FRONT_FR07["L"], "frontL_fr07"),
        ("FR07-S101.stl", FRONT_FR07["R"], "frontR_fr07"),
        ("MX-28T_R.stl", FRONT_SIDES["L"] + "MX-28T_R:1", "frontL_mx28_thc1"),
        ("MX-28T_R.stl", FRONT_SIDES["R"] + "MX-28T_R:1", "frontR_mx28_thc1"),
    ],
    "legs": [front_leg_chain("L"), front_leg_chain("R")],
}


# =====================================================================
# TORSO: the central chassis -- everything that isn't a leg. This is the
# robot's actual root: the one part whose own CAD frame we anchor to
# (the one-time zero-offset root convention), with the three leg units
# nested INSIDE it as children instead of each sitting independently in
# worldbody. Without this, the three thorax mounts have no rigid
# connection to each other at all.
# =====================================================================
TORSO_ANCHOR = "Thorax Hind Mid Combo_XSeries:1"   # the main structural spine
TORSO_BASE_GEOMS = [
    ("Thorax_Hind_Mid_Combo_XSeries.stl", TORSO_ANCHOR, "torso_spine"),
    ("Thorax_Brace_Bar.stl", "Thorax Brace Bar:1", "torso_brace_bar"),
    ("Abdomen_v3.stl", "Abdomen v3:1", "torso_abdomen"),
    ("Intel_NUC_Standin.stl", "Intel NUC Standin:1", "torso_nuc"),
    ("Winch_Robot_Interface_v2.stl", "Winch Robot Interface v2:1", "torso_winch"),
]


# =====================================================================
# BUILD EVERYTHING
# =====================================================================
def build_xml():
    """The whole robot as an MJCF string, joints set from JOINT_CONVENTION."""
    asset_lines.clear()
    seen_meshes.clear()
    missing_files.clear()
    torso_R, torso_t = get_transform(TORSO_ANCHOR)

    torso_geom_lines = []
    torso_absent = [stl for stl, _, _ in TORSO_BASE_GEOMS if not mesh_path_ok(stl)]
    if torso_absent:
        missing_files.update(torso_absent)
        print(f"WARNING: torso missing STL(s), skipping those geoms: {', '.join(torso_absent)}")
    for stl, path, meshname in TORSO_BASE_GEOMS:
        if not mesh_path_ok(stl):
            continue
        register_mesh(stl, meshname)
        R_part, t_part = get_transform(path)
        R_in_body = torso_R.T @ R_part
        t_in_body = torso_R.T @ (t_part - torso_t)
        q_in_body = quat_xyzw_to_wxyz(Rotation.from_matrix(R_in_body).as_quat())
        torso_geom_lines.append(
            f'<geom type="mesh" mesh="{meshname}" '
            f'pos="{fmt(t_in_body / 1000.0)}" quat="{fmt(q_in_body)}"/>'
        )

    units_xml = ""
    for unit in [MID_UNIT, HIND_UNIT, FRONT_UNIT]:
        units_xml += try_build_unit(unit, torso_R, torso_t)

    torso_xml = (
        f'<body name="torso" pos="{fmt(torso_t / 1000.0)}" '
        f'quat="{fmt(quat_xyzw_to_wxyz(Rotation.from_matrix(torso_R).as_quat()))}">\n'
        + "\n".join(torso_geom_lines) + "\n"
        + units_xml
        + "</body>\n"
    )

    xml = f"""<mujoco model="full_fly">
  <compiler angle="radian" meshdir="{STL_MESHDIR}"/>
  <option gravity="0 0 0"/>
  <!-- No collisions at all: legs overlap each other (and their mounts, as
       MuJoCo uses each mesh's convex hull), and we don't model that. To add
       a floor later, give it and the tarsus tips contype/conaffinity="1". -->
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <asset>
    {chr(10).join(asset_lines)}
  </asset>
  <worldbody>
    <light pos="0 0 0.3" dir="0 0 -1"/>
    {torso_xml}
  </worldbody>
</mujoco>
"""
    return xml


def main():
    import mujoco
    from solver_convention import fit_solver_convention

    # pass 1: every hinge on +z with ref 0, i.e. qpos 0 = the CAD pose
    JOINT_CONVENTION.clear()
    xml = build_xml()
    abs_meshdir = os.path.join(PATHS.PART_A, STL_MESHDIR)
    model = mujoco.MjModel.from_xml_string(
        xml.replace(f'meshdir="{STL_MESHDIR}"', f'meshdir="{abs_meshdir}"'))

    # fit qpos = s * solver_angle + c per joint, against the solver's poses
    print("Fitting each joint's direction and zero to the BRDF-Solver (about 30 s)...")
    fit, report = fit_solver_convention(model)
    print("\n".join(report))

    # pass 2: axis = s * z and ref = -s * c  ->  qpos = solver_angle
    for name, (s, c) in fit.items():
        JOINT_CONVENTION[name] = (s, -s * c)
    xml = build_xml()
    with open(OUTPUT_XML, "w") as f:
        f.write(xml)

    print("\nJoint convention (axis sign, ref deg):")
    for name, (s, ref) in JOINT_CONVENTION.items():
        print(f"  {name:14s} {s:+d}  {np.degrees(ref):8.2f}")
    print(f"\nWrote {os.path.basename(OUTPUT_XML)}")
    if missing_files:
        print(f"\n{len(missing_files)} STL(s) not found in {STL_MESHDIR}/ -- "
              f"those units were skipped:")
        for m in sorted(missing_files):
            print(f"  - {m}")
        print("Add them and rerun -- no code changes needed.")


if __name__ == "__main__":
    main()
