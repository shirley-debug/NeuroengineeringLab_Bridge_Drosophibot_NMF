"""
add_physical_props.py

Stage 1 Step 3: adds physical properties to full_fly_with_limits_and_keyframes.xml
and writes full_fly_physics.xml. Run AFTER add_viewer_keyframes.py.

What it adds
  1. Per-body mass, centre of mass and inertia  -> <inertial> on every body
  2. Actuator inertia and damping              -> armature= / damping= on every joint
  3. Actuator stiffness                         -> one <position> actuator per joint (kp=)

SOURCES
  - drosophibot_plastic_props.csv: plastic_mass of each leg segment, exported
    from the BRDF-Solver robot object (robot.legObj{i}.plasticMass; the
    immobile mid/hind coxa column already dropped).
  - MX-28 (ThC1, ThC3, TrF, FTi):
      armature  9.54e-3 kg m^2    dissertation Sec. 3.3.2 (p. 63)
      damping   0.41 N m s/rad    dissertation Sec. 3.3.2 pendulum test, recomputed:
                                  Eq. 3.12/3.20 divide by the pendulum mass
                                  m_pend instead of its inertia J = J_act +
                                  J_pend, giving 4.50 "Ns/m" (kg/s). With J
                                  (Table 3.3): 4.50 * 0.1892 / 2.065 = 0.41.
                                  Cross-check: e-Manual 2.5 N m stall / 5.76
                                  rad/s no-load = 0.43 N m s/rad. Confirmed
                                  by C. Goldsmith (2026-10-31).
      stiffness 8.4 N m/rad       BRDF-Solver robot.actuator.k = Table 3.4 at
                                  Kp = 32, the MX-28 default P gain (e-Manual)
      mass      0.0827 kg         BRDF-Solver robot.actuator.mass (e-Manual
                                  lists 72 g bare, so this includes the horn)
      torque    2.5 N m           e-Manual stall torque at 12 V (robot runs on
                                  an external 12 V supply, dissertation Sec. 4.2)
  - XM-540 (CTr; the CAD uses an XM-540, where the dissertation's robot
    had an MX-64 -- we follow the CAD):
      armature  0.039831 kg m^2   measured at WVU
      mass      0.165 kg          e-Manual (XM540-W270)
      torque    10.6 N m          e-Manual stall torque at 12 V (XM540-W270;
                                  the CAD part name doesn't say W270 vs W150)
  - Abdomen ballast: the dissertation's lab weight (Sec. 4.1: 1 kg, ~125 mm
    behind the thorax) is now the Intel NUC stand-in in the CAD, 600 g
    (C. Goldsmith, 2026-11-02). One mass only, at the NUC stand-in's CAD
    position (A10); there is no separate lab weight.

ASSUMPTIONS (change the constants below if any of these turn out wrong)
  A1. Uniform density within each part. Each leg plastic part gets the CSV
      plastic_mass and its COM + inertia are computed from its STL shape. The
      CSV COM values are NOT used as input: they are in AnimatLab part frames
      ("X along the part's major axis, Y vertical") whose origin on the CAD
      part is unknown. They are only printed next to the mesh COM as a check.
  A2. Tibia and tarsus are one body (no TiTar joint): the tibia part gets the
      tibia row's mass, tarsus + plastic tarsus tip share the tarsus row's mass
      (split by volume).
  A3. Servo masses are spread uniformly over each servo's mesh.
  A4. Servo horns (HN07-*) are inside the servo mass, so their meshes are
      visual only (no mass). For the XM-540 this leaves its horns out.
  A5. XM-540 damping 3.37 and A6. stiffness 49 are datasheet estimates, not
      measurements (see the TEMPORARY note at SERVOS).
  A7. No joint friction (frictionloss = 0).
  A8. Stiffness goes on a <position> actuator, not joint stiffness=: a servo
      pulls toward its COMMANDED angle, while joint stiffness always pulls
      toward qpos = 0. The model can then be driven by commanding joint angles.
  A9. Torso parts that were weighed (abdomen, thorax hind/mid combo, thorax
      front, brace bar) use the measured mass in MEASURED_MASS_KG, spread
      uniformly over the mesh. Non-leg plastic parts that were NOT weighed
      (mid/hind leg mounts, FR07 brackets, winch interface) still get the
      AVERAGE density of the leg plastic parts (CSV mass / STL volume). This
      likely overestimates them: the weighed parts came out ~0.5-0.7x of
      that density estimate.
  A10. The Intel NUC stand-in (the abdomen ballast, i.e. the dissertation's
      lab weight) uses its measured mass (600 g, MEASURED_MASS_KG), spread
      uniformly over its CAD mesh.
  A11. CSV units are kg and m.

USAGE:
    python add_physical_props.py
    python -m mujoco.viewer --mjcf=full_fly_physics.xml
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import csv
import numpy as np
import trimesh
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_XML = os.path.join(PATHS.PART_A, "full_fly_with_limits_and_keyframes.xml")
OUTPUT_XML = os.path.join(PATHS.PART_A, "full_fly_physics.xml")
PLASTIC_CSV = os.path.join(PATHS.PART_A, "drosophibot_plastic_props.csv")
MESH_SCALE = 0.001                           # STLs are in mm

SERVOS = {
    "MX-28T_R.stl":         dict(mass=0.0827, armature=9.54e-3,  damping=0.41, kp=8.4, torque=2.5),
    "XM-540.N101.I101.stl": dict(mass=0.165,  armature=0.039831, damping=3.37, kp=49.0, torque=10.6),
}
# TEMPORARY (pending supervisor confirmation): XM-540 damping and kp are
# estimates, not measurements. damping = stall torque / no-load speed =
# 10.6 N m / 3.14 rad/s (e-Manual, 12 V). kp from the e-Manual position
# controller at the default Position P Gain 800: (800/128) * (4096/2pi)
# pulses/rad / 885 PWM * 10.6 N m = 49 N m/rad. Previous values: 0.41, 8.4.
JOINT_SERVO = {"CTr": "XM-540.N101.I101.stl"}   # every other joint type is an MX-28
DEFAULT_JOINT_SERVO = "MX-28T_R.stl"
HORN_PREFIX = "HN07"                         # A4: visual only
FRICTIONLOSS = 0.0                           # A7

# A9/A10: weighed torso parts (kg). These override the density estimate.
MEASURED_MASS_KG = {
    "Intel_NUC_Standin.stl":             0.600,
    "Abdomen_v3.stl":                    0.0887,
    "Thorax_Hind_Mid_Combo_XSeries.stl": 0.0505,
    "Thorax_Front.stl":                  0.0133,
    "Thorax_Brace_Bar.stl":              0.0113,
}

# Leg plastic parts -> CSV segment_idx. Body prefix -> CSV leg name.
# x < 0 is the robot's left (+y forward, +z up, right-handed).
LEG_CSV_NAME = {"hind1": "LH", "hind2": "RH", "mid1": "LM", "mid2": "RM",
                "frontL": "LF", "frontR": "RF"}
MID_HIND_SEGMENTS = {"Trochanter_XSeries.stl": 1, "Femur.stl": 2,
                     "Tibia_Roomier.stl": 3,
                     "Tarsus_Roomier.stl": 4, "Tarsus_Hind_Roomier.stl": 4,
                     "Plastic_Tarsus_Tip.stl": 4}
FRONT_SEGMENTS = {"ThC_Bridge.stl": 1, "Front_Coxa_XSeries.stl": 2,
                  "Trochanter_Front_XSeries.stl": 3, "Front_Femur.stl": 4,
                  "Tibia_Front_Roomier.stl": 5, "Tarsus_Front_Roomier.stl": 6,
                  "Plastic_Tarsus_Tip.stl": 6}
SEGMENT_NAMES = {"mid": {1: "trochanter", 2: "femur", 3: "tibia", 4: "tarsus"},
                 "front": {1: "ThC bridge", 2: "coxa", 3: "trochanter",
                           4: "femur", 5: "tibia", 6: "tarsus"}}


# ------------------------------------------------------------------ helpers
_mesh_cache = {}


def load_mesh(stl):
    if stl not in _mesh_cache:
        m = trimesh.load(os.path.join(PATHS.PART_A, "stls", stl))
        if hasattr(m, "dump"):
            m = trimesh.util.concatenate(m.dump())
        m.apply_scale(MESH_SCALE)
        _mesh_cache[stl] = m
    return _mesh_cache[stl]


def vec(s):
    return np.array([float(x) for x in s.split()])


def geom_transform(geom):
    pos = vec(geom.get("pos", "0 0 0"))
    w, x, y, z = vec(geom.get("quat", "1 0 0 0"))
    return Rotation.from_quat([x, y, z, w]).as_matrix(), pos


def part_inertia(stl, R, pos, mass):
    """(mass, com, inertia about com) of one mesh part, in its body's frame,
    assuming uniform density (A1/A3)."""
    m = load_mesh(stl)
    com_local = np.array(m.center_mass)
    I_local = np.array(m.moment_inertia) * (mass / m.mass)   # trimesh: density 1
    return mass, R @ com_local + pos, R @ I_local @ R.T


def combine(parts):
    """Combine (mass, com, I_com) parts -> (mass, com, I_com), parallel axis."""
    M = sum(p[0] for p in parts)
    com = sum(p[0] * p[1] for p in parts) / M
    I = np.zeros((3, 3))
    for m, c, Ic in parts:
        d = c - com
        I += Ic + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return M, com, I


def fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


# ------------------------------------------------------------------ main
def main():
    tree = ET.parse(INPUT_XML)
    root = tree.getroot()
    mesh_file = {m.get("name"): m.get("file") for m in root.iter("mesh")}

    plastic = {}
    with open(PLASTIC_CSV, newline="") as f:
        for row in csv.DictReader(f):
            plastic[(row["leg"], int(row["segment_idx"]))] = row

    # ---- pass 1: collect each body's parts and classify them
    bodies = []   # (body_element, [(stl, R, pos, kind, key)])
    for body in root.iter("body"):
        parts = []
        for g in body.findall("geom"):
            if g.get("type") != "mesh":
                continue
            stl = mesh_file[g.get("mesh")]
            R, pos = geom_transform(g)
            name = body.get("name")
            leg = next((p for p in LEG_CSV_NAME if name.startswith(p + "_")), None)
            seg_map = FRONT_SEGMENTS if leg and leg.startswith("front") else MID_HIND_SEGMENTS
            if stl.startswith(HORN_PREFIX):
                kind, key = "horn", None
            elif stl in SERVOS:
                kind, key = "servo", stl
            elif leg and stl in seg_map:
                kind, key = "leg_plastic", (LEG_CSV_NAME[leg], seg_map[stl])
            elif stl == "Intel_NUC_Standin.stl":
                kind, key = "nuc", None
            else:
                kind, key = "other_plastic", None
            parts.append((stl, R, pos, kind, key))
        bodies.append((body, parts))

    # ---- A2: split each CSV segment's mass across its parts by volume
    seg_volume = {}
    for _, parts in bodies:
        for stl, _, _, kind, key in parts:
            if kind == "leg_plastic":
                seg_volume[key] = seg_volume.get(key, 0.0) + load_mesh(stl).volume
    missing = [k for k in seg_volume if k not in plastic]
    if missing:
        raise KeyError(f"No CSV row for {missing}")

    # ---- A9: average leg plastic density, used for every non-leg plastic part
    density = (sum(float(plastic[k]["plastic_mass"]) for k in seg_volume)
               / sum(seg_volume.values()))

    def part_mass(stl, kind, key):
        if kind == "horn":
            return 0.0
        if kind == "servo":
            return SERVOS[stl]["mass"]
        if kind == "leg_plastic":
            return float(plastic[key]["plastic_mass"]) * load_mesh(stl).volume / seg_volume[key]
        if stl in MEASURED_MASS_KG:
            return MEASURED_MASS_KG[stl]
        return density * load_mesh(stl).volume

    # ---- pass 2: write <inertial> per body
    report, com_check, total = [], {}, 0.0
    for body, parts in bodies:
        items = []
        for stl, R, pos, kind, key in parts:
            m = part_mass(stl, kind, key)
            if m > 0:
                items.append(part_inertia(stl, R, pos, m))
            if kind == "leg_plastic":
                com_check.setdefault((body.get("name"), key), []).append(
                    part_inertia(stl, R, pos, m))

        if not items:
            continue
        M, com, I = combine(items)
        I = 0.5 * (I + I.T)
        el = ET.Element("inertial", {
            "pos": fmt(com), "mass": f"{M:.6g}",
            "fullinertia": fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]),
        })
        el.tail = "\n"
        body.insert(0, el)
        report.append((body.get("name"), M))
        total += M

    # ---- joints: armature, damping, friction
    joints = []
    for j in root.iter("joint"):
        servo = SERVOS[JOINT_SERVO.get(j.get("name").split("_")[0], DEFAULT_JOINT_SERVO)]
        j.set("armature", f"{servo['armature']:.6g}")
        j.set("damping", f"{servo['damping']:.6g}")
        j.set("frictionloss", f"{FRICTIONLOSS:.6g}")
        joints.append((j, servo))

    # ---- actuators: one position servo per joint (A8)
    for old in root.findall("actuator"):
        root.remove(old)
    act = ET.SubElement(root, "actuator")
    act.text, act.tail = "\n", "\n"
    for j, servo in joints:
        lo, hi = vec(j.get("range"))
        a = ET.SubElement(act, "position", {
            "name": j.get("name"), "joint": j.get("name"),
            "kp": f"{servo['kp']:.6g}",
            "ctrlrange": f"{lo:.5f} {hi:.5f}", "ctrllimited": "true",
            "forcerange": f"{-servo['torque']:.6g} {servo['torque']:.6g}",
            "forcelimited": "true",
        })
        a.tail = "\n"

    # keyframes: hold each key's pose instead of snapping back to ctrl = 0
    keyframe = root.find("keyframe")
    if keyframe is not None:
        root.remove(keyframe)                # keep keyframe after actuator
        root.append(keyframe)
        for key in keyframe.findall("key"):
            key.set("ctrl", key.get("qpos"))

    tree.write(OUTPUT_XML)

    # ---- report
    print(f"Wrote {os.path.basename(OUTPUT_XML)}\n")
    print(f"Estimated plastic density (A9): {density * 1e-3:.3f} g/cm^3")
    print(f"Total robot mass: {total:.3f} kg\n")
    print("Body masses:")
    for name, M in report:
        print(f"  {name:28s} {M * 1000:8.1f} g")
    print("\nCOM check (A1): leg plastic COM distance from the body's joint, "
          "mesh vs CSV (CSV frame origin unknown, so only a rough check):")
    for (bname, key), items in sorted(com_check.items(), key=lambda kv: kv[0]):
        if not bname.startswith(("mid1", "hind1", "frontL")):
            continue
        _, com, _ = combine(items)
        row = plastic[key]
        csv_d = np.linalg.norm([float(row["com_x"]), float(row["com_y"]), float(row["com_z"])])
        group = "front" if key[0].endswith("F") else "mid"
        print(f"  {bname:26s} {SEGMENT_NAMES[group][key[1]]:10s} "
              f"mesh {np.linalg.norm(com) * 1000:6.1f} mm   CSV {csv_d * 1000:6.1f} mm")



if __name__ == "__main__":
    main()
