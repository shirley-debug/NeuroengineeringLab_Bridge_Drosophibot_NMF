"""
build_viewer_assets.py

Writes everything the browser viewer (viewer.html) loads, from the current
robot model:

  assets/model/robot.xml + *.stl   full_fly_physics_gravity.xml with mesh paths
                                   made local, plus the meshes it uses
  assets/model_meta.json           timestep, keyframes, one entry per actuator
                                   (joint, servo type, slider range, standing
                                   target), default servo parameters, a color per
                                   geom, and the three gaits baked in actuator
                                   order (uniform, per_leg, fly_spotlight)

Re-run whenever the model (add_physical_props.py / add_floor_and_gravity.py) or
a gait (solver_runs/) changes. The viewer itself is modelled on flygym's
wasm/viewer (NeuroMechFly's browser viewer) and reuses its MuJoCo-WASM +
Three.js files under flygym/wasm/shared/ (download them once with
`.venv/bin/python scripts/dev/properdocs_hooks.py --vendor-only`).

USAGE (from flygym/):
    cd /Users/shirleylin/FlyRobotics/flygym && .venv/bin/python shirley-testing/tools/wasm_viewer/build_viewer_assets.py
    cd /Users/shirleylin/FlyRobotics && python3 -m http.server 8765        # then open
    # http://localhost:8765/flygym/shirley-testing/tools/wasm_viewer/viewer.html
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import json
import os
import re
import shutil
import sys

import mujoco as mj
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTING = PATHS.PART_A
sys.path.insert(0, TESTING)
from gait_playback import load_gait                      # noqa: E402
from gait_versions import GAITS, SOLVER_GAITS, STANDING_KEYFRAME, gait_angles_dir  # noqa: E402

SRC_XML = os.path.join(TESTING, "full_fly_physics_gravity.xml")
OUT_DIR = os.path.join(HERE, "assets")
MODEL_DIR = os.path.join(OUT_DIR, "model")

# model leg suffix -> (UI group key, label)
LEGS = {"frontL": ("lf", "Left front leg"), "mid1": ("lm", "Left mid leg"),
        "hind1": ("lh", "Left hind leg"), "frontR": ("rf", "Right front leg"),
        "mid2": ("rm", "Right mid leg"), "hind2": ("rh", "Right hind leg")}
LEG_RGB = {"lf": [0.49, 0.34, 0.76], "lm": [0.36, 0.42, 0.75], "lh": [0.26, 0.65, 0.96],
           "rf": [0.94, 0.33, 0.31], "rm": [1.00, 0.44, 0.26], "rh": [1.00, 0.65, 0.15]}
GAIT_LABELS = {"uniform": "Solver gait, uniform floor (simulation)",
               "per_leg": "Solver gait, per-leg floor (real robot)",
               "fly_spotlight": "Fly recording, retargeted (44 s)",
               "fly_quickik": "Fly recording, retargeted with QuickIK (44 s)",
               "fly_quickik_animatlab": "Fly recording, QuickIK, AnimatLab points, legs from own base (44 s)",
               "fly_quickik_cad": "Fly recording, QuickIK, CAD points, legs from own base (44 s)"}


def geom_color(mesh_name):
    """Representative RGBA per geom, from its mesh instance name."""
    leg = next((LEGS[s][0] for s in LEGS if mesh_name.startswith(s + "_")), None)
    if "tarsus_tip" in mesh_name:
        return [0.95, 0.55, 0.15, 1.0]
    if "xm540" in mesh_name or "mx28" in mesh_name:
        return [0.16, 0.17, 0.19, 1.0]                       # servos
    if re.search(r"hn07|fr07", mesh_name):
        return [0.55, 0.57, 0.60, 1.0]                       # metal brackets
    if leg:
        return LEG_RGB[leg] + [1.0]                          # leg plastic
    return [0.82, 0.83, 0.86, 1.0]                           # thorax, abdomen, NUC


def build_model():
    """Copy the MJCF with the meshdir removed (the browser writes the meshes next
    to the XML in MuJoCo's virtual filesystem) and copy the meshes it uses."""
    xml = open(SRC_XML).read()
    meshdir = re.search(r'meshdir="([^"]*)"', xml).group(1)
    xml = re.sub(r'\s*meshdir="[^"]*"', "", xml)
    if os.path.exists(MODEL_DIR):
        shutil.rmtree(MODEL_DIR)
    os.makedirs(MODEL_DIR)
    for f in sorted(set(re.findall(r'<mesh[^>]*\bfile="([^"]+)"', xml))):
        shutil.copy(os.path.join(TESTING, meshdir, f), os.path.join(MODEL_DIR, f))
    with open(os.path.join(MODEL_DIR, "robot.xml"), "w") as f:
        f.write(xml)
    return mj.MjModel.from_xml_path(os.path.join(MODEL_DIR, "robot.xml"))


def build_meta(model):
    data = mj.MjData(model)
    keys = [model.key(i).name for i in range(model.nkey)]
    mj.mj_resetDataKeyframe(model, data, 0)

    actuators, servo_defaults = [], {}
    for a in range(model.nu):
        act = model.actuator(a)
        j = int(act.trnid[0])
        jtype, suffix = act.name.split("_", 1)
        kp = float(model.actuator_gainprm[a, 0])
        servo = "XM540" if kp > 20 else "MX-28"
        dof = int(model.jnt_dofadr[j])
        servo_defaults.setdefault(servo, {
            "kp": kp, "damping": float(model.dof_damping[dof]),
            "armature": float(model.dof_armature[dof]),
            "torque": float(model.actuator_forcerange[a, 1])})
        lo, hi = (float(x) for x in model.jnt_range[j])
        actuators.append({
            "id": a, "name": act.name, "joint": model.joint(j).name, "jointId": j,
            "qposadr": int(model.jnt_qposadr[j]), "dofadr": dof,
            "ctrlrange": [lo, hi], "neutral": float(data.ctrl[a]),
            "group": LEGS[suffix][0], "dofLabel": jtype, "servo": servo})

    gaits = {}
    for g in GAITS:
        dt, period, targets, _, names = load_gait(model, gait_angles_dir(g))
        col = {n: i for i, n in enumerate(names)}
        ordered = targets[:, [col[model.actuator(a).name] for a in range(model.nu)]]
        gaits[g] = {"label": GAIT_LABELS.get(g, g), "dt": dt, "period": period,
                    "keyframe": keys.index(STANDING_KEYFRAME[g]),
                    "loop": g in SOLVER_GAITS,   # the fly clip is not a repeating cycle
                    "targets": np.round(ordered, 5).tolist()}

    feet = {}
    for suffix, (leg, _) in LEGS.items():
        mesh = mj.mj_name2id(model, mj.mjtObj.mjOBJ_MESH, f"{suffix}_tarsus_tip")
        feet[leg] = int(np.where((model.geom_type == mj.mjtGeom.mjGEOM_MESH)
                                 & (model.geom_dataid == mesh))[0][0])

    return {
        "timestep": float(model.opt.timestep),
        "gravity": [float(x) for x in model.opt.gravity],
        "cone": int(model.opt.cone),
        "map": {"stiffness": float(model.vis.map.stiffness), "force": float(model.vis.map.force)},
        "stat": {"extent": float(model.stat.extent), "meanmass": float(model.stat.meanmass)},
        "mass": float(model.body_subtreemass[model.body("torso").id]),
        "torso": int(model.body("torso").id),
        "floor": int(model.geom("floor").id),
        "feet": feet,
        "keyframes": keys,
        "actuators": actuators,
        "groups": [{"key": k, "label": lbl} for k, lbl in LEGS.values()],
        "servoDefaults": servo_defaults,
        # stiffness kp (N m/rad) <-> the servo's P gain setting, for the viewer readout.
        # MX-28: measured, dissertation Table 3.4 (P gain, kp). XM540: e-Manual
        # estimate used in add_physical_props.py (P gain 800 -> 49 N m/rad, linear).
        "pGain": {"MX-28": [[0, 0], [16, 4.83], [32, 8.43], [48, 11.64], [64, 18.03],
                            [96, 37.86], [128, 55.04], [160, 71.78], [254, 127.26]],
                  "XM540": [[0, 0], [800, 49.0], [16383, 16383 * 49.0 / 800]]},
        "friction": float(model.geom_friction[model.geom("floor").id, 0]),
        "gaits": gaits,
        "geom_rgba": [geom_color(model.mesh(model.geom_dataid[g]).name)
                      if model.geom_dataid[g] >= 0 else [0.85, 0.85, 0.82, 1.0]
                      for g in range(model.ngeom)],
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    model = build_model()
    meta = build_meta(model)
    with open(os.path.join(OUT_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    size = sum(os.path.getsize(os.path.join(r, n)) for r, _, fs in os.walk(OUT_DIR) for n in fs)
    print(f"Wrote {OUT_DIR}: robot.xml + {len(os.listdir(MODEL_DIR)) - 1} meshes, "
          f"{model.nu} actuators, gaits {', '.join(meta['gaits'])}, "
          f"servos {meta['servoDefaults']}, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
