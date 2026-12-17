"""
gait_playback.py

Validation: plays the BRDF-Solver walking gait (gait_angles/*.csv) on
full_fly_physics.xml and checks that it reproduces walking on flat ground.
Run AFTER add_physical_props.py.

MODES
  kinematic (default)  Sets every joint angle directly each frame (no physics).
                       Shows the gait exactly as the solver computed it, even
                       where it goes past a joint limit.
  actuated             Sends the angles as commands to the position actuators
                       and steps the physics. Shows what the servos can follow
                       (kp, damping, armature, torque limit, joint limits).

USAGE (from flygym/, using the uv environment):
    # watch it (on macOS the viewer needs mjpython, not python)
    .venv/bin/mjpython shirley-testing/part_a_model/gait_playback.py
    .venv/bin/mjpython shirley-testing/part_a_model/gait_playback.py --mode actuated --speed 0.5

    # no viewer: run 2 cycles and print the checks
    .venv/bin/python shirley-testing/part_a_model/gait_playback.py --check
    .venv/bin/python shirley-testing/part_a_model/gait_playback.py --check --mode actuated

INPUT FORMAT (gait_angles/<leg>.csv, written by the MATLAB export, no header)
  col 0: time (s), 102 samples, 0.0198 s apart. The cycle is periodic: the
         sample after the last one is the first one again (period 2.02 s).
  then one column per solver joint, proximal to distal, in radians:
    mid/hind (LH RH LM RM): ThC, CTr, TrF, FTi, TiTar
    front    (LF RF)      : ThC1, ThC3, CTr, TrF, FTi, TiTar
  ThC (mid/hind) and TiTar are always 0: they are not joints in the robot.
  Order source: BRDF-Solver design_drosophibot.m ("Thetas stored from most
  proximal to least proximal", and the legend of its joint-angle plot).

MAPPING
  M1. model qpos = solver angle, unchanged. build_full_fly.py sets every
      joint's axis direction and zero from the solver, so the model already
      uses the solver's convention.
  M2. Leg names: hind1/mid1/frontL = left (x < 0), hind2/mid2/frontR = right,
      same as add_physical_props.py.
  M3. Between samples the angles are linearly interpolated.

KNOWN ISSUES
  Some joints go past the Table 4.1 limits in this gait (--check lists
  them). Kinematic mode shows it anyway; actuated mode is stopped at the limit.
  The torso is fixed in space, gravity is off and there are no collisions, so
  the legs move in the air: this checks joint motion, not walking dynamics.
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
MODEL_XML = os.path.join(PATHS.PART_A, "full_fly_physics.xml")
sys.path.insert(0, SCRIPT_DIR)
from gait_versions import gait_angles_dir, add_gait_argument

SOLVER_JOINTS = {
    "mid_hind": ["ThC", "CTr", "TrF", "FTi", "TiTar"],
    "front": ["ThC1", "ThC3", "CTr", "TrF", "FTi", "TiTar"],
}
NOT_IN_MODEL = {"ThC", "TiTar"}                  # always 0 in the gait
LEGS = {  # solver leg -> (model leg suffix, side)                       M2
    "LH": ("hind1", "L"), "RH": ("hind2", "R"),
    "LM": ("mid1", "L"), "RM": ("mid2", "R"),
    "LF": ("frontL", "L"), "RF": ("frontR", "R"),
}


# ------------------------------------------------------------------ gait
def load_gait(model, gait_dir=None):
    """Returns (dt, period, targets[n_samples, n_joints], qpos_adr, names)."""
    columns, names, times = [], [], None
    for leg, (suffix, side) in LEGS.items():
        data = np.loadtxt(os.path.join(gait_dir or gait_angles_dir(), f"{leg}.csv"),
                          delimiter=",")
        t, angles = data[:, 0], data[:, 1:]
        times = t if times is None else times
        if not np.allclose(t, times):
            raise ValueError(f"{leg}.csv has a different time vector")
        joints = SOLVER_JOINTS["front" if leg.endswith("F") else "mid_hind"]
        if angles.shape[1] != len(joints):
            raise ValueError(f"{leg}.csv: expected {len(joints)} angle columns, "
                             f"got {angles.shape[1]}")
        for col, jtype in enumerate(joints):
            if jtype in NOT_IN_MODEL:
                if np.any(np.abs(angles[:, col]) > 1e-9):
                    print(f"WARNING: {leg} {jtype} is not 0 in the gait but has "
                          f"no joint in the model; ignored.")
                continue
            columns.append(angles[:, col])                 # M1
            names.append(f"{jtype}_{suffix}")

    missing = [j for j in range(model.njnt)
               if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
               and model.joint(j).name not in names]
    if missing:
        print("WARNING: model joints with no gait data (held at 0): "
              + ", ".join(model.joint(j).name for j in missing))
    qpos_adr = np.array([model.joint(n).qposadr[0] for n in names])
    dt = float(np.mean(np.diff(times)))
    period = dt * len(times)                       # periodic, see docstring
    return dt, period, np.stack(columns, axis=1), qpos_adr, names


def target_at(t, dt, targets):
    """Linear interpolation, wrapping around the periodic cycle (M3)."""
    n = len(targets)
    s = (t / dt) % n
    i = int(np.floor(s))
    w = s - i
    return (1 - w) * targets[i] + w * targets[(i + 1) % n]


# ------------------------------------------------------------------ checks
def foot_tip_geoms(model):
    """Geom id of each leg's plastic tarsus tip, by its mesh name."""
    feet = {}
    for leg, (suffix, _) in LEGS.items():
        mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, f"{suffix}_tarsus_tip")
        geom = np.where((model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
                        & (model.geom_dataid == mesh_id))[0]
        feet[leg] = int(geom[0])
    return feet


def lowest_point(model, data, geom_id):
    """World xyz of the lowest vertex of a mesh geom (what would touch a floor)."""
    mesh = model.geom_dataid[geom_id]
    a, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    verts = model.mesh_vert[a:a + n]
    R = data.geom_xmat[geom_id].reshape(3, 3)
    world = verts @ R.T + data.geom_xpos[geom_id]
    return world[world[:, 2].argmin()].copy()


def stance_stats(points, dt, duty=0.55):
    """Treat the lowest `duty` fraction of samples as stance (one contiguous
    window of the cycle). Returns (flatness std mm, ground z mm, vy, vx mm/s)."""
    p = np.asarray(points) * 1000
    n = len(p)
    idx = np.sort(np.argsort(p[:, 2])[:int(duty * n)])
    gaps = np.diff(np.r_[idx, idx[0] + n])
    k = int(np.argmax(gaps))                     # unwrap around the cycle end
    idx = np.r_[idx[k + 1:], idx[:k + 1] + n]
    st = p[idx % n]
    vy = np.polyfit(idx * dt, st[:, 1], 1)[0]
    vx = np.polyfit(idx * dt, st[:, 0], 1)[0]
    return st[:, 2].std(), np.median(st[:, 2]), vy, vx


def run_check(model, data, mode, dt, period, targets, qpos_adr, names, cycles=2):
    lo, hi = model.jnt_range[[model.joint(n).id for n in names]].T

    # 1. joint limits
    print("\n1. Gait angles outside the model's joint limits (deg):")
    any_out = False
    for k, n in enumerate(names):
        q = targets[:, k]
        if q.min() < lo[k] - 1e-6 or q.max() > hi[k] + 1e-6:
            any_out = True
            frac = np.mean((q < lo[k]) | (q > hi[k])) * 100
            print(f"   {n:14s} gait [{np.degrees(q.min()):6.1f}, {np.degrees(q.max()):6.1f}]"
                  f"  limit [{np.degrees(lo[k]):6.1f}, {np.degrees(hi[k]):6.1f}]"
                  f"  outside {frac:4.0f}% of the cycle")
    if not any_out:
        print("   none")
    print("   Soft limits (current hardware, not enforced; see joint_limits.csv):")
    from soft_limits import soft_limit_report
    for line in soft_limit_report(names, targets, what="of the cycle"):
        print(line)

    # 2. run the cycle(s)
    feet = foot_tip_geoms(model)
    n_steps = int(round(cycles * period / model.opt.timestep))
    sample_every = max(1, int(round(dt / model.opt.timestep)))
    foot_pts = {leg: [] for leg in feet}
    err = []
    mujoco.mj_resetData(model, data)
    if mode == "actuated":
        data.qpos[qpos_adr] = targets[0]
        data.ctrl[:] = 0
        act_of = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names]
    for step in range(n_steps):
        q_target = target_at(data.time, dt, targets)
        if mode == "kinematic":
            data.qpos[qpos_adr] = q_target
            mujoco.mj_forward(model, data)
            data.time += model.opt.timestep
        else:
            data.ctrl[act_of] = q_target
            mujoco.mj_step(model, data)
        if step % sample_every == 0 and data.time >= (cycles - 1) * period:
            for leg, g in feet.items():
                foot_pts[leg].append(lowest_point(model, data, g))
            err.append(data.qpos[qpos_adr] - q_target)

    # 3. stance: when walking on flat ground, each foot should sit at one height
    #    during stance and slide straight backward (-y) at the body's speed,
    #    the same speed for every leg.
    print("\n2. Stance check, lowest point of each tarsus tip (mm, mm/s; +y = forward):")
    print("   leg  flatness  ground z   slide y   slide x   lift")
    for leg, pts in foot_pts.items():
        flat, ground, vy, vx = stance_stats(pts, dt)
        z = np.array(pts)[:, 2] * 1000
        print(f"   {leg}   {flat:6.1f}   {ground:8.1f}  {vy:8.1f}  {vx:8.1f}  {z.max() - z.min():6.1f}")
    print("   Good: flatness near 0, the same ground z and slide y for all legs, "
          "slide x near 0.")

    # 4. tracking error (actuated only)
    if mode == "actuated":
        e = np.degrees(np.abs(np.array(err)))
        print("\n3. Actuated tracking error over the last cycle (deg):")
        order = np.argsort(-e.max(axis=0))
        for k in order:
            print(f"   {names[k]:14s} max {e[:, k].max():6.1f}   mean {e[:, k].mean():6.1f}")


# ------------------------------------------------------------------ viewer
def run_viewer(model, data, mode, dt, period, targets, qpos_adr, names, speed):
    import mujoco.viewer
    act_of = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names]
    mujoco.mj_resetData(model, data)
    data.qpos[qpos_adr] = targets[0]
    mujoco.mj_forward(model, data)
    print(f"Playing {mode} gait, period {period:.2f} s, speed x{speed}. Close the window to stop.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        wall0, sim0 = time.time(), data.time
        while viewer.is_running():
            wall_t = (time.time() - wall0) * speed + sim0
            if mode == "kinematic":
                data.time = wall_t
                data.qpos[qpos_adr] = target_at(data.time, dt, targets)
                mujoco.mj_forward(model, data)
            else:
                while data.time < wall_t:
                    data.ctrl[act_of] = target_at(data.time, dt, targets)
                    mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.005)


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["kinematic", "actuated"], default="kinematic")
    p.add_argument("--check", action="store_true", help="no viewer; print the checks")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed factor")
    p.add_argument("--model", default=MODEL_XML)
    add_gait_argument(p)
    args = p.parse_args()

    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)
    gait_dir = gait_angles_dir(args.gait)
    dt, period, targets, qpos_adr, names = load_gait(model, gait_dir)
    print(f"Loaded {len(names)} joints x {len(targets)} samples "
          f"(dt {dt * 1000:.1f} ms, period {period:.3f} s) from {gait_dir}")

    if args.check:
        run_check(model, data, args.mode, dt, period, targets, qpos_adr, names)
    else:
        try:
            run_viewer(model, data, args.mode, dt, period, targets, qpos_adr, names, args.speed)
        except RuntimeError as e:
            if sys.platform == "darwin" and "mjpython" in str(e):
                sys.exit("On macOS the MuJoCo viewer must be started with mjpython:\n"
                         "    .venv/bin/mjpython shirley-testing/part_a_model/gait_playback.py")
            raise


if __name__ == "__main__":
    main()
