"""
walk_test.py

Plays the BRDF-Solver gait on the free-standing robot in
full_fly_physics_gravity.xml (free torso, gravity, floor, foot contacts;
written by add_floor_and_gravity.py).

Sequence: start from the "standing" keyframe (solver resting posture) and settle, blend the servo
commands from the rest pose to the gait's first frame, then send the gait
angles (gait_angles/*.csv, unchanged: the model uses the solver's convention)
to the position actuators for several cycles.

Benchmark: the solver plans 0.085 m of body travel per step (dissertation
Table 3.8), where a step is one stance phase (stance duty 0.6 of the 2.02 s
cycle). The body moves continuously, so the plan is 0.085 / 0.6 = 142 mm per
full cycle (about 70 mm/s), straight ahead (+y) with no turning.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_a_model/walk_test.py              # print per-cycle results
    .venv/bin/mjpython shirley-testing/part_a_model/walk_test.py --view     # watch it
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from standing_test import load_standing, foot_geoms, tilt_deg
from gait_playback import load_gait, target_at
from gait_versions import gait_angles_dir, add_gait_argument

TRAVEL_PER_STANCE = 0.085          # m, dissertation Table 3.8 ("per step")
STANCE_DUTY = 0.6                  # dissertation Table 3.8
PLANNED_TRAVEL_PER_CYCLE = TRAVEL_PER_STANCE / STANCE_DUTY
SETTLE_S = 3.0                     # stand still in the rest pose first
BLEND_S = 1.0                      # rest pose -> gait frame 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--view", action="store_true", help="watch in the viewer (mjpython on macOS)")
    p.add_argument("--cycles", type=int, default=5)
    p.add_argument("--ideal", action="store_true", help="ideal servos (50x the gain, no torque limit), as in Part B")
    add_gait_argument(p)
    args = p.parse_args()

    model, data, rest = load_standing(args.gait)
    if args.ideal:                                       # same values as SERVOS["perfect"] in compare_mappings.py
        model.actuator_gainprm[:, 0] *= 50
        model.actuator_biasprm[:, 1] *= 50
        model.actuator_forcelimited[:] = 0
        for a in range(model.nu):
            xm = model.actuator(a).name.startswith("CTr")
            model.dof_damping[model.jnt_dofadr[model.actuator_trnid[a, 0]]] = 19.8 if xm else 4.0
    feet = foot_geoms(model)
    dt, period, targets, _, names = load_gait(model, gait_angles_dir(args.gait))
    act = np.array([model.actuator(n).id for n in names])
    rest_vec = np.array([rest[n] for n in names])
    torso = model.body("torso").id
    floor = model.geom("floor").id

    def command(t):
        if t < SETTLE_S:
            return rest_vec
        if t < SETTLE_S + BLEND_S:
            w = (t - SETTLE_S) / BLEND_S
            return (1 - w) * rest_vec + w * targets[0]
        return target_at(t - SETTLE_S - BLEND_S, dt, targets)

    t_walk = SETTLE_S + BLEND_S
    t_end = t_walk + args.cycles * period

    if args.view:
        from mujoco import viewer as mj_viewer
        with mj_viewer.launch_passive(model, data) as viewer:
            wall0 = time.time()
            while viewer.is_running():
                while data.time < time.time() - wall0:
                    data.ctrl[act] = command(data.time)
                    mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(0.005)
        return

    print(f"Gait period {period:.2f} s; planned body travel {PLANNED_TRAVEL_PER_CYCLE * 1000:.0f} mm "
          f"per cycle straight ahead (+y).\n")
    print("cycle  forward  sideways  heading  height  pitch   roll   feet down")
    print("        (mm)     (mm)     (deg)   (mm)   (deg)  (deg)   (avg of 6)")

    from soft_limits import load_soft_limits, soft_limit_report
    soft = load_soft_limits()
    soft_names = [n for n in names if n in soft]
    soft_adr = [model.joint(n).qposadr[0] for n in soft_names]
    soft_angles = []

    start = None
    contact_count, samples = 0, 0
    leg_contact = {leg: 0 for leg in feet}
    walk_samples = 0
    next_cycle_end = t_walk + period
    cycle = 0
    while data.time < t_end:
        data.ctrl[act] = command(data.time)
        mujoco.mj_step(model, data)
        if data.time < t_walk:
            continue
        if start is None:
            start = (data.xpos[torso].copy(), data.xmat[torso].reshape(3, 3).copy())
            prev_pos = start[0].copy()
        # feet on the floor
        touching = set()
        for c in data.contact[:data.ncon]:
            for leg, g in feet.items():
                if {c.geom1, c.geom2} == {g, floor}:
                    touching.add(leg)
        soft_angles.append(data.qpos[soft_adr].copy())
        contact_count += len(touching)
        samples += 1
        walk_samples += 1
        for leg in touching:
            leg_contact[leg] += 1
        if data.time >= next_cycle_end:
            cycle += 1
            pos, R = data.xpos[torso], data.xmat[torso].reshape(3, 3)
            step = pos - prev_pos
            roll, pitch = tilt_deg(R, start[1])
            heading = np.degrees(np.arctan2(-(R @ start[1].T @ [0, 1, 0])[0],
                                            (R @ start[1].T @ [0, 1, 0])[1]))
            print(f"{cycle:5d}  {step[1] * 1000:7.1f}  {step[0] * 1000:8.1f}  {heading:7.1f}  "
                  f"{(pos[2] - start[0][2]) * 1000:6.1f}  {pitch:5.1f}  {roll:5.1f}   "
                  f"{contact_count / samples:5.1f}")
            prev_pos = pos.copy()
            contact_count, samples = 0, 0
            next_cycle_end += period

    total = data.xpos[torso] - start[0]
    print(f"\nTotal over {cycle} cycles: forward {total[1] * 1000:.0f} mm "
          f"({total[1] * 1000 / cycle:.0f} mm per cycle, planned "
          f"{PLANNED_TRAVEL_PER_CYCLE * 1000:.0f}), sideways {total[0] * 1000:.0f} mm.")
    print(f"Share of walking time each foot touches the floor (planned {STANCE_DUTY:.0%} stance):")
    print("   " + "   ".join(f"{leg} {leg_contact[leg] / walk_samples:4.0%}" for leg in feet))
    print("Soft joint limits (current hardware, not enforced), actual joint angles while walking:")
    for line in soft_limit_report(soft_names, np.array(soft_angles), soft, what="of walking time"):
        print(line)


if __name__ == "__main__":
    main()
