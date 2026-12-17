"""
scaled_fly_replay.py

Does NeuroMechFly sag like Drosophibot if it is as big and as slow as the robot?
Replays tutorial 2's recording (scripts/replay_behavior_cpu.py, same model, same
adhesion, kp 150) in several variants and compares how the fly holds its body up.

Scaling, without changing the model's size (exact for rigid-body dynamics):
  A fly scaled up by L in every length (mass ~ L^3) and slowed down by T in time
  obeys the same equations as the normal fly except that gravity is T^2/L times
  stronger relative to inertia and to actuators scaled to track the same way.
  With L = 170 (robot / fly mid lower leg, as everywhere in the report) and
  T = 2.02 s / 0.091 s = 22.2 (our retargeting time stretch), T^2/L = 2.9. So the
  normal-size fly, played at its normal speed with gravity x2.9, IS the 170x fly
  slowed 22x: 1 s here = 22 s for the big fly. (Its actuators then correspond to
  about 43 N m/rad at robot scale; the robot's MX-28s are 8.4 N m/rad.)

Variants
  normal         tutorial 2 as is
  big_slow       gravity x T^2/L (the exact 170x / 22x-slower fly)
  heavier        mass and inertia x T^2/L, gravity normal (Sibo's suggestion: same
                 gravity load, but the legs also get T^2/L more inertia)
  big_slow_robot_servos    big_slow with actuators as stiff as the robot's MX-28
                           relative to their load (kp x 8.4/43)
  big_slow_robot_servos_no_adhesion   ... and no foot adhesion (the robot has none)

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_b_retargeting/scaled_fly_replay.py            # all variants
    .venv/bin/python shirley-testing/part_b_retargeting/scaled_fly_replay.py --variants normal big_slow
Writes shirley-testing/outputs/scaled_fly/<variant>.mp4, a side-by-side
comparison.mp4 and a height plot.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import sys
import argparse
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PATHS.FLYGYM, "scripts"))
from replay_behavior_cpu import build_model                      # noqa: E402
from flygym_demo.spotlight_data import MotionSnippet             # noqa: E402

OUT = os.path.join(PATHS.OUTPUTS, "scaled_fly")
L_SCALE = 200.6 / 1.181               # robot / fly mid lower leg (x170, Methods B2)
T_SCALE = 2.02 / 0.091                # robot step period / fly step period
G_FACTOR = T_SCALE ** 2 / L_SCALE     # 2.90
KP_FLY = 150.0                        # uN mm/rad, tutorial 2
KP_SCALED_NM = KP_FLY * 1e-9 * L_SCALE ** 5 / T_SCALE ** 2   # 43 N m/rad at robot scale
KP_ROBOT_NM = 8.4                     # MX-28
TIMESTEP = 1e-4

VARIANTS = {
    "normal": dict(g=1.0, mass=1.0, kp=1.0, adhesion=True,
                   label="Normal fly (tutorial 2)"),
    "big_slow": dict(g=G_FACTOR, mass=1.0, kp=1.0, adhesion=True,
                     label=f"{L_SCALE:.0f}x bigger, 22x slower (gravity x{G_FACTOR:.1f})"),
    "heavier": dict(g=1.0, mass=G_FACTOR, kp=1.0, adhesion=True,
                    label=f"Mass x{G_FACTOR:.1f} (heavier only)"),
    "big_slow_robot_servos": dict(g=G_FACTOR, mass=1.0, kp=KP_ROBOT_NM / KP_SCALED_NM, adhesion=True,
                                  label="Big + slow, robot-strength servos"),
    "big_slow_robot_servos_no_adhesion": dict(g=G_FACTOR, mass=1.0, kp=KP_ROBOT_NM / KP_SCALED_NM,
                                              adhesion=False,
                                              label="Big + slow, robot servos, no adhesion"),
}


def run(name, cfg, snippet):
    fly, sim, sites, actuator_type = build_model(KP_FLY, TIMESTEP)
    m = sim.mj_model
    m.opt.gravity[:] = m.opt.gravity * cfg["g"]
    if cfg["mass"] != 1.0:
        m.body_mass[1:] *= cfg["mass"]
        m.body_inertia[1:] *= cfg["mass"]
    pos_act = [i for i in range(m.nu) if "adhes" not in m.actuator(i).name]
    m.actuator_gainprm[pos_act, 0] *= cfg["kp"]
    m.actuator_biasprm[pos_act, 1] *= cfg["kp"]

    target = snippet.get_joint_angles(output_timestep=TIMESTEP,
                                      output_dof_order=fly.get_actuated_jointdofs_order(actuator_type))
    n = target.shape[0]
    thorax = m.body(f"{fly.name}/c_thorax").id
    act_dofs = fly.get_actuated_jointdofs_order(actuator_type)
    all_dofs = fly.get_jointdofs_order()
    idx = [all_dofs.index(d) for d in act_dofs]

    sim.reset()
    sim.set_leg_adhesion_states(fly.name, np.full(6, cfg["adhesion"], dtype=bool))
    sim.warmup()
    z, err = np.zeros(n), np.zeros(n)
    for k in range(n):
        sim.set_actuator_inputs(fly.name, actuator_type, target[k])
        sim.step()
        z[k] = sim.mj_data.xpos[thorax][2]
        err[k] = np.sqrt(np.mean((sim.get_joint_angles(fly.name)[idx] - target[k]) ** 2))
        sim.render_as_needed()
    path = os.path.join(OUT, f"{name}.mp4")
    sim.renderer.save_video(path)
    return np.arange(n) * TIMESTEP, z, err, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    snippet = MotionSnippet()
    print(f"L = {L_SCALE:.0f}, T = {T_SCALE:.1f}, gravity factor T^2/L = {G_FACTOR:.2f}; "
          f"scaled-fly actuators = {KP_SCALED_NM:.1f} N m/rad at robot scale (robot MX-28 {KP_ROBOT_NM})\n")
    results = {}
    for name in args.variants:
        t, z, err, path = run(name, VARIANTS[name], snippet)
        results[name] = (t, z, err, path)
    z0 = np.median(results[args.variants[0]][1])
    print(f"{'variant':36s} thorax height (mm, median / min)   vs first   joint error (deg RMS, median)")
    for name, (t, z, err, _) in results.items():
        print(f"{name:36s} {np.median(z):6.3f} / {z.min():6.3f}            "
              f"{(np.median(z) / z0 - 1):+6.0%}     {np.degrees(np.median(err)):5.1f}")

    fig, ax = plt.subplots(figsize=(8, 3.5), tight_layout=True)
    for name, (t, z, _, _) in results.items():
        ax.plot(t, z, label=VARIANTS[name]["label"])
    ax.set_xlabel("time (s, fly time; x22 for the big fly)")
    ax.set_ylabel("thorax height (mm, fly scale)")
    ax.legend(fontsize=7)
    fig.savefig(os.path.join(OUT, "thorax_height.png"), dpi=130)

    # side-by-side video with a caption under each panel
    paths = [results[n][3] for n in args.variants]
    inputs = sum([["-i", p] for p in paths], [])
    pads = ";".join(f"[{i}:v]pad=iw:ih+28:0:0:color=black[v{i}]" for i in range(len(paths)))
    stack = "".join(f"[v{i}]" for i in range(len(paths))) + f"hstack=inputs={len(paths)}[out]"
    cmd = ["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", f"{pads};{stack}",
           "-map", "[out]", os.path.join(OUT, "comparison.mp4")]
    if len(paths) > 1 and subprocess.run(cmd).returncode == 0:
        print(f"\nWrote {OUT}/comparison.mp4 (left to right: {', '.join(args.variants)})")
    print(f"Wrote {OUT}/<variant>.mp4 and thorax_height.png")


if __name__ == "__main__":
    main()
