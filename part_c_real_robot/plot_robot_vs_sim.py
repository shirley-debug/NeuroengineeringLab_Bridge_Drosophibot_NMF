"""
plot_robot_vs_sim.py   (Part C: joint angles, plan vs simulation vs real robot)

For every joint: the plan (plan D, Part B), the simulation run with the robot's settings
(30x, MX-28 19.8 N m/rad = P 2000, XM540 306 = P 5000, hind knees clamped at -48 deg; on the floor)
and the real robot's measured angle on the floor (run_robot.py log). The fly itself is not drawn:
its joints do not map one to one onto the robot's (Part B3); plan D is the fly retargeted.

The simulation is cached in outputs/knee48/sim_robot_settings[_D48].npz (delete it to rerun).
A log of plan_D48_slow30.csv (plan D re-solved with the -48 limit) is compared with that plan and its simulation.
Writes, next to the log: <log>_vs_sim_<leg>.png (one per leg, whole walk) and <log>_vs_sim_zoom.png
(the most loaded joints around the left middle knee's lag at about 19 s).
The robot's positions are shifted one tick earlier: the script reads each position right after sending
that tick's goal, so it is about 40 ms old (same correction as analyze_robot_log.py).

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_c_real_robot/plot_robot_vs_sim.py shirley-testing/part_c_real_robot/logs/<floor log>.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import argparse
import os
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from export_plan import ID_TO_JOINT                                   # noqa: E402

UNIT_DEG = 0.088
CACHES = {False: os.path.join(PATHS.OUTPUTS, "knee48", "sim_robot_settings.npz"),
          True: os.path.join(PATHS.OUTPUTS, "knee48", "sim_robot_settings_D48.npz")}
LEGS = [("LH", "hind1"), ("RH", "hind2"), ("LM", "mid1"), ("RM", "mid2"), ("LF", "frontL"), ("RF", "frontR")]
ZOOM_IDS, ZOOM_T = [1, 4, 8, 11, 17], (12.0, 28.0)
C_PLAN, C_SIM, C_ROBOT = "#222222", "#2a6fdb", "#e07b39"


def simulate(resolved, cache):
    """plan D limited at -48 (hind knees) played in simulation with the robot's settings:
    clamped (plan_D_slow30.csv) or re-solved with the limit (plan_D48_slow30.csv, resolved=True)."""
    import knee48_stage as k
    import compare_mappings as cm
    import servo_stage_sweep as sw
    cm.ROBOT_STEP_S = cm.FLY_STEP_S * k.SLOW
    cm.RANGE_OVERRIDE.update({j: (k.KNEE_LO, np.radians(45.0)) for j in k.HIND_KNEES})
    sw.setup()
    fly, fps = cm.fly_points()
    dofs = sw.G["R0"]["dofs"]
    _, lo, hi = k.ci.make_fk(dofs)
    lo48 = lo.copy()
    for j in k.HIND_KNEES:
        lo48[dofs.index(j)] = k.KNEE_LO
    raw = np.load(k.PLAN_D)["dof_values"]
    plan_b = k.smooth_clip(raw, fps, lo, hi)                          # Part B (hind knee to -61)
    plan_c = k.smooth_clip(np.load(k.PLAN_NEW)["dof_values"] if resolved else raw, fps, lo48, hi)   # as played
    R = dict(sw.G["R0"], theta=plan_c)
    S = cm.simulate("cad", R, fps, servo=dict(mx_kp=k.MX_KP, mx_d=k.MX_D, xm_kp=k.xm_kp(5000), xm_d=k.XM_D))
    t_plan = np.arange(len(raw)) / fps * k.SLOW
    cols = [dofs.index(j) for j in ID_TO_JOINT]
    scol = [S["dofs"].index(j) for j in ID_TO_JOINT]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, t_plan=t_plan, plan_b=np.degrees(plan_b[:, cols]), plan_c=np.degrees(plan_c[:, cols]),
             t_sim=np.asarray(S["t"]), sim=np.degrees(np.asarray(S["real"])[:, scol]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--report", action="store_true",
                    help="also write the report figure outputs/report_figures/Results-C4_robot_vs_sim.png and copy "
                         "this run's per-leg figures into outputs/report_figures/not_in_report/")
    a = ap.parse_args()
    resolved = os.path.basename(a.log).startswith("plan_D48_")
    cache = CACHES[resolved]
    if not os.path.exists(cache) or "plan_c" not in np.load(cache).files:
        print("simulating the plan with the robot's settings (about a minute) ...")
        simulate(resolved, cache)
    c = np.load(cache)
    plan = c["plan_c"] if resolved else c["plan_b"]
    keep = c["t_sim"] >= 0
    t_sim, sim = c["t_sim"][keep], c["sim"][keep]
    d = np.genfromtxt(a.log, delimiter=",", names=True)
    dt = np.median(np.diff(d["t_s"]))
    t = np.arange(len(d)) * dt - dt          # goal k is sent at k*dt; its position is read about one tick later
    ids = [int(n[3:]) for n in d.dtype.names if n.startswith("pos")]
    robot = {i: (d[f"pos{i}"] - 2048) * UNIT_DEG for i in ids}
    goal = {i: (d[f"goal{i}"] - 2048) * UNIT_DEG for i in ids}
    base = os.path.splitext(a.log)[0]
    where = "floor" if "_floor_" in a.log else "air"

    def panel(ax, i, xlim=None):
        ax.plot(c["t_plan"], plan[:, i], "--", color=C_PLAN, lw=1,
                label="plan D, re-solved with hind knees ≥ -48°" if resolved else "plan D (Part B)")
        if i in (2, 5) and not resolved:
            ax.plot(t, goal[i], ":", color=C_PLAN, lw=1.2, label="plan sent (knee clamped at -48°)")
        ax.plot(t_sim, sim[:, i], color=C_SIM, lw=1.2, label="simulation, robot settings")
        if i in robot:
            ax.plot(t, robot[i], color=C_ROBOT, lw=1.2, label=f"real robot ({where})")
        ax.set_ylabel(f"ID {i} {ID_TO_JOINT[i].split('_')[0]} (°)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        if xlim:
            ax.set_xlim(*xlim)

    for leg, suffix in LEGS:
        js = [i for i, j in enumerate(ID_TO_JOINT) if j.endswith("_" + suffix)]
        fig, axs = plt.subplots(len(js), 1, figsize=(11, 1.9 * len(js) + 0.6), sharex=True, squeeze=False)
        for ax, i in zip(axs[:, 0], js):
            panel(ax, i)
        h, l = axs[0, 0].get_legend_handles_labels()
        if leg in ("LH", "RH"):
            h, l = axs[-1, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=4, fontsize=8, frameon=False)
        axs[-1, 0].set_xlabel("time (s), robot walk at 30× slower than the fly")
        fig.suptitle(f"{leg} leg: joint angles", y=0.995, fontsize=10, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(f"{base}_vs_sim_{leg.lower()}.png", dpi=150)
        plt.close(fig)

    fig, axs = plt.subplots(len(ZOOM_IDS), 1, figsize=(11, 1.9 * len(ZOOM_IDS) + 0.6), sharex=True, squeeze=False)
    for ax, i in zip(axs[:, 0], ZOOM_IDS):
        panel(ax, i, ZOOM_T)
        ax.set_ylabel(f"ID {i} {ID_TO_JOINT[i]} (°)", fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=3, fontsize=8, frameon=False)
    axs[-1, 0].set_xlabel("time (s)")
    fig.suptitle("The most loaded joints, around the left middle knee's lag", y=0.995, fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f"{base}_vs_sim_zoom.png", dpi=150)
    plt.close(fig)

    if a.report:
        # the five joints that track worse than 2 deg on the floor (and reach full torque), worst first
        ids_r = [4, 17, 8, 11, 1]
        nice = {4: "right hind TrF", 17: "right front ThC1", 8: "left middle knee",
                11: "right middle knee", 1: "left hind TrF"}
        fig, axs = plt.subplots(len(ids_r), 1, figsize=(10, 1.75 * len(ids_r) + 0.7), sharex=True, squeeze=False)
        for ax, i in zip(axs[:, 0], ids_r):
            panel(ax, i, ZOOM_T)
            ax.set_ylabel(f"ID {i}\n{nice[i]} (°)", fontsize=8)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, frameon=False)
        axs[-1, 0].set_xlabel("time (s), walk 30× slower than the fly")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out = os.path.join(PATHS.OUTPUTS, "report_figures", "Results-C4_robot_vs_sim.png")
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print("report figure:", out)
        extra = os.path.join(PATHS.OUTPUTS, "report_figures", "not_in_report")    # the same run, every leg, whole walk
        os.makedirs(extra, exist_ok=True)
        for leg, _ in LEGS:
            shutil.copy(f"{base}_vs_sim_{leg.lower()}.png", os.path.join(extra, f"Results-C4_robot_vs_sim_{leg.lower()}.png"))
        print("every leg:", extra)

    # numbers: robot vs simulation, per joint (RMS of the difference over the walk)
    print("ID  joint          robot-plan RMS  sim-plan RMS  robot-sim RMS (deg)")
    for i in ids:
        g = goal[i] if (i in (2, 5) and not resolved) else np.interp(t, c["t_plan"], plan[:, i])
        s = np.interp(t, t_sim, sim[:, i])
        rms = lambda x: np.sqrt(np.mean(x ** 2))
        print(f"{i:2d}  {ID_TO_JOINT[i]:13s}  {rms(robot[i] - g):6.1f}          {rms(s - g):6.1f}        {rms(robot[i] - s):6.1f}")
    print(f"figures: {base}_vs_sim_<leg>.png, {base}_vs_sim_zoom.png")


if __name__ == "__main__":
    main()
