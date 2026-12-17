"""
plot_failures.py: zoomed views of the joints that fail on the real robot (Results C3, "Why these joints fail").
For each case: the plan, the robot's angle and the servo's reported load, with the fly's stance of that leg
shaded (fly_stance, as in failure_analysis.py). Lab floor: run 1 of 2026-12-07; sandpaper: run 1 of 2026-12-14.
    .venv/bin/python shirley-testing/part_c_real_robot/plot_failures.py
        ->  outputs/report_figures/Results-C3_failures.png
"""
import os, sys, contextlib, io
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import project_paths as PATHS  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import knee48_stage as k, compare_mappings as cm, servo_stage_sweep as sw  # noqa: E402
    import plot_sandpaper as ps  # noqa: E402
    cm.ROBOT_STEP_S = cm.FLY_STEP_S * k.SLOW
    cm.RANGE_OVERRIDE.update({j: (k.KNEE_LO, np.radians(45.0)) for j in k.HIND_KNEES})
    sw.setup()

STANCE, TP, PLAN = sw.G["stance"], ps.c["t_plan"], ps.c["plan_c"]
FLOOR, SAND, INK = "#3a9a6b", "#e07b39", "#222222"
# (servo ID, leg, run, time window in s, title)
CASES = [(4, "rh", "normal 1", (17, 27), "(a) ID 4, right hind TrF, lab floor"),
         (17, "rf", "normal 1", (20, 27), "(b) ID 17, right front ThC1, lab floor"),
         (8, "lm", "normal 1", (16, 24.5), "(c) ID 8, left middle knee, lab floor"),
         (8, "lm", "normal 1", (3.5, 8), "(d) ID 8, a similar fold at 5--7 s, lab floor"),
         (10, "rm", "sandpaper 1", (41, 48.5), "(e) ID 10, right middle TrF, sandpaper"),
         (21, "rf", "sandpaper 1", (14, 18.5), "(f) ID 21, right front knee, sandpaper")]

fig = plt.figure(figsize=(13, 10.5))
outer = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.22, left=0.06, right=0.99, top=0.92, bottom=0.07)
for c, (i, leg, run, (a, b), title) in enumerate(CASES):
    g = outer[c // 3, c % 3].subgridspec(2, 1, height_ratios=[2.2, 1], hspace=0.08)
    ax, axl = fig.add_subplot(g[0]), None
    axl = fig.add_subplot(g[1], sharex=ax)
    r, st = ps.R[run], STANCE[leg].astype(int)
    e = np.flatnonzero(np.diff(np.r_[0, st, 0]))
    for s0, s1 in zip(e[::2], e[1::2]):
        for x in (ax, axl):
            x.axvspan(TP[s0], TP[min(s1, len(TP) - 1)], color="#ebe6da", lw=0, zorder=0)
    color = SAND if "sand" in run else FLOOR
    ax.plot(TP, PLAN[:, i], "--", color=INK, lw=1.1, label="plan")
    ax.plot(r["t"], r["pos"][:, i], color=color, lw=1.6, label="robot")
    axl.plot(r["t"], r["load"][:, i], color="#555555", lw=1.1)
    axl.axhline(100, color="#b22222", lw=0.8, ls=":")
    m, m2 = (TP > a) & (TP < b), (r["t"] > a) & (r["t"] < b)
    lo = min(PLAN[m, i].min(), r["pos"][m2, i].min())
    hi = max(PLAN[m, i].max(), r["pos"][m2, i].max())
    ax.set_ylim(lo - 4, hi + 4)
    axl.set_xlim(a, b)
    axl.set_ylim(0, 112)
    ax.set_title(title.replace("--", "–"), fontsize=10, loc="left", color=INK)
    plt.setp(ax.get_xticklabels(), visible=False)
    axl.set_xlabel("time (s)", fontsize=9)
    if c % 3 == 0:
        ax.set_ylabel("angle (°)", fontsize=9)
        axl.set_ylabel("load (%)", fontsize=9)
    for x in (ax, axl):
        x.tick_params(labelsize=8)
        x.spines[["top", "right"]].set_visible(False)

h = [plt.Line2D([], [], ls="--", color=INK, lw=1.1), plt.Line2D([], [], color=FLOOR, lw=1.6),
     plt.Line2D([], [], color=SAND, lw=1.6), plt.Rectangle((0, 0), 1, 1, color="#ebe6da"),
     plt.Line2D([], [], color="#b22222", lw=0.8, ls=":")]
fig.legend(h, ["plan", "robot, lab floor", "robot, sandpaper", "the fly's foot of that leg is down (stance)",
               "100 % load (full torque)"], loc="upper center", ncol=5, frameon=False, fontsize=9.5)
out = os.path.join(PATHS.OUTPUTS, "report_figures", "Results-C3_failures.png")
fig.savefig(out, dpi=200, facecolor="white")
print("wrote", out)
