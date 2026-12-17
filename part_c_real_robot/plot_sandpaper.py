"""
plot_sandpaper.py: the sandpaper floor walk (2026-12-14, run 1) against the plan, the simulation with the
robot's settings and the normal-floor walk (2026-12-07), for the two joints that get worse on sandpaper and
the two worst-lagging ones that get better. Prints the numbers used in the report (Results C3).
    .venv/bin/python shirley-testing/part_c_real_robot/plot_sandpaper.py
        ->  outputs/report_figures/Results-C3_sandpaper.png
        ->  outputs/report_figures/not_in_report/Results-C3_sandpaper_all_joints.png (same lines, all 22 servos)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import project_paths as PATHS  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

U = 0.088
RUNS = {"normal 1": "2026-12-07_165516", "normal 2": "2026-12-07_175318",
        "sandpaper 1": "2026-12-14_145922", "sandpaper 2": "2026-12-14_151032"}
XM540 = [0, 3, 6, 9, 14, 19]
SHOW = {10: "right middle TrF", 21: "right front knee", 4: "right hind TrF", 8: "left middle knee"}


def load(stamp):
    d = np.genfromtxt(os.path.join(HERE, "logs", f"plan_D48_slow30_floor_all22_stiff_{stamp}.csv"), delimiter=",", names=True)
    get = lambda k: np.stack([d[f"{k}{i}"] for i in range(22)], 1)
    pos, goal = (get("pos") - 2048) * U, (get("goal") - 2048) * U
    return dict(t=np.arange(len(d)) * np.median(np.diff(d["t_s"])) - np.median(np.diff(d["t_s"])), pos=pos,
                err=pos[1:] - goal[:-1], load=np.abs(get("load")) / 10)


R = {n: load(s) for n, s in RUNS.items()}
c = np.load(os.path.join(PATHS.OUTPUTS, "knee48", "sim_robot_settings_D48.npz"))

fig, axs = plt.subplots(len(SHOW), 1, figsize=(11, 1.95 * len(SHOW) + 0.7), sharex=True)
for ax, (i, name) in zip(axs, SHOW.items()):
    ax.plot(c["t_plan"], c["plan_c"][:, i], "--", color="#222222", lw=1.1, label="plan", zorder=4)
    ax.plot(c["t_sim"], c["sim"][:, i], color="#2a6fdb", lw=1.0, label="simulation")
    ax.plot(R["normal 1"]["t"], R["normal 1"]["pos"][:, i], color="#3a9a6b", lw=1.3, label="robot, lab floor")
    ax.plot(R["sandpaper 1"]["t"], R["sandpaper 1"]["pos"][:, i], color="#e07b39", lw=1.6, label="robot, sandpaper")
    ax.set_ylabel(f"ID {i}\n{name} (°)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_xlim(0, 60)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, fontsize=9, frameon=False)
axs[-1].set_xlabel("time (s), walk 30× slower than the fly")
fig.tight_layout(rect=(0, 0, 1, 0.955))
out = os.path.join(PATHS.OUTPUTS, "report_figures", "Results-C3_sandpaper.png")
fig.savefig(out, dpi=200)
print(out)

rms = {n: np.sqrt((r["err"] ** 2).mean(0)) for n, r in R.items()}
for n, r in R.items():
    print(f"{n}: mean RMS {rms[n].mean():.2f}, without IDs 10 and 21 {np.delete(rms[n], [10, 21]).mean():.2f}")
    far = np.abs(r["err"]).max(0)
    print("   ", {i: (round(float(rms[n][i]), 1), round(float(far[i]), 1), round(100 * float((r['load'][:, i] >= 95).mean()), 1)) for i in (10, 21, 4, 17, 8, 11, 1)}, "(RMS, worst, % full torque)",
          "max XM540 RMS", rms[n][XM540].max().round(2))
    k = np.abs(r["err"][:, 21]) > 35
    print("    ID 21 past 35 deg:", round(k.sum() * .04, 2), "s")
    for i in (10, 21):
        ix = np.flatnonzero(np.abs(r["err"][:, i]) > 15)
        if len(ix):
            print(f"    ID {i} >15 deg:", [f"{r['t'][g[0]+1]:.1f}-{r['t'][g[-1]+1]:.1f} peak {np.abs(r['err'][g, i]).max():.0f}" for g in np.split(ix, np.flatnonzero(np.diff(ix) > 5) + 1)])
for a, b in (("normal 1", "normal 2"), ("sandpaper 1", "sandpaper 2"), ("normal 1", "sandpaper 1")):
    print(f"{a} vs {b}: {np.sqrt(((R[a]['err'] - R[b]['err']) ** 2).mean(0)).mean():.2f} deg")
for n in ("normal 1", "sandpaper 1"):
    r = R[n]; s = np.stack([np.interp(r["t"], c["t_sim"], c["sim"][:, i]) for i in range(22)], 1)
    print(n, "robot - sim", np.sqrt(((r["pos"] - s) ** 2).mean(0)).mean().round(2))
p = np.stack([np.interp(c["t_sim"], c["t_plan"], c["plan_c"][:, i]) for i in range(22)], 1); m = c["t_sim"] >= 0
print("sim worst error IDs 10, 21:", np.abs(c["sim"] - p)[m][:, [10, 21]].max(0).round(1))


# ---- the same comparison for all 22 servos (not in the report; the report shows the four above)
from export_plan import ID_TO_JOINT                                   # noqa: E402
LEG_NAME = {"hind1": "LH", "hind2": "RH", "mid1": "LM", "mid2": "RM", "frontL": "LF", "frontR": "RF"}
fig, axs = plt.subplots(11, 2, figsize=(16, 24), sharex=True)
for i, ax in enumerate(axs.T.flat):
    jt, suffix = ID_TO_JOINT[i].split("_")
    ax.plot(c["t_plan"], c["plan_c"][:, i], "--", color="#222222", lw=1.0, label="plan", zorder=4)
    ax.plot(c["t_sim"], c["sim"][:, i], color="#2a6fdb", lw=0.9, label="simulation")
    ax.plot(R["normal 1"]["t"], R["normal 1"]["pos"][:, i], color="#3a9a6b", lw=1.1, label="robot, lab floor")
    ax.plot(R["sandpaper 1"]["t"], R["sandpaper 1"]["pos"][:, i], color="#e07b39", lw=1.3, label="robot, sandpaper")
    ax.set_title(f"ID {i}: {LEG_NAME[suffix]} {jt} ({'XM540' if i in XM540 else 'MX-28'})   RMS error "
                 f"floor {rms['normal 1'][i]:.1f}°, sandpaper {rms['sandpaper 1'][i]:.1f}°", fontsize=9, loc="left")
    ax.set_ylabel("°", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_xlim(0, 60)
for ax in axs[-1]:
    ax.set_xlabel("time (s), walk 30× slower than the fly")
h, l = axs[0, 0].get_legend_handles_labels()
fig.suptitle("First sandpaper walk (2026-12-14) vs the first lab-floor walk (2026-12-07), the plan and the simulation: "
             "all 22 servos (left column IDs 0-10, right column 11-21)", y=0.997, fontsize=11)
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.988), ncol=4, fontsize=10, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.975))
out = os.path.join(PATHS.OUTPUTS, "report_figures", "not_in_report", "Results-C3_sandpaper_all_joints.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=130)
print(out)
