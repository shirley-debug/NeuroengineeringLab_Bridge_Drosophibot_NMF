"""
figure_claw_xyz.py

Claw (point 5) position over time for all six legs, in one figure: x (right), y (forward),
z (up), each in mm from the leg's own base in the body frame, so no floor is involved.
  black          the fly (scaled to robot size)
  dashed         the plan x_IK (run D), the same for every servo setting
  blue/red/green real x' on ideal servos, as built, and the stiffest setting tested (48 / 150)
Grey = the fly's stance.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/report/figure_claw_xyz.py
Writes outputs/report_figures/Results-B6f_claw_xyz_all_legs.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_mappings as cm                                          # noqa: E402
import compare_ik as ci                                                # noqa: E402

OUT = os.path.join(PATHS.OUTPUTS, "report_figures", "Results-B6f_claw_xyz_all_legs.png")
WINDOW = (10.0, 18.0)
INK, MUTED, GRID, STANCE_C = "#1f2328", "#57606a", "#d0d7de", "#e6e6e6"
RUNS = [("perfect", "perfect", "#2a78d6", "real, ideal servos"),
        ("current", "current", "#d1495b", "real, servos as built"),
        ("stiff", dict(mx_kp=48.0, mx_d=0.41, xm_kp=150.0, xm_d=3.37), "#1baf7a", "real, stiffest tested (48 / 150)")]


def main():
    fly, fps = cm.fly_points()
    R1 = cm.retarget("cad", fly, fps)
    fk_all, lo, hi = ci.make_fk(R1["dofs"])
    q = np.load(os.path.join(PATHS.OUTPUTS, "compare_ik", "quickik2_claw3_dofs.npz"))["dof_values"]
    q = np.clip(savgol_filter(q, int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)
    R = dict(theta=q, dofs=R1["dofs"], x=R1["x"], x_ik=fk_all(q), scale=R1["scale"])
    S = {k: cm.simulate("cad", R, fps, servo=cfg) for k, cfg, _, _ in RUNS}

    t = S["perfect"]["t_plan"]
    m = (t >= WINDOW[0]) & (t <= WINDOW[1])
    fig, axes = plt.subplots(6, 3, figsize=(16, 17), sharex=True)
    for r, l in enumerate(cm.LEG_ORDER):
        down = cm.fly_stance(l)
        fly_c = (R["x"][l][:, 4] - R["x"][l][:, 0]) * 1000
        plan_c = (R["x_ik"][l][:, 4] - R["x_ik"][l][:, 0]) * 1000
        for c, axn in enumerate(("x, right", "y, forward", "z, up")):
            ax = axes[r, c]
            ax.fill_between(t[m], 0, 1, where=down[m], color=STANCE_C, lw=0, zorder=0, transform=ax.get_xaxis_transform())
            ax.plot(t[m], fly_c[m, c], color="k", lw=1.4, alpha=0.75, label="fly (scaled)")
            for k, _, col, lab in RUNS:
                xr = S[k]["xr"][l]
                real = cm.resample(S[k]["t"], xr[:, 4] - xr[:, 0], t[m])[:, c] * 1000
                ax.plot(t[m], real, color=col, lw=1.5, alpha=0.85, label=lab)
            ax.plot(t[m], plan_c[m, c], "--", color=INK, lw=1.1, label="plan x_IK (same in every run)")
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8.5)
            if r == 0:
                ax.set_title(f"claw {axn} (mm from the leg's base)", fontsize=10, color=INK)
            if c == 0:
                ax.set_ylabel(f"{l.upper()}\n(mm)", fontsize=10, color=INK)
    h, lab = axes[0, 0].get_legend_handles_labels()
    order = [0, 4, 1, 2, 3]
    fig.legend([h[k] for k in order], [lab[k] for k in order], fontsize=9, frameon=False, loc="upper left",
               ncol=5, bbox_to_anchor=(0.005, 0.975))
    for ax in axes[-1]:
        ax.set_xlabel("robot time (s); grey = fly's stance", fontsize=9, color=MUTED)
    fig.suptitle("Claw position, all legs: fly vs plan D vs the robot on three servo settings", fontsize=12,
                 x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(OUT, dpi=150, facecolor="white")
    print("wrote", OUT)

    # median distance from the fly's claw, per axis, whole clip
    print("\nmedian |error| vs fly, mm (x right / y forward / z up), whole clip")
    for l in cm.LEG_ORDER:
        fly_c = (R["x"][l][:, 4] - R["x"][l][:, 0]) * 1000
        plan_c = (R["x_ik"][l][:, 4] - R["x_ik"][l][:, 0]) * 1000
        line = f"  {l.upper()} plan " + " / ".join(f"{v:4.0f}" for v in np.median(np.abs(plan_c - fly_c), axis=0))
        for k, _, _, lab in RUNS:
            xr = S[k]["xr"][l]
            real = cm.resample(S[k]["t"], xr[:, 4] - xr[:, 0], t) * 1000
            line += f" | {k} " + " / ".join(f"{v:4.0f}" for v in np.median(np.abs(real - fly_c), axis=0))
        print(line)


if __name__ == "__main__":
    main()
