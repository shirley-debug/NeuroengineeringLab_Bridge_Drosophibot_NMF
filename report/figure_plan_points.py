"""
figure_plan_points.py

Claw of every leg (x, y, z from the leg's base), fly vs plan, for the planning stages:

  Results-B4a_mapping_claw_all_legs.png   B4: AnimatLab vs CAD points (QuickIK 1, body held still)
  Results-B5_ik_claw_all_legs.png         B5: runs A, B = C, D and E (CAD points)

Plan only: with ideal servos the robot follows the plan within 0.6 deg. Grey = the fly's stance.
Needs compare_ik.py and test_floor_quickik2.py to have run.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/report/figure_plan_points.py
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
from build_body_plan import POINTS                                     # noqa: E402

OUT = os.path.join(PATHS.OUTPUTS, "report_figures")
WINDOW = (10.0, 18.0)
INK, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
FLY_C = "#1f2328"
STANCE_C, CONTACT_C = "#e6e6e6", "#d6e6f9"
PT = {"ctr": "2  coxa–femur", "fti": "3  knee (femur–tibia)", "titar": "4  tibia–tarsus", "tip": "5  claw"}
AX = {"x": "sideways (right +)", "y": "forward", "z": "up"}


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def shade(ax, t, mask, color):
    ax.fill_between(t, 0, 1, where=mask, color=color, lw=0, zorder=0, transform=ax.get_xaxis_transform())


def claw_figure(x, plans, t, title, name, note):
    """All six legs, claw (point 5) x, y, z from the leg's base: fly target vs each plan.
    x: fly target {leg: (n,5,3)}; plans: {label: (x_ik {leg: (n,5,3)}, colour)}."""
    m = (t >= WINDOW[0]) & (t <= WINDOW[1])
    claw = lambda P: (P[:, 4] - P[:, 0]) * 1000
    fig, axes = plt.subplots(6, 3, figsize=(16, 17), sharex=True)
    for r, l in enumerate(cm.LEG_ORDER):
        down = cm.fly_stance(l)
        for ci, axn in enumerate("xyz"):
            ax = axes[r, ci]
            shade(ax, t[m], down[m], STANCE_C)
            ax.plot(t[m], claw(x[l])[m, ci], color=FLY_C, lw=1.4, alpha=0.75, label="fly (scaled)")
            for label, (xik, c) in plans.items():
                ax.plot(t[m], claw(xik[l])[m, ci], "-", color=c, lw=1.5, alpha=0.85, label=f"plan, {label}")
            style(ax)
            if r == 0:
                ax.set_title(f"claw {AX[axn]} (mm from the leg's base)", fontsize=10, color=INK)
            if ci == 0:
                ax.set_ylabel(f"{l.upper()}\n(mm)", fontsize=10, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("robot time (s); grey = fly's stance", fontsize=9, color=MUTED)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=9, frameon=False, loc="upper left", ncol=len(lab), bbox_to_anchor=(0.005, 0.975))
    fig.suptitle(title, fontsize=12, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.004, note, fontsize=9, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.012, 1, 0.965))
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", path)
    print(f"  median |claw error| vs fly, mm (x / y / z), whole clip:")
    for label, (xik, _) in plans.items():
        e = np.array([np.median(np.abs(claw(xik[l]) - claw(x[l])), axis=0) for l in cm.LEG_ORDER])
        print(f"    {label:38s} " + "  ".join(f"{l.upper()} {a:3.0f}/{b:3.0f}/{c:3.0f}" for l, (a, b, c) in zip(cm.LEG_ORDER, e)))


def main():
    fly, fps = cm.fly_points()
    R = {s: cm.retarget(s, fly, fps) for s in ("animatlab", "cad")}
    t_plan = np.arange(len(R["cad"]["theta"])) / fps * cm.ROBOT_STEP_S / cm.FLY_STEP_S
    x = R["cad"]["x"]

    # B5: IK runs
    dofs = R["cad"]["dofs"]
    fk_all, lo, hi = ci.make_fk(dofs)
    qD = np.load(os.path.join(PATHS.OUTPUTS, "compare_ik", "quickik2_claw3_dofs.npz"))["dof_values"]
    qD = np.clip(savgol_filter(qD, int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)
    qA = ci.load_gait("fly_lsq_own", dofs)
    # B4 and B5: the claw, all six legs (plan only: with ideal servos the robot lies on the plan)
    claw_figure(x, {"AnimatLab points": (R["animatlab"]["x_ik"], "#2a78d6"),
                    "CAD points": (R["cad"]["x_ik"], "#e8710a")}, t_plan,
                "Keypoint mapping, claw of every leg: fly vs plan (QuickIK 1, body held still)",
                "Results-B4a_mapping_claw_all_legs.png",
                "Plan = where the robot's claw is when its joints sit exactly at the IK's angles (ideal servos follow it).")
    load = lambda f: np.clip(savgol_filter(np.load(os.path.join(PATHS.OUTPUTS, "compare_ik", f))["dof_values"],
                                           int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)
    claw_figure(x, {"A  our least squares, claw ×3": (fk_all(qA), "#2a78d6"),
                    "B, C  QuickIK 1 = QuickIK 2": (R["cad"]["x_ik"], "#eb6834"),
                    "D  QuickIK 2, claw ×3 (chosen)": (fk_all(qD), "#1baf7a"),
                    "E  D + claw target on the floor in stance": (fk_all(load("quickik2_claw3_floortarget30_dofs.npz")), "#8a8a8a")}, t_plan,
                "Inverse kinematics, claw of every leg: fly vs plan (CAD points)",
                "Results-B5_ik_claw_all_legs.png",
                "Plan = where the robot's claw is when its joints sit exactly at the IK's angles (ideal servos follow it).")


if __name__ == "__main__":
    main()
