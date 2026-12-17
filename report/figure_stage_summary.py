"""
figure_stage_summary.py

All-legs summary for the three retargeting stages (Results B4 mapping, B5 IK, B6 servos):
the same seven numbers per leg for every option, read from each stage's summary.csv.
The per-leg time plots (points_lm.png, joints_lm.png) show one leg in detail; this
figure shows whether that leg is typical.

  M1  coxa-femur, knee and claw error vs the fly (mm). Coxa-femur and knee: the plan
      (x vs x_IK). Claw: the simulation (x vs x'), because the claw is what touches the floor.
  M3  leg plane tilt error vs the fly (deg), simulation
  M2  share of the fly's stance with the robot's foot down, and of the fly's swing with
      the robot's foot down (dragging)
  M4  joint error, plan vs simulation, mean over the leg's joints (deg)

USAGE (from flygym/):
    .venv/bin/python shirley-testing/report/figure_stage_summary.py
Writes outputs/report_figures/Results-B4c_mapping_all_legs.png,
       Results-B5_ik_all_legs.png, Results-B6e_stiffest_all_legs.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(PATHS.OUTPUTS, "report_figures")
INK, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # categorical, fixed order
LEGS = ["lf", "rf", "lm", "rm", "lh", "rh"]
JOINTS = ["ThC1", "ThC3", "CTr", "TrF", "FTi"]

PANELS = [  # (column or function, title, unit)
    ("ctr_x_vs_xIK_mm", "M1 coxa–femur point, plan vs fly", "error (mm)"),
    ("fti_x_vs_xIK_mm", "M1 knee, plan vs fly", "error (mm)"),
    ("claw_x_vs_xreal_mm", "M1 claw, simulation vs fly", "error (mm)"),
    ("plane_err_sim_deg", "M3 leg plane tilt, simulation vs fly", "deg"),
    ("foot_down_when_fly_down", "M2 foot down during the fly's stance", "% of stance"),
    ("foot_down_when_fly_up", "M2 foot down during the fly's swing (drag)", "% of swing"),
    ("joint_err", "M4 joint error, plan vs simulation (mean of joints)", "deg"),
]

STAGES = {
    "Results-B4c_mapping_all_legs.png": (
        "compare_mappings/summary.csv", {"AnimatLab": "AnimatLab points", "CAD": "CAD points"},
        "Keypoint mapping, all legs (QuickIK 1, body held still, ideal servos)"),
    "Results-B5_ik_all_legs.png": (
        "compare_ik/summary.csv",
        {"Our least squares (claw 3)": "A  our least squares, claw ×3",
         "QuickIK 1": "B, C  QuickIK 1 = QuickIK 2, all weights 1",
         "QuickIK 2, claw x3": "D  QuickIK 2, claw ×3 (chosen)"},
        "Inverse kinematics, all legs (CAD points, body held still, ideal servos)"),
    "Results-B6e_stiffest_all_legs.png": (
        "servo_stiff/summary.csv",
        {"Ideal servos": "ideal servos", "Servos as built": "servos as built",
         "Stiffest tested (48 / 150)": "stiffest tested (MX-28 48, XM540 150)"},
        "Servos, all legs: ideal, as built and the stiffest setting tested (plan D, torque limits on)"),
}


def value(df, col):
    if col == "joint_err":
        cols = [f"{j}_err_deg" for j in JOINTS]
        return df[cols].mean(axis=1, skipna=True)
    v = df[col]
    return v * 100 if col.startswith("foot_down") else v


def figure(name, csv, options, title):
    df = pd.read_csv(os.path.join(PATHS.OUTPUTS, csv))
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6))
    axes = axes.ravel()
    n = len(options)
    w = 0.8 / n
    x = np.arange(len(LEGS))
    for ax, (col, ttl, unit) in zip(axes, PANELS):
        for k, (key, label) in enumerate(options.items()):
            sub = df[df["points"] == key].set_index("leg").loc[LEGS]
            ax.bar(x + (k - (n - 1) / 2) * w, value(sub, col).values, w * 0.92, color=SERIES[k],
                   label=label, edgecolor="white", linewidth=0.6)
        ax.set_xticks(x, [l.upper() for l in LEGS])
        ax.set_title(ttl, fontsize=9.5, loc="left", color=INK)
        ax.set_ylabel(unit, color=MUTED, fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        if col.startswith("foot_down"):
            ax.set_ylim(0, 100)
    leg_ax = axes[-1]
    leg_ax.axis("off")
    h, l = axes[0].get_legend_handles_labels()
    leg_ax.legend(h, l, loc="center left", frameon=False, fontsize=9.5, title="option",
                  title_fontsize=9.5, alignment="left")
    fig.suptitle(title, fontsize=11.5, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, facecolor="white")
    print("wrote", path)


def main():
    for name, (csv, options, title) in STAGES.items():
        figure(name, csv, options, title)


if __name__ == "__main__":
    main()
