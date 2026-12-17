"""
figure_joint_grid.py

Compact joint summary for every leg, one figure per stage (B4 mapping, B5 IK, B6 servos):
rows = legs (LF..RH), columns = joints (ThC1, ThC3, CTr, TrF, FTi; mid and hind legs have only
CTr, TrF, FTi, so their ThC cells are blank). One row of panels per method:
  left   joint tracking: RMS of plan θ - real θ' over the whole clip (deg)
  right  peak torque the motion needs (99th percentile, the servo's own damping removed),
         as a share of the hardware limit (MX-28 2.5 N m, XM540 10.6 N m); > 1 = over the limit
Numbers come from each stage's summary.csv (written by cm.report), so the figure matches the
per-leg joints_<leg>.png time series. LM's time series stays the worked example in the text.

USAGE (from flygym/):
    python3 shirley-testing/report/figure_joint_grid.py
Writes outputs/report_figures/Results-B4d_joint_grid.png, Results-B5c_joint_grid.png,
Results-B6g_joint_grid.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(PATHS.OUTPUTS)
RF = os.path.join(O, "report_figures")
LEGS = ["lf", "rf", "lm", "rm", "lh", "rh"]
JOINTS = ["ThC1", "ThC3", "CTr", "TrF", "FTi"]
LIMIT = {"CTr": 10.6}
INK, MUTED, BLANK = "#1f2328", "#57606a", "#f3f4f6"
STAGES = [   # (file, title, folder, chosen method in summary.csv, show tracking?)
    ("Results-B4d_joint_grid.png", "B4, CAD points (chosen): torque per joint (QuickIK 1, ideal servos)",
     "compare_mappings", "CAD", False),
    ("Results-B5c_joint_grid.png", "B5, run D (chosen): torque per joint (CAD points, ideal servos)",
     "compare_ik", "QuickIK 2, claw x3", False),
    ("Results-B6g_joint_grid.png", "B6, stiffest setting tested (MX-28 48, XM540 150): joints of every leg, plan D",
     "servo_stiff", "Stiffest tested (48 / 150)", True),
]


def grid(rows, key):
    out = np.full((len(LEGS), len(JOINTS)), np.nan)
    for i, l in enumerate(LEGS):
        r = rows[l]
        for j, jn in enumerate(JOINTS):
            v = r.get(f"{jn}_{key}", "")
            if v != "":
                out[i, j] = float(v) / (LIMIT.get(jn, 2.5) if key == "peak_torque_Nm" else 1.0)
    return out


def panel(ax, A, cmap, vmax, fmt, over=None):
    ax.imshow(np.where(np.isnan(A), np.nan, A), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            v = A[i, j]
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=BLANK, lw=0))
                continue
            dark = v / vmax > 0.55
            bold = over is not None and v > over
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=9,
                    color="white" if dark else INK, fontweight="bold" if bold else "normal")
    ax.set_xticks(range(len(JOINTS)), JOINTS, fontsize=9, color=INK)
    ax.set_yticks(range(len(LEGS)), [l.upper() for l in LEGS], fontsize=9, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(JOINTS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(LEGS)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)


def main():
    for name, title, folder, method, show_track in STAGES:
        rows = {}
        for r in csv.DictReader(open(os.path.join(O, folder, "summary.csv"))):
            rows.setdefault(r["points"], {})[r["leg"]] = r
        torque = grid(rows[method], "peak_torque_Nm")
        ncol = 2 if show_track else 1
        fig, axes = plt.subplots(1, ncol, figsize=(5.4 * ncol, 3.9), squeeze=False)
        if show_track:
            track = grid(rows[method], "err_deg")
            panel(axes[0, 0], track, "Blues", max(5.0, np.nanmax(track)), lambda v: f"{v:.1f}")
            axes[0, 0].set_title("joint tracking, RMS plan − real (deg)", fontsize=10, color=INK)
        panel(axes[0, -1], torque, "Oranges", max(1.5, np.nanmax(torque)), lambda v: f"{v:.2f}", over=1.0)
        axes[0, -1].set_title("peak torque needed ÷ hardware limit (bold: over)", fontsize=10, color=INK)
        fig.suptitle(title, fontsize=11, x=0.01, ha="left", color=INK)
        note = "Blank: no such joint (mid and hind legs have no ThC). Torque: 99th percentile of what the motion needs."
        if not show_track:
            note = ("Blank: no such joint (mid and hind legs have no ThC). Torque: 99th percentile.\n"
                    "Tracking not shown: ideal servos follow the plan within 0.6°.")
        fig.text(0.01, 0.005, note, fontsize=7.5, color=MUTED, ha="left")
        fig.tight_layout(rect=(0, 0.04 if show_track else 0.08, 1, 0.93))
        path = os.path.join(RF, name)
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
