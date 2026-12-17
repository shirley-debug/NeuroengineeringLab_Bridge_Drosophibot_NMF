"""
figure_servo_joints.py

Results B6 figure, left mid leg: the chosen plan (run D) played on ideal servos and on the servos
as built (torque limits on). Both runs play the same plan, so it is drawn once.
  left   joint angle: plan θ (dashed), real θ′ with ideal servos, real θ′ with the servos as built
  right  torque the motion needs (servo's own damping removed), both runs; red dotted = hardware limit
Grey = the fly's stance.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/report/figure_servo_joints.py [--stiff]
Writes outputs/report_figures/Results-B6a_servos_joints_LM.png
(--stiff: also the stiffest setting tested, Results-B6d_stiffest_joints_LM.png)
(--all-legs: the stiffest setting for every leg, report_figures/not_in_report/Results-B6d_stiffest_joints_<leg>.png;
 report_figures.py copies the rh one under the report's name)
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

OUT = os.path.join(PATHS.OUTPUTS, "report_figures", "Results-B6a_servos_joints_LM.png")
LEG = "lm"
WINDOW = (10.0, 18.0)
INK, MUTED, GRID, STANCE_C = "#1f2328", "#57606a", "#d0d7de", "#e6e6e6"
PLAN_C, IDEAL_C, BUILT_C, LIMIT_C = "#1f2328", "#2a78d6", "#d1495b", "#c0392b"
STIFF_C = "#1baf7a"


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stiff", action="store_true", help="add the stiffest setting tested (MX-28 48, XM540 150)")
    ap.add_argument("--all-legs", action="store_true", help="every leg (implies --stiff), into report_figures/not_in_report/ (the report uses rh)")
    a = ap.parse_args()
    all_legs = a.all_legs
    stiff = a.stiff or all_legs
    out = OUT.replace("Results-B6a_servos_joints_LM", "Results-B6d_stiffest_joints_LM") if stiff else OUT
    fly, fps = cm.fly_points()
    R1 = cm.retarget("cad", fly, fps)
    fk_all, lo, hi = ci.make_fk(R1["dofs"])
    q = np.load(os.path.join(PATHS.OUTPUTS, "compare_ik", "quickik2_claw3_dofs.npz"))["dof_values"]
    q = np.clip(savgol_filter(q, int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)
    R = dict(theta=q, dofs=R1["dofs"], x=R1["x"], x_ik=fk_all(q), scale=R1["scale"])
    runs = [("perfect", "perfect", IDEAL_C, "real θ′, ideal servos"), ("current", "current", BUILT_C, "real θ′, servos as built")]
    if stiff:
        runs.append(("stiff", dict(mx_kp=48.0, mx_d=0.41, xm_kp=150.0, xm_d=3.37), STIFF_C,
                     "real θ′, stiffest tested (48 / 150)"))
    S = {k: cm.simulate("cad", R, fps, servo=cfg) for k, cfg, _, _ in runs}
    if all_legs:
        d6 = os.path.join(os.path.dirname(OUT), "not_in_report")
        os.makedirs(d6, exist_ok=True)
        for leg in cm.LEG_ORDER:
            plot_leg(leg, S, R1, runs, stiff, os.path.join(d6, f"Results-B6d_stiffest_joints_{leg}.png"))
    else:
        plot_leg(LEG, S, R1, runs, stiff, out)


def plot_leg(LEG, S, R1, runs, stiff, out):
    t = S["perfect"]["t"]
    m = (t >= WINDOW[0]) & (t <= WINDOW[1])
    fd = cm.resample(S["perfect"]["t_plan"], cm.fly_stance(LEG), t).astype(bool)
    dofs = cm.leg_dofs(S["perfect"]["dofs"], LEG)
    fig, axes = plt.subplots(len(dofs), 2, figsize=(15, 2.5 * len(dofs) + 0.8), sharex=True, squeeze=False)
    for r, d in enumerate(dofs):
        a1, a2 = axes[r]
        for ax in (a1, a2):
            ax.fill_between(t[m], 0, 1, where=fd[m], color=STANCE_C, lw=0, zorder=0, transform=ax.get_xaxis_transform())
            style(ax)
        for k, _, c, lab in runs:
            Sk = S[k]
            mk = (Sk["t"] >= WINDOW[0]) & (Sk["t"] <= WINDOW[1])
            i = Sk["dofs"].index(d)
            a1.plot(Sk["t"][mk], np.degrees(Sk["real"][mk, i]), color=c, lw=2.2 if k == "perfect" else 1.8, label=lab)
            a2.plot(Sk["t"][mk], Sk["load"][mk, i], color=c, lw=1.1, label=lab.replace("real θ′, ", ""))
        i = S["perfect"]["dofs"].index(d)
        a1.plot(t[m], np.degrees(S["perfect"]["plan"][m, i]), "--", color=PLAN_C, lw=1.3, label="plan θ (same in every run)")
        lim = cm.limit_of(d)
        for v in (lim, -lim):
            a2.axhline(v, color=LIMIT_C, ls=":", lw=1.2)
        a1.set_ylabel(f"{d.split('_')[0]} (deg)", fontsize=9.5, color=INK)
        a2.set_ylabel("torque (N·m)", fontsize=9.5, color=INK)
    axes[0, 0].set_title("joint angle", fontsize=10, color=INK)
    axes[0, 1].set_title("torque the motion needs (servo's own damping removed); red: hardware limit", fontsize=10, color=INK)
    h, lab = axes[0, 0].get_legend_handles_labels()
    order = [len(runs)] + list(range(len(runs)))
    fig.legend([h[k] for k in order], [lab[k] for k in order], fontsize=9, frameon=False, loc="upper left",
               ncol=len(order), bbox_to_anchor=(0.005, 0.965))
    for ax in axes[-1]:
        ax.set_xlabel("robot time (s); grey = fly's stance", fontsize=9, color=MUTED)
    fig.suptitle(f"{LEG.upper()}: joints, plan D on ideal servos, as built and the stiffest setting tested (torque limits on)"
                 if stiff else f"{LEG.upper()}: joints, plan D on ideal servos vs the servos as built (torque limits on)",
                 fontsize=12, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
