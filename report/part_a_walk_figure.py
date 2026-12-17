"""
part_a_walk_figure.py

Results A1 figure: the BRDF-Solver's designed gait (uniform floor) walked by the model with the
servos as built (torque limits on), shown for one hind leg in the same layout as the Part B
servo figure (Results-B5a):
  - plan angle theta vs real angle theta' for CTr, TrF, FTi
  - servo torque against its limit, with the time at the limit shaded
  - foot path in the body frame, side view: plan x vs real x'
Walk sequence as walk_test.py: settle 3 s in the rest pose, blend 1 s to the gait, then 5 cycles.
Also prints per-joint tracking error and time at the limit for every leg.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/report/part_a_walk_figure.py [--leg LH]
    .venv/bin/python shirley-testing/report/part_a_walk_figure.py --all-legs
Writes outputs/report_figures/Results-A1b_designed_gait_walk_<leg>.png (the report uses LH);
with --all-legs, one figure per leg (all six) into outputs/report_figures/not_in_report/ instead.
The front legs have five joints (ThC1, ThC3, CTr, TrF, FTi), so their figure has five rows.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from standing_test import load_standing, foot_geoms                    # noqa: E402
from gait_playback import load_gait, target_at                         # noqa: E402
from gait_versions import gait_angles_dir                              # noqa: E402

SETTLE_S, BLEND_S, CYCLES = 3.0, 1.0, 5
PLAN_C, REAL_C, LIMIT_C, INK, GRID = "#6e7781", "#2a6fb6", "#c0392b", "#1f2328", "#d0d7de"
OUTDIR = os.path.join(PATHS.OUTPUTS, "report_figures")


def run(gait="uniform"):
    model, data, rest = load_standing(gait)
    feet = foot_geoms(model)
    dt, period, targets, _, names = load_gait(model, gait_angles_dir(gait))
    act = np.array([model.actuator(n).id for n in names])
    qadr = np.array([model.joint(n).qposadr[0] for n in names])
    rest_vec = np.array([rest[n] for n in names])
    lim = model.actuator_forcerange[act, 1].copy()
    torso = model.body("torso").id
    plan_d = mujoco.MjData(model)                     # plan pose, torso at the origin

    def command(t):
        if t < SETTLE_S:
            return rest_vec
        if t < SETTLE_S + BLEND_S:
            w = (t - SETTLE_S) / BLEND_S
            return (1 - w) * rest_vec + w * targets[0]
        return target_at(t - SETTLE_S - BLEND_S, dt, targets)

    t_walk = SETTLE_S + BLEND_S
    t_end = t_walk + CYCLES * period
    rec = {k: [] for k in ("t", "plan", "real", "torque", "foot_plan", "foot_real")}
    every = max(1, int(round(0.005 / model.opt.timestep)))           # record at 200 Hz
    k = 0
    while data.time < t_end:
        cmd = command(data.time)
        data.ctrl[act] = cmd
        mujoco.mj_step(model, data)
        k += 1
        if data.time < t_walk or k % every:
            continue
        R, p = data.xmat[torso].reshape(3, 3), data.xpos[torso]
        plan_d.qpos[:] = data.qpos
        plan_d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        plan_d.qpos[qadr] = cmd
        mujoco.mj_kinematics(model, plan_d)
        Rp, pp = plan_d.xmat[torso].reshape(3, 3), plan_d.xpos[torso]
        rec["t"].append(data.time - t_walk)
        rec["plan"].append(cmd.copy())
        rec["real"].append(data.qpos[qadr].copy())
        rec["torque"].append(data.actuator_force[act].copy())
        rec["foot_real"].append([R.T @ (data.geom_xpos[g] - p) for g in feet.values()])
        rec["foot_plan"].append([Rp.T @ (plan_d.geom_xpos[g] - pp) for g in feet.values()])
    out = {k: np.array(v) for k, v in rec.items()}
    out.update(names=names, lim=lim, period=period, legs=list(feet))
    return out


def summary(S):
    err = np.degrees(np.abs(S["real"] - S["plan"]))
    at = np.mean(np.abs(S["torque"]) >= 0.98 * S["lim"], axis=0)
    print(f"tracking error: mean {err.mean():.1f} deg, 95th pct {np.percentile(err, 95):.1f} deg")
    print("per joint: mean / 95th pct error (deg), time at limit, peak torque / limit")
    for i, n in enumerate(S["names"]):
        print(f"  {n:12s} {err[:, i].mean():5.1f} / {np.percentile(err[:, i], 95):5.1f}   {at[i]:5.0%}   "
              f"{np.percentile(np.abs(S['torque'][:, i]), 99) / S['lim'][i]:5.0%}")
    fe = np.linalg.norm(S["foot_real"] - S["foot_plan"], axis=2) * 1000
    print("foot error, body frame (mm), median / 95th pct:",
          "  ".join(f"{l} {np.median(fe[:, j]):.0f}/{np.percentile(fe[:, j], 95):.0f}" for j, l in enumerate(S["legs"])))


SUFFIX = {"LH": "hind1", "RH": "hind2", "LM": "mid1", "RM": "mid2", "LF": "frontL", "RF": "frontR"}


def figure(S, leg, outdir=OUTDIR):
    suffix = SUFFIX[leg]
    joints = ["ThC1", "ThC3", "CTr", "TrF", "FTi"] if leg.endswith("F") else ["CTr", "TrF", "FTi"]
    rows = len(joints)
    idx = [S["names"].index(f"{j}_{suffix}") for j in joints]
    t = S["t"]
    keep = t >= t[-1] - 2 * S["period"]                    # last two cycles
    tt = t[keep] - t[keep][0]
    err = np.degrees(np.abs(S["real"] - S["plan"]))
    at = np.abs(S["torque"]) >= 0.98 * S["lim"]
    fig = plt.figure(figsize=(14, 2.8 * rows))
    gs = fig.add_gridspec(rows, 3, width_ratios=[1.25, 1.25, 1], hspace=0.62, wspace=0.3)
    for r, (j, i) in enumerate(zip(joints, idx)):
        ax = fig.add_subplot(gs[r, 0])
        ax.plot(tt, np.degrees(S["plan"][keep, i]), "--", color=PLAN_C, lw=1.8, label="plan θ")
        ax.plot(tt, np.degrees(S["real"][keep, i]), color=REAL_C, lw=2, label="real θ′")
        ax.set_ylabel(f"{j} (deg)", color=INK)
        ax.set_title(f"{j} angle\nerror mean {err[:, i].mean():.1f}°, 95th pct {np.percentile(err[:, i], 95):.1f}°",
                     fontsize=9.5, loc="left", color=INK)
        if r == 0:
            ax.legend(fontsize=8.5, loc="upper right", frameon=False)
        if r == rows - 1:
            ax.set_xlabel("time (s), last two cycles")
        ax2 = fig.add_subplot(gs[r, 1])
        tq = S["torque"][keep, i]
        ax2.plot(tt, tq, color=REAL_C, lw=1.6)
        for s in (1, -1):
            ax2.axhline(s * S["lim"][i], color=LIMIT_C, ls=":", lw=1.3)
        ax2.fill_between(tt, -S["lim"][i], S["lim"][i], where=at[keep, i], color=LIMIT_C, alpha=0.15, lw=0)
        servo = "XM540" if j == "CTr" else "MX-28"
        ax2.set_title(f"{j} torque, {servo} (limit ±{S['lim'][i]:g} N·m)\nat the limit {at[:, i].mean():.0%} of the time",
                      fontsize=9.5, loc="left", color=INK)
        ax2.set_ylabel("N·m")
        if r == rows - 1:
            ax2.set_xlabel("time (s), last two cycles")
        for a in (ax, ax2):
            a.grid(color=GRID, lw=0.6)
            a.spines[["top", "right"]].set_visible(False)
    ax3 = fig.add_subplot(gs[:, 2])
    j = S["legs"].index(leg)
    fp, fr = S["foot_plan"][keep, j] * 1000, S["foot_real"][keep, j] * 1000
    z0 = fp[:, 2].min()                                  # 0 = the plan's stance level
    fp[:, 2] -= z0
    fr[:, 2] -= z0
    ax3.plot(fp[:, 1], fp[:, 2], "--", color=PLAN_C, lw=1.8, label="plan x")
    ax3.plot(fr[:, 1], fr[:, 2], color=REAL_C, lw=2, label="real x′")
    fe = np.linalg.norm(S["foot_real"][:, j] - S["foot_plan"][:, j], axis=1) * 1000
    ax3.set_title(f"{leg} foot, side view in the body frame\nerror median {np.median(fe):.0f} mm, "
                  f"95th pct {np.percentile(fe, 95):.0f} mm", fontsize=9.5, loc="left", color=INK)
    ax3.set_xlabel("forward from the torso (mm)"); ax3.set_ylabel("height (mm), 0 = planned stance level")
    ax3.set_aspect("equal", adjustable="box")
    ax3.legend(fontsize=8.5, frameon=False)
    ax3.grid(color=GRID, lw=0.6)
    ax3.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Designed gait walked by the model, servos as built, torque limits on: {leg} leg, plan vs real",
                 fontsize=11.5, x=0.02, ha="left", color=INK)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"Results-A1b_designed_gait_walk_{leg}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", default="LH", choices=list(SUFFIX))
    ap.add_argument("--all-legs", action="store_true", help="every leg, into report_figures/not_in_report/")
    args = ap.parse_args()
    S = run()
    summary(S)
    if args.all_legs:
        for leg in SUFFIX:
            figure(S, leg, os.path.join(OUTDIR, "not_in_report"))
    else:
        figure(S, args.leg)


if __name__ == "__main__":
    main()
