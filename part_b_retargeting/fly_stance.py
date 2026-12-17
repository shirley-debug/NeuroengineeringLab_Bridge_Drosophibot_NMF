"""
fly_stance.py   (run first: every other script reads the stance it writes)

The fly's stance, used for every grey band and every contact number. The recording has no contact
data, so stance comes from NeuroMechFly replaying the same clip at its own size, weight, gain and
adhesion (tutorial 2, build_model(150, 1e-4)), the way the NeuroMechFly team reads it: the ground
reaction force on all of a leg's tarsal segments, smoothed (Gaussian, sigma SMOOTH_MS), down above
ON_FRAC of the fly's weight and up again below OFF_FRAC (two thresholds, so it does not flicker),
and stance or swing pieces shorter than MIN_MS removed. A recording frame is stance when most of
its physics steps are.

Also reads the robot's stance the same way (its own ground force and weight, filter times scaled
to its slower walk), for plan D on the stiffest servo setting tested, and compares the two.

Writes outputs/stance_check/nmf_stance.npz (the fly's stance per leg, one value per recording frame).
Once plan D exists (compare_ik.py), also stance_check.csv and stance_fly_vs_robot_force.png (Appendix):
so run it first, and once more after B5.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_b_retargeting/fly_stance.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PATHS.FLYGYM, "scripts"))
import compare_mappings as cm                                          # noqa: E402

OUT = os.path.join(PATHS.OUTPUTS, "stance_check")
DT = 1e-4
INK, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
RULE_C, SIM_C, FORCE_C = "#9a9a9a", "#2a78d6", "#e8710a"
ROBOT_SERVO = dict(mx_kp=48.0, mx_d=0.41, xm_kp=150.0, xm_d=3.37)     # stiffest tested (B6)
from compare_mappings import SMOOTH_MS, ON_FRAC, OFF_FRAC, MIN_MS   # noqa: E402  (the shared filter settings)


from compare_mappings import hysteresis, drop_short, filtered_stance   # noqa: E402,F401  (the shared filter)


def robot_stance(fly, fps, n_frames):
    """The robot playing plan D (stiffest servo setting tested, torque limits on): each foot's
    ground force, filtered the same way, in fly time."""
    from scipy.signal import savgol_filter
    import compare_ik as ci
    R1 = cm.retarget("cad", fly, fps)
    fk_all, lo, hi = ci.make_fk(R1["dofs"])
    q = np.load(os.path.join(PATHS.OUTPUTS, "compare_ik", "quickik2_claw3_dofs.npz"))["dof_values"]
    q = np.clip(savgol_filter(q, int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)
    R = dict(theta=q, dofs=R1["dofs"], x=R1["x"], x_ik=fk_all(q), scale=R1["scale"])
    S = cm.simulate("cad", R, fps, servo=ROBOT_SERVO)
    slow = cm.ROBOT_STEP_S / cm.FLY_STEP_S
    frame = np.minimum((S["t"] / slow * fps).astype(int), n_frames - 1)
    out = {}
    for k, l in enumerate(cm.LEG_ORDER):
        st = filtered_stance(S["grf"][:, k], cm.SAMPLE_S, S["weight_N"], slow)
        out[l] = np.bincount(frame, weights=st, minlength=n_frames) / np.maximum(np.bincount(frame, minlength=n_frames), 1) > 0.5
    return out


def sim_contact(n_frames, fps, adhesion=True):
    import mujoco
    from scipy.ndimage import gaussian_filter1d
    from replay_behavior_cpu import build_model
    from flygym_demo.spotlight_data import MotionSnippet
    fly, sim, _, at = build_model(150.0, DT)
    m = sim.mj_model
    ground = m.geom("ground_plane").id
    feet = {m.geom(f"{fly.name}/{l}_tarsus5").id: l for l in cm.LEGS}
    tarsi = {m.geom(f"{fly.name}/{l}_tarsus{k}").id: l for l in cm.LEGS for k in range(1, 6)}
    li = {l: i for i, l in enumerate(cm.LEGS)}
    target = MotionSnippet().get_joint_angles(output_timestep=DT, output_dof_order=fly.get_actuated_jointdofs_order(at))
    sim.reset()
    sim.set_leg_adhesion_states(fly.name, np.full(6, adhesion))
    sim.warmup()
    down = {l: np.zeros(n_frames, bool) for l in cm.LEGS}
    grf = np.zeros((target.shape[0], 6))
    f6 = np.zeros(6)
    frame_of = np.minimum((np.arange(target.shape[0]) * DT * fps).astype(int), n_frames - 1)
    for k in range(target.shape[0]):
        sim.set_actuator_inputs(fly.name, at, target[k])
        sim.step()
        fr = min(int(k * DT * fps), n_frames - 1)
        d = sim.mj_data
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if g1 == ground and g2 in feet:
                down[feet[g2]][fr] = True
            elif g2 == ground and g1 in feet:
                down[feet[g1]][fr] = True
            other = g2 if g1 == ground else g1 if g2 == ground else None
            if other in tarsi:
                mujoco.mj_contactForce(m, d, i, f6)
                grf[k, li[tarsi[other]]] += abs(f6[0])
    # the fly's weight in the same units as the contact force: total mass x |gravity|
    mass = sum(float(m.body_mass[b]) for b in range(m.nbody) if m.body(b).name.startswith(fly.name + "/"))
    weight = mass * float(np.linalg.norm(m.opt.gravity))
    sm = gaussian_filter1d(grf, SMOOTH_MS * 1e-3 / DT, axis=0)
    force = {}
    for l in cm.LEGS:
        st = filtered_stance(grf[:, li[l]], DT, weight)
        force[l] = np.bincount(frame_of, weights=st, minlength=n_frames) / np.bincount(frame_of, minlength=n_frames) > 0.5
    print(f"fly weight {weight:.3g} (model units); mean smoothed force per leg while down, share of weight: " +
          " ".join(f"{l.upper()} {np.median(sm[:, li[l]][sm[:, li[l]] > ON_FRAC * weight]) / weight:.2f}" for l in cm.LEG_ORDER))
    return down, force


def main():
    os.makedirs(OUT, exist_ok=True)
    fly, fps = cm.fly_points()
    n = len(fly["lf"])
    _, force = sim_contact(n, fps)
    np.savez(cm.NMF_STANCE, **{l: force[l] for l in cm.LEGS})
    print("wrote", cm.NMF_STANCE)
    # check: is it adhesion that keeps the hind feet down? the same replay with adhesion off
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        _, no_adh = sim_contact(n, fps, adhesion=False)
    print("share of the clip each foot is down, adhesion on / off: " + "  ".join(
        f"{l.upper()} {force[l].mean():.0%}/{no_adh[l].mean():.0%}" for l in cm.LEG_ORDER))
    plan_d = os.path.join(PATHS.OUTPUTS, "compare_ik", "quickik2_claw3_dofs.npz")
    if not os.path.exists(plan_d):
        print("plan D not made yet (compare_ik.py): fly-vs-robot comparison skipped; rerun this script after B5")
        return

    # figure: per leg, the fly's claw (forward) and the stance of both bodies by filtered ground force
    rob = robot_stance(fly, fps, n)
    rows = []
    t = np.arange(n) / fps
    fig, axes = plt.subplots(6, 1, figsize=(14, 13), sharex=True)
    print("NeuroMechFly vs robot stance (filtered ground force), agreement / down share fly, robot:")
    for ax, l in zip(axes, cm.LEG_ORDER):
        y = (fly[l][:, 4, 1] - fly[l][:, 0, 1]) * 1e3
        lo_, hi_ = y.min(), y.max()
        span = hi_ - lo_
        ax.plot(t, y, color=INK, lw=1.2, label="fly's claw, forward (recording; for reference)")
        for k, (mask, col, lab) in enumerate(((force[l], FORCE_C, "NeuroMechFly fly: stance by ground force"),
                                              (rob[l], SIM_C, "robot (plan D, stiffest servos): stance by ground force"))):
            base = lo_ - span * (0.18 + 0.16 * k)
            ax.fill_between(t, base, base + span * 0.12, where=mask, color=col, lw=0, step="mid", label=lab)
        ax.set_ylim(lo_ - span * 0.52, hi_ + span * 0.05)
        ax.set_ylabel(f"{l.upper()}\nclaw forward\n(mm, fly size)", fontsize=9, color=INK)
        agree = np.mean(force[l] == rob[l])
        print(f"  {l.upper()} {agree:.0%} / {force[l].mean():.0%}, {rob[l].mean():.0%}")
        rows.append(dict(leg=l.upper(), fly_down_share=force[l].mean(), robot_down_share=rob[l].mean(), agree=agree))
        ax.set_title(f"{l.upper()}: robot and fly agree {agree:.0%} of the time; down {force[l].mean():.0%} (fly), "
                     f"{rob[l].mean():.0%} (robot)", fontsize=9.5, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=9, frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0.005, 0.962))
    axes[-1].set_xlabel("fly time (s); robot slowed x22 and shown on the fly's time", fontsize=9, color=MUTED)
    fig.suptitle("Stance by ground force (smoothed, thresholded): NeuroMechFly fly vs robot, same clip",
                 fontsize=12, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    with open(os.path.join(OUT, "stance_check.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    path = os.path.join(OUT, "stance_fly_vs_robot_force.png")
    fig.savefig(path, dpi=150, facecolor="white")
    print("wrote", path)


if __name__ == "__main__":
    main()
