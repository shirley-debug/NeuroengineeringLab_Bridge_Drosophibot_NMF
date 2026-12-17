"""
compare_solver_vs_fly.py

Compares the BRDF-Solver's designed robot gait (uniform floor) with
the real fly's walking (NeuroMechFly Spotlight recording, fwdkin_egoxyz), foot
by foot. No physics: the robot's claw is placed by forward kinematics of the
gait's joint angles; the fly's claw is the tracked point.

Both are put in the same frame and size:
  - robot axes (x right, y forward, z up), body held still
  - fly scaled up by the mid lower-leg ratio (as retarget_fly_recording.py)
  - origin = the middle of the two mid-leg body-coxa points on each body
  - fly time stretched so one fly step (0.091 s) takes the robot's 2.02 s

Stance vs swing: for the fly, NeuroMechFly's ground reaction force on the same clip
(filtered, see fly_stance.py); for the designed gait, the solver's own contact
(its claw on its floor). Each leg's floor = its median claw
height in stance; lift = highest swing point above that.

Per leg, per step (median over the fly's steps):
  step length   forward travel of the claw during stance (front - back end)
  AEP / PEP     forward position where stance starts / ends
  width         sideways distance of the foot from the body midline in stance
  lift          highest claw point in swing above the floor
  duty factor   share of the cycle in stance
  height        body (origin) above the floor

Outputs: outputs/solver_vs_fly/foot_paths.png, summary.csv.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_a_model/compare_solver_vs_fly.py
    .venv/bin/python shirley-testing/part_a_model/compare_solver_vs_fly.py --gait per_leg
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
from retarget_explore import FLY_TO_ROBOT, LEGS           # noqa: E402
from keypoints_cad import robot_keypoints, SCALE as FLY_SCALE   # noqa: E402
from gait_versions import gait_angles_dir                  # noqa: E402
from flygym_demo.spotlight_data import MotionSnippet       # noqa: E402
import compare_mappings as cm                              # noqa: E402

SOLVER_TOL_MM = 3.0     # our claw point is not exactly the solver foot point: it moves up to 2.5 mm in stance

OUT = os.path.join(PATHS.OUTPUTS, "solver_vs_fly")
MODEL_XML = os.path.join(PATHS.PART_A, "full_fly_physics.xml")
POINTS = ["thc", "ctr", "fti", "titar", "tip"]
COLS = {"f": ["ThC1", "ThC3", "CTr", "TrF", "FTi", "TiTar"], "m": ["ThC", "CTr", "TrF", "FTi", "TiTar"]}
FLY_STEP_S, ROBOT_STEP_S = 0.091, 2.02
LEG_ORDER = ["lf", "rf", "lm", "rm", "lh", "rh"]


def robot_gait(gait):
    """{leg: (n, 5, 3) mm} points over one cycle, time (s), body frame."""
    m = mujoco.MjModel.from_xml_path(MODEL_XML)
    d = mujoco.MjData(m)
    rk = {l: robot_keypoints(m, d, sl, sf) for l, (sl, sf) in LEGS.items()}
    A = {l: np.loadtxt(os.path.join(gait_angles_dir(gait), f"{sl}.csv"), delimiter=",")
         for l, (sl, sf) in LEGS.items()}
    t = A["lf"][:, 0]
    out = {l: np.zeros((len(t), 5, 3)) for l in LEGS}
    for k in range(len(t)):
        d.qpos[:] = 0
        for l, (sl, sf) in LEGS.items():
            for jt, v in zip(COLS["f" if l[1] == "f" else "m"], A[l][k, 1:]):
                if jt not in ("ThC", "TiTar"):
                    d.qpos[m.joint(f"{jt}_{sf}").qposadr[0]] = v
        mujoco.mj_kinematics(m, d)
        for l in LEGS:
            out[l][k] = [d.xmat[b].reshape(3, 3) @ p + d.xpos[b] for b, p in (rk[l][q] for q in POINTS)]
    return {l: v * 1000 for l, v in out.items()}, t


def fly_data(robot_lower_mm):
    s = MotionSnippet()
    f, kp = s.fwdkin_egoxyz, s.keypoints
    P = {l: np.einsum("ij,tkj->tki", FLY_TO_ROBOT, f[:, [i for i, k in enumerate(kp) if k[0] == l], :])
         for l in LEGS}
    fly_lower = np.mean([(np.linalg.norm(P[l][:, 3] - P[l][:, 2], axis=1) +
                          np.linalg.norm(P[l][:, 4] - P[l][:, 3], axis=1)).mean() for l in ("lm", "rm")])
    scale = FLY_SCALE                       # the report's one scale (x170, Methods B2)
    P = {l: v * scale for l, v in P.items()}
    t = np.arange(len(f)) / s.data_fps * ROBOT_STEP_S / FLY_STEP_S
    return P, t, scale


def centre(P):
    c = 0.5 * (np.median(P["lm"][:, 0], axis=0) + np.median(P["rm"][:, 0], axis=0))
    return {l: v - c for l, v in P.items()}


def stance(P, l, fly):
    """Stance. Fly: NeuroMechFly's ground reaction force on the same clip (compare_mappings.fly_stance).
    Designed gait: the solver's own contact, its claw on its floor (within SOLVER_TOL_MM of its lowest
    point; the solver puts every stance claw exactly on the floor)."""
    if fly:
        return cm.fly_stance(l)
    z = P[l][:, 4, 2]
    return z < z.min() + SOLVER_TOL_MM


def heights(P, fly):
    """{leg: claw height above that leg's stance level}, body height above the mean stance level."""
    masks = {l: stance(P, l, fly) for l in LEGS}
    lv = {l: np.median(P[l][masks[l], 4, 2]) for l in LEGS}
    return masks, {l: P[l][:, 4, 2] - lv[l] for l in LEGS}, -np.mean(list(lv.values()))


def steps(down, cyclic):
    """List of (stance_start, stance_end, next_stance_start) index triples."""
    d = down.astype(int)
    if cyclic:                       # one repeating cycle: roll so it starts at a touchdown
        on = np.flatnonzero(np.diff(np.r_[d[-1], d]) == 1)
        if len(on) == 0:
            return [], 0
        shift = on[0]
        d = np.roll(d, -shift)
        d = np.r_[d, d[:1]]
        off = np.flatnonzero(np.diff(d) == -1)
        return [(0, off[0], len(d) - 1)], shift
    on = np.flatnonzero(np.diff(d) == 1) + 1
    off = np.flatnonzero(np.diff(d) == -1) + 1
    out = []
    for a, b in zip(on[:-1], on[1:]):
        e = off[(off > a) & (off < b)]
        if len(e):
            out.append((a, e[0], b))
    return out, 0


def leg_stats(P, masks, h, cyclic):
    out = {}
    for l in LEGS:
        down = masks[l]
        st, shift = steps(down, cyclic)
        claw = P[l][:, 4]
        z = h[l]
        if cyclic:
            claw = np.roll(claw, -shift, axis=0); claw = np.r_[claw, claw[:1]]
            z = np.roll(z, -shift); z = np.r_[z, z[:1]]
        rows = []
        for a, b, c in st:
            rows.append(dict(aep=claw[a, 1], pep=claw[b - 1, 1], length=claw[a, 1] - claw[b - 1, 1],
                             width=abs(np.mean(claw[a:b, 0])), lift=z[b:c].max() if c > b else 0.0,
                             duty=(b - a) / (c - a)))
        out[l] = {k: float(np.median([r[k] for r in rows])) for k in rows[0]} if rows else {}
        out[l]["n_steps"] = len(rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gait", default="uniform", help="solver gait: uniform or per_leg")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    R, tr = robot_gait(args.gait)
    rl = np.mean([np.linalg.norm(R[l][0, 3] - R[l][0, 2]) + np.linalg.norm(R[l][0, 4] - R[l][0, 3])
                  for l in ("lm", "rm")])
    F, tf, scale = fly_data(rl)
    R, F = centre(R), centre(F)
    mR, hR, bodyR = heights(R, fly=False)
    mF, hF, bodyF = heights(F, fly=True)
    sR, sF = leg_stats(R, mR, hR, cyclic=True), leg_stats(F, mF, hF, cyclic=False)

    # stepping frequency in robot time
    fly_period = np.median([(c - a) for l in LEGS for a, _, c in steps(mF[l], False)[0]]) * (tf[1] - tf[0])
    print(f"Fly scaled x{scale:.0f}; time x{ROBOT_STEP_S / FLY_STEP_S:.1f}. Step period (robot time): "
          f"Solver {tr[-1] - tr[0] + (tr[1] - tr[0]):.2f} s, fly median {fly_period:.2f} s")
    print(f"Body above the stance feet: Solver {bodyR:.0f} mm, fly {bodyF:.0f} mm\n")
    keys = [("length", "step length"), ("aep", "AEP fwd"), ("pep", "PEP fwd"), ("width", "width"),
            ("lift", "lift"), ("duty", "duty")]
    print("leg  " + "  ".join(f"{n:>17s}" for _, n in keys) + "   (Solver / fly; mm except duty; fly n steps)")
    rows = []
    for l in LEG_ORDER:
        cells = []
        for k, _ in keys:
            a, b = sR[l].get(k, np.nan), sF[l].get(k, np.nan)
            cells.append(f"{a:7.2f} / {b:7.2f}" if k == "duty" else f"{a:7.0f} / {b:7.0f}")
            rows.append((l, k, a, b))
        print(f"{l:3s}  " + "  ".join(f"{c:>17s}" for c in cells) + f"   n={sF[l]['n_steps']}")
    with open(os.path.join(OUT, "summary.csv"), "w") as f:
        f.write("leg,metric,solver,fly\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]:.3f},{r[3]:.3f}\n")

    # figure: top view, side view per leg, and claw height over time
    col = {"lf": "#7e57c2", "lm": "#3f51b5", "lh": "#039be5", "rf": "#e53935", "rm": "#fb8c00", "rh": "#c0a000"}
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.3, 1, 1])
    ax = fig.add_subplot(gs[0, :2])
    for l in LEGS:
        ax.plot(F[l][:, 4, 0], F[l][:, 4, 1], "-", color=col[l], alpha=0.25, lw=0.8)
        ax.plot(R[l][:, 4, 0], R[l][:, 4, 1], "-", color=col[l], lw=2.5)
        for P, mk in ((F, "o"), (R, "s")):
            ax.plot(np.median(P[l][:, 0, 0]), np.median(P[l][:, 0, 1]), mk, color=col[l], mec="k", ms=7)
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("right (mm)"); ax.set_ylabel("forward (mm)")
    ax.set_title("Top view: claw paths. Thick = Solver gait, thin = scaled fly. "
                 "Square / circle = leg base (robot / fly)", fontsize=10)
    ax = fig.add_subplot(gs[0, 2:])
    names = [n for _, n in keys if n != "duty"]
    x = np.arange(len(LEG_ORDER))
    for i, (k, n) in enumerate([kk for kk in keys if kk[0] in ("length", "lift")]):
        ax.bar(x + i * 0.4 - 0.3, [sR[l][k] for l in LEG_ORDER], 0.18, color="#555", label=f"Solver {n}" if True else "")
        ax.bar(x + i * 0.4 - 0.1, [sF[l][k] for l in LEG_ORDER], 0.18, color="#e69138" if k == "length" else "#6aa84f",
               label=f"fly {n}")
    ax.set_xticks(x); ax.set_xticklabels(LEG_ORDER); ax.set_ylabel("mm"); ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8); ax.set_title("Step length and swing lift (fly: median over its steps)", fontsize=10)
    for i, l in enumerate(LEG_ORDER):
        ax = fig.add_subplot(gs[1, i] if i < 4 else gs[2, i - 4])
        ax.plot(F[l][:, 4, 1], hF[l], "-", color=col[l], alpha=0.3, lw=0.8, label="fly")
        ax.plot(R[l][:, 4, 1], hR[l], "-", color="k", lw=2, label="Solver")
        ax.set_title(f"{l}: side view, claw height above its stance level", fontsize=9)
        ax.set_xlabel("forward (mm)"); ax.set_ylabel("mm"); ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[2, 2:])
    tcyc = 3 * (tr[-1] + tr[1])
    for i, l in enumerate(LEG_ORDER):
        ax.fill_between(tf[tf < tcyc], i - 0.4, i - 0.05, where=mF[l][tf < tcyc], color=col[l], alpha=0.5, lw=0)
        rr = np.tile(mR[l], 3)
        trr = np.concatenate([tr + j * (tr[-1] + tr[1]) for j in range(3)])
        ax.fill_between(trr, i + 0.05, i + 0.4, where=rr, color="k", alpha=0.6, lw=0)
    ax.set_yticks(range(6)); ax.set_yticklabels([f"{l}  (fly below, Solver above)" for l in LEG_ORDER], fontsize=7)
    ax.set_xlabel("robot time (s)"); ax.set_title("Feet down over time (filled = stance)", fontsize=10)
    fig.suptitle(f"Solver gait ({args.gait} floor) vs the real fly (x{scale:.0f}, slowed to 2.02 s per step)", fontsize=12)
    fig.tight_layout()
    path = os.path.join(OUT, "foot_paths.png")
    fig.savefig(path, dpi=110)
    print(f"\nWrote {path} and summary.csv")


if __name__ == "__main__":
    main()
