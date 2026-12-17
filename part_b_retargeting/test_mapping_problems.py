"""
test_mapping_problems.py

Tests for the three problems that AnimatLab and CAD points share (compare_mappings.py),
using only the keypoint-mapping setup: CAD points, QuickIK 1, body held still, each
leg from its own base, ideal servos.

  1. Knee and leg plane of the mid and hind legs.
     Hypothesis: those legs have no body-coxa joint, so they cannot follow the fly's.
     Test: add a body-coxa joint to the mid and hind legs in the IK only (the real
     robot has none) and see whether the knee and leg plane errors go away.
       baseline     the robot as built (3 joints per mid/hind leg)
       +1 joint     a hinge at the body-coxa point, vertical axis (swings the leg
                    forward and back)
       +3 joints    three hinges there (right, forward, up axes), like the fly's
     Errors are plan vs fly (no physics): x vs x_IK and the leg plane angle.
  2. Floor contact.
     Is the claw's height error already in the plan? Are feet that "do not touch"
     hovering just above the ground? Is the fly's own floor flat?
  3. Torque.
     Hypothesis: the torque is not the robot's weight; planted feet are pushed
     against each other because each leg is matched separately.
     Test: the same plan on a slippery floor (feet can slide), and the standing
     pose held still (the weight alone).

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_b_retargeting/test_mapping_problems.py
Writes outputs/mapping_problems/results.csv and knee_test.png.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import copy
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import quickik
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PATHS.PART_B, "quickik"))
import compare_mappings as cm                                          # noqa: E402
from compare_mappings import LEG_ORDER, LEGS, POINTS, POINT_NAME, DOWN_MM, leg_plane_angle, resample, limit_of, leg_dofs  # noqa: E402
from build_body_plan import build                                      # noqa: E402

OUT = os.path.join(PATHS.OUTPUTS, "mapping_problems")
VIRTUAL = {"baseline": [], "+1 joint": [[0, 0, 1]], "+3 joints": [[0, 0, 1], [1, 0, 0], [0, 1, 0]]}
VIRTUAL_RANGE = 1.2      # rad, each added joint


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axis_rot(axis, a):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def plan_fk(plan, Q):
    """Keypoint positions of a QuickIK body plan (fixed base) at DOF values Q (n, ndof): {name: (n, 3)}."""
    out = {j["name"]: np.zeros((len(Q), 3)) for j in plan["joints"]}
    for k, q in enumerate(Q):
        frames, i = {}, 0
        for j in plan["joints"]:
            pp, pR = frames[j["parent"]] if j["parent"] else (np.zeros(3), np.eye(3))
            p = pp + pR @ np.asarray(j["offset_pos"])
            R = pR @ quat_mat(j["offset_quat"])
            for d in j["dofs"]:
                R = R @ axis_rot(d["axis"], q[i])
                i += 1
            frames[j["name"]] = (p, R)
            out[j["name"]][k] = p
    return out


def add_body_coxa(plan, axes):
    """A copy of the plan with hinges (world axes at rest) at the body-coxa point of the mid and hind legs."""
    plan = copy.deepcopy(plan)
    if not axes:
        return plan
    nodes = {j["name"]: j for j in plan["joints"]}
    for l in ("lm", "rm", "lh", "rh"):
        suffix = LEGS[l][1]
        thc, ctr = nodes[f"{l}_thc"], nodes[f"CTr_{suffix}"]
        assert thc["parent"] == "torso" and ctr["parent"] == "torso", (thc["parent"], ctr["parent"])
        v = {"name": f"vThC_{suffix}", "parent": "torso", "offset_pos": list(thc["offset_pos"]),
             "offset_quat": [1.0, 0.0, 0.0, 0.0], "weight_scaler": 1.0,
             "dofs": [{"type": "hinge", "axis": a, "neutral": 0.0, "limits": [-VIRTUAL_RANGE, VIRTUAL_RANGE],
                       "weight_scaler": 1.0, "x-name": f"vThC{i}_{suffix}"} for i, a in enumerate(axes)]}
        ctr["parent"] = v["name"]
        ctr["offset_pos"] = (np.asarray(ctr["offset_pos"]) - np.asarray(thc["offset_pos"])).tolist()
        plan["joints"].insert(plan["joints"].index(ctr), v)
    return plan


def solve(plan, x, fps, tag):
    path = os.path.join(OUT, f"body_plan_{tag}.json")
    json.dump(plan, open(path, "w"), indent=1)
    names = [j["name"] for j in plan["joints"]]
    n = len(x["lf"])
    targets, weights = np.zeros((n, len(names), 3)), np.zeros((n, len(names)))
    for l in LEGS:
        for i, key in enumerate(POINTS):
            j = names.index(f"{l}_{POINT_NAME[key]}")
            targets[:, j], weights[:, j] = x[l][:, i], 1.0
    cfg = quickik.SolverConfig()
    cfg.neutral_weight, cfg.n_iterations = 1e-3, 50
    cfg.position_tolerance, cfg.angle_tolerance = 1e-6, 1e-5
    poses = quickik.SequenceSolver(quickik.KinematicTree.from_json_file(path), cfg).solve_sequence(targets, weights)
    Q = savgol_filter(np.array([np.asarray(p.dof_angles) for p in poses]), int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0)
    kp = plan_fk(plan, Q)
    return {l: np.stack([kp[f"{l}_{POINT_NAME[key]}"] for key in POINTS], axis=1) for l in LEGS}


def main():
    os.makedirs(OUT, exist_ok=True)
    fly, fps = cm.fly_points()
    h_fly = cm.fly_claw_height(fly)
    R = cm.retarget("cad", fly, fps)
    x, scale = R["x"], R["scale"]
    rel = lambda P: P - P[:, :1]
    rows = []

    # ---- 1. knee and leg plane: add a body-coxa joint in the IK
    base = build("cad", fixed_base=True)
    fits = {name: solve(add_body_coxa(base, axes), x, fps, name.replace("+", "plus").replace(" ", "_"))
            for name, axes in VIRTUAL.items()}
    check = max(np.abs(fits["baseline"][l] - R["x_ik"][l]).max() for l in LEGS) * 1000
    print(f"Check: this script's forward kinematics vs MuJoCo's on the robot as built: {check:.2f} mm apart at most")
    print("\n1. Knee and leg plane, plan vs fly (median mm / mean deg)")
    print("   leg  variant     coxa-femur  knee  tibia-tarsus  claw | leg plane error | leg plane range fly / plan")
    for l in LEG_ORDER:
        a_fly = leg_plane_angle(x[l], l[0] == "r")
        for name, P in fits.items():
            e = np.median(np.linalg.norm(rel(x[l]) - rel(P[l]), axis=2), axis=0) * 1000
            a = leg_plane_angle(P[l], l[0] == "r")
            spread = lambda v: float(np.nanpercentile(v, 95) - np.nanpercentile(v, 5))
            row = dict(test="knee", leg=l, variant=name, ctr_mm=e[1], fti_mm=e[2], titar_mm=e[3], claw_mm=e[4],
                       plane_err_deg=float(np.nanmean(np.abs(a - a_fly))), plane_range_fly=spread(a_fly),
                       plane_range_plan=spread(a))
            rows.append(row)
            print(f"   {l:3s}  {name:10s} {e[1]:8.0f} {e[2]:6.0f} {e[3]:10.0f} {e[4]:8.0f} | {row['plane_err_deg']:8.0f}        | "
                  f"{row['plane_range_fly']:4.0f} / {row['plane_range_plan']:4.0f}")
    t_plan = np.arange(len(x["lf"])) / fps * cm.ROBOT_STEP_S / cm.FLY_STEP_S
    mk = (t_plan >= 10) & (t_plan <= 18)
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for k, l in enumerate(("lm", "rm", "lh", "rh")):
        ax = axes[k // 2, k % 2]
        ax.plot(t_plan[mk], leg_plane_angle(x[l], l[0] == "r")[mk], "k-", lw=1.8, alpha=0.7, label="fly")
        for (name, P), c in zip(fits.items(), ("#e8710a", "#1f77b4", "#2ca02c")):
            ax.plot(t_plan[mk], leg_plane_angle(P[l], l[0] == "r")[mk], "-", color=c, lw=1.4,
                    label={"baseline": "robot as built", "+1 joint": "+1 body-coxa joint (forward/back swing)",
                           "+3 joints": "+3 body-coxa joints (like the fly)"}[name])
        ax.set_ylabel(f"{l.upper()} leg plane tilt (deg)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("robot time (s)")
    fig.suptitle("Leg plane tilt of the mid and hind legs when a body-coxa joint is added in the IK", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "knee_test.png"), dpi=100)
    plt.close(fig)

    # ---- 2 and 3: simulations of the plan as built
    S = cm.simulate("cad", R, fps)
    print("\n2. Floor contact (plan as built, ideal servos)")
    print("   leg  fly's stance foot vs its floor | claw height error: plan z, sim vs ground | fly down: touching, within 5 mm | "
          "fly up: touching, within 5 mm")
    n_touch, n_near, n_fly = 0, 0, 0
    for l in LEG_ORDER:
        hf = h_fly[l] * scale * 1000
        down = cm.fly_stance(l)
        fd = resample(S["t_plan"], down, S["t"])
        touch = S["touch"][:, LEG_ORDER.index(l)]
        cz = S["claw_z"][l] * 1000
        near = cz < np.median(cz[touch]) + 5 if touch.any() else cz < 5
        zplan = np.median(np.abs((rel(x[l]) - rel(R["x_ik"][l]))[:, 4, 2])) * 1000
        zsim = np.median(np.abs(resample(S["t"], cz, S["t_plan"]) - hf))
        row = dict(test="floor", leg=l, fly_stance_height_mm=float(np.median(hf[down])), claw_z_plan_err_mm=zplan,
                   claw_height_sim_err_mm=float(zsim), down_touch=float(touch[fd].mean()), down_near=float(near[fd].mean()),
                   up_touch=float(touch[~fd].mean()), up_near=float(near[~fd].mean()),
                   claw_height_when_touching_mm=float(np.median(cz[touch])), fly_stance_share=float(down.mean()),
                   fly_stance_height_spread_mm=float(np.percentile(hf[down], 90) - np.percentile(hf[down], 10)),
                   fly_swing_lift_mm=float(np.percentile(hf[~down], 95)), robot_swing_lift_mm=float(np.percentile(cz[~fd], 95)))
        rows.append(row)
        n_touch += touch.mean(); n_near += near.mean(); n_fly += down.mean()
        print(f"   {l:3s}  {row['fly_stance_height_mm']:+6.0f} mm                      | {zplan:5.0f} mm, {zsim:5.0f} mm"
              f"                    | {row['down_touch']:4.0%}, {row['down_near']:4.0%}             | "
              f"{row['up_touch']:4.0%}, {row['up_near']:4.0%}   | stance share {row['fly_stance_share']:4.0%}, fly stance height "
              f"spread {row['fly_stance_height_spread_mm']:3.0f} mm, swing lift fly {row['fly_swing_lift_mm']:4.0f} / robot "
              f"{row['robot_swing_lift_mm']:4.0f} mm")
    print(f"   Feet down at once (mean): fly {n_fly:.1f}, robot touching {n_touch:.1f}, robot within 5 mm {n_near:.1f}")

    print("\n3. Torque, 99th percentile per joint type (N m), max over legs; limit MX-28 2.5, XM540 (CTr) 10.6")
    print("   servo = what the ideal servo gave; needed = the same minus what it spends against its own joint damping")
    runs = {"plan, normal floor": S, "plan, slippery floor": cm.simulate("cad", R, fps, friction=0.01),
            "standing still (weight only)": cm.simulate("cad", R, fps, hold=True)}
    for name, Sr in runs.items():
        peak, need = {}, {}
        for d_i, d in enumerate(Sr["dofs"]):
            j = d.split("_")[0]
            peak[j] = max(peak.get(j, 0), float(np.percentile(np.abs(Sr["torque"][:, d_i]), 99)))
            need[j] = max(need.get(j, 0), float(np.percentile(np.abs(Sr["load"][:, d_i]), 99)))
        over = np.mean([np.mean(np.abs(Sr["load"][:, i]) > limit_of(d)) for i, d in enumerate(Sr["dofs"])])
        rows.append(dict(test="torque", variant=name, **{f"{j}_servo_Nm": v for j, v in peak.items()},
                         **{f"{j}_needed_Nm": v for j, v in need.items()}, time_needed_over_limit=float(over)))
        print(f"   {name:30s} servo:  " + "  ".join(f"{j} {v:5.1f}" for j, v in peak.items()))
        print(f"   {'':30s} needed: " + "  ".join(f"{j} {v:5.1f}" for j, v in need.items()) +
              f"  | needed torque over the limit {over:4.0%} of joint-time")

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {OUT}/")


if __name__ == "__main__":
    main()
