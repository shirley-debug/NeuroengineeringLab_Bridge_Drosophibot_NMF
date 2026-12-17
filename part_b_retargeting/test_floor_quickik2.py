"""
test_floor_quickik2.py   (Results B5, Test 3)

Does a plan with every stance claw on the floor make the feet touch? Run E is the chosen run D
(QuickIK 2, claw x3) with the floor in the targets: during the fly's stance (NeuroMechFly's
ground force, compare_mappings.fly_stance) each claw target's height is set to one floor plane
(the median plane through all legs' stance claw targets, compare_mappings.fit_floor) and the claw
is weighted STANCE_W (3 in swing, as in D); its forward and sideways position stay the fly's.
Same solver, nothing added to the IK.

  D   QuickIK 2, claw x3 (outputs/compare_ik/quickik2_claw3_dofs.npz, from compare_ik.py)
  E   D with the claw target on the floor in stance (quickik2_claw3_floortarget30_dofs.npz)

Each plan is played on ideal servos and on the servos as built and scored: claw distance from
the fly's (plan), the plan's stance claw height above the floor plane (median |height|, mm), foot
down during the fly's stance and swing (robot ground force), torque, feet down at once.

USAGE (from flygym/, after compare_ik.py):
    .venv/bin/python shirley-testing/part_b_retargeting/test_floor_quickik2.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import argparse
import json
import os
import subprocess
import sys

import numpy as np
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_mappings as cm                                          # noqa: E402
import compare_ik as ci                                                # noqa: E402
from compare_mappings import LEGS, POINTS, POINT_NAME                 # noqa: E402

OUT = os.path.join(PATHS.OUTPUTS, "compare_ik")
STANCE_W = 30.0          # claw weight during the fly's stance in run E (3 in swing, as in D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stance-w", type=float, default=STANCE_W, help="claw weight during stance for run E")
    args = ap.parse_args()
    fly, fps = cm.fly_points()
    R1 = cm.retarget("cad", fly, fps)
    dofs, x, scale = R1["dofs"], R1["x"], R1["scale"]
    fk_all, lo, hi = ci.make_fk(dofs)
    plan_json = os.path.join(cm.OUT, "body_plan_cad.json")
    names = [j["name"] for j in json.load(open(plan_json))["joints"]]
    n = len(x["lf"])
    targets, weights = np.zeros((n, len(names), 3)), np.zeros((n, len(names)))
    for l in LEGS:
        for i, key in enumerate(POINTS):
            j = names.index(f"{l}_{POINT_NAME[key]}")
            targets[:, j], weights[:, j] = x[l][:, i], 1.0
        weights[:, names.index(f"{l}_claw")] = 3.0
    down = {l: cm.fly_stance(l) for l in LEGS}
    st = np.concatenate([x[l][down[l], 4] for l in LEGS])               # one floor plane, torso frame
    c0, cx, cy = cm.fit_floor(st)                                       # median plane
    plane = lambda P: c0 + cx * P[..., 0] + cy * P[..., 1]
    print(f"floor plane: z = {c0 * 1000:.0f} mm, tilt {np.degrees(np.arctan(cx)):.1f}° sideways, "
          f"{np.degrees(np.arctan(cy)):.1f}° forward; fly stance claw targets off it: median "
          f"{np.median(np.abs(st[:, 2] - plane(st))) * 1000:.1f} mm")
    tT = targets.copy()
    for l in LEGS:
        j = names.index(f"{l}_claw")
        tT[down[l], j, 2] = plane(x[l][down[l], 4])
    wT = weights.copy()
    for l in LEGS:
        wT[down[l], names.index(f"{l}_claw")] = args.stance_w
    tgt_E = os.path.join(OUT, f"quickik2_claw3_floortarget{args.stance_w:g}_targets.npz")
    np.savez(tgt_E, targets=tT, weights=wT)
    runs = [("D", None), (f"E (claw on floor, w {args.stance_w:g})", "E")]
    rel = lambda P: P - P[:, :1]
    print(f"{'run':18s} {'servos':8s} | claw mm vs fly | plan off floor mm | foot down stance | swing | "
          f"worst torque/limit | over limit | feet down")
    for label, w in runs:
        out = (os.path.join(OUT, "quickik2_claw3_dofs.npz") if w is None else
               os.path.join(OUT, f"quickik2_claw3_floortarget{args.stance_w:g}_dofs.npz"))
        if w == "E":
            subprocess.run([ci.QUICKIK2_PY, os.path.join(PATHS.PART_B, "quickik", "solve_quickik2.py"), plan_json, tgt_E, out],
                           check=True, stdout=subprocess.DEVNULL)
        Q = np.load(out)["dof_values"]
        Q = np.clip(savgol_filter(Q, int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)
        x_ik = fk_all(Q)
        off = np.concatenate([np.abs(x_ik[l][down[l], 4, 2] - plane(x_ik[l][down[l], 4])) for l in LEGS]) * 1000
        R = dict(theta=Q, dofs=dofs, x=x, x_ik=x_ik, scale=scale)
        for servo in ("perfect", "current"):
            S = cm.simulate("cad", R, fps, servo=servo)
            claw, dn, up, worst, over, legworst = [], [], [], [], [], []
            for l in cm.LEG_ORDER:
                claw.append(np.median(np.linalg.norm(rel(x[l]) - rel(x_ik[l]), axis=2)[:, 4]) * 1000)
                fd = cm.resample(S["t_plan"], down[l], S["t"]).astype(bool)
                touch = S["touch"][:, cm.LEG_ORDER.index(l)]
                dn.append(touch[fd].mean())
                up.append(touch[~fd].mean())
                k0 = len(worst)
                for d in cm.leg_dofs(S["dofs"], l):
                    i = S["dofs"].index(d)
                    tq = S["load"][:, i] if servo == "perfect" else S["torque"][:, i]
                    lim = cm.limit_of(d)
                    worst.append(np.percentile(np.abs(tq), 99) / lim)
                    over.append(np.mean(np.abs(tq) > (lim if servo == "perfect" else 0.98 * lim)))
                legworst.append(max(worst[k0:]))
            print(f"{label:18s} {servo:8s} | {min(claw):3.0f}–{max(claw):3.0f} | {np.median(off):5.1f} | "
                  f"{np.mean(dn):4.0%} ({min(dn):.0%}–{max(dn):.0%}) | {np.mean(up):4.0%} | "
                  f"{np.mean(legworst):4.2f}x (max {max(worst):.2f}x) | {np.mean(over):5.1%} | "
                  f"{S['touch'].sum(axis=1).mean():.1f}")


if __name__ == "__main__":
    main()
