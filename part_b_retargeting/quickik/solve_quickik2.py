"""
solve_quickik2.py

Runs QuickIK 2 (the rewritten solver API, branch solver-api-redesign2 of
NeLy-EPFL/quickik) on prepared targets. Called by compare_ik.py with QuickIK 2's own
Python (FlyRobotics/quickik2/.venv), because QuickIK 1 and 2 are both named
"quickik" and cannot be installed side by side.

    <quickik2 python> solve_quickik2.py plan.json targets.npz out.npz [--smooth W]

plan.json    QuickIK 1 body plan (build_body_plan.py); converted here to the new
             schema (weight_scaler -> weight_multiplier)
targets.npz  targets (n, n_joints, 3), weights (n, n_joints)
out.npz      dof_values (n, n_dof), in the body plan's DOF order
Settings as the QuickIK 1 run: neutral prior 1e-3, 50 iterations, tolerances
1e-6 m / 1e-5 rad. --smooth adds QuickIK 2's DOF smoothness prior (new in 2).
--floor adds a height-only term (stance claws onto one floor plane), through a far side camera.
--free solves the body's position and rotation too (targets then given on one body,
not per leg); --upright and --root-smooth add QuickIK 2's root priors (new in 2).
out.npz then also holds root_pos (n, 3) and root_quat (n, 4; w, x, y, z).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import argparse
import json
import os
import tempfile

import numpy as np
import quickik


def convert(node):
    if isinstance(node, dict):
        return {("weight_multiplier" if k == "weight_scaler" else k): convert(v) for k, v in node.items()}
    if isinstance(node, list):
        return [convert(v) for v in node]
    return node


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan"); ap.add_argument("targets"); ap.add_argument("out")
    ap.add_argument("--neutral", type=float, default=1e-3)
    ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--free", action="store_true", help="free the body (root): its position and rotation are solved too")
    ap.add_argument("--upright", type=float, default=0.0, help="weight of the upright prior (body's z kept along the targets' z)")
    ap.add_argument("--root-smooth", type=float, nargs=2, default=None, metavar=("POS", "ROT"),
                    help="weights of the root smoothness prior (position, rotation)")
    ap.add_argument("--floor", default=None,
                    help="npz with floor_z (n, n_joints) and floor_w (n, n_joints): a height-only term per joint "
                         "(a far side camera that reads only z), e.g. stance claws pulled onto one floor plane")
    args = ap.parse_args()
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        plan = convert(json.load(open(args.plan)))
        plan["fixed_base"] = not args.free
        json.dump(plan, f)
    tree = quickik.KinematicTree.from_json_file(f.name)
    os.unlink(f.name)
    d = np.load(args.targets)
    cfg = quickik.SolverConfig(n_iterations=50, position_tolerance=1e-6, angle_tolerance=1e-5)
    cfg.add_dof_neutral_prior(args.neutral)
    if args.smooth > 0:
        cfg.add_dof_smoothness_prior(args.smooth)
    if args.upright > 0:
        cfg.add_root_upright_prior(args.upright, (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    if args.root_smooth:
        cfg.add_root_smoothness_prior(*args.root_smooth)
    if args.floor:
        fl = np.load(args.floor)
        far = 1000.0                                    # camera 1 km to the side: v = z to within 0.03%
        cam = quickik.PinholeCamera(1e-6, far, 0.0, 0.0, np.array([0, 0, far], np.float32),
                                    np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], np.float32))
        pos2 = np.stack([np.zeros_like(fl["floor_z"]), fl["floor_z"]], axis=-1)[:, None].astype(np.float32)
        seq = quickik.ObservationSequence.from_arrays(pos_3d=d["targets"].astype(np.float32),
                                                      weights_3d=d["weights"].astype(np.float32),
                                                      projections=[cam], pos_2d=pos2,
                                                      weights_2d=fl["floor_w"][:, None].astype(np.float32))
    else:
        seq = quickik.ObservationSequence.from_arrays(pos_3d=d["targets"].astype(np.float32),
                                                      weights_3d=d["weights"].astype(np.float32))
    import time
    t0 = time.perf_counter()
    res = quickik.SequentialSolver(tree, cfg).solve(seq, with_fk=True)
    print(f"  QuickIK 2 solve only: {time.perf_counter() - t0:.3f} s for {len(res)} frames")
    np.savez(args.out, dof_values=np.array([r.state.dof_values for r in res]),
             keypoint_pos=np.array([r.keypoint_pos for r in res]),
             root_pos=np.array([r.state.root_pos for r in res]), root_quat=np.array([r.state.root_quat for r in res]))


if __name__ == "__main__":
    main()
