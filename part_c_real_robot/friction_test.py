"""
friction_test.py: does floor grip alone change which joints struggle? The robot's plan (plan_D48) in simulation,
with the robot's settings, at several sliding frictions between foot and floor. Scored like the robot: RMS and
largest error per joint on 25 Hz ticks, and the share of the walk an MX-28 is at 95 % of its torque limit or more.
    .venv/bin/python shirley-testing/part_c_real_robot/friction_test.py   ->  outputs/knee48/friction_test.csv
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import project_paths as PATHS  # noqa: E402
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from export_plan import ID_TO_JOINT  # noqa: E402

FRICTIONS = [0.2, 0.35, 0.5, 0.75, None, 1.5, 2.0]          # None = the model's own


def run(mu, mx_torque=2.5):
    import contextlib, io
    import knee48_stage as k, compare_mappings as cm, servo_stage_sweep as sw
    with contextlib.redirect_stdout(io.StringIO()):
        cm.ROBOT_STEP_S = cm.FLY_STEP_S * k.SLOW
        cm.RANGE_OVERRIDE.update({j: (k.KNEE_LO, np.radians(45.0)) for j in k.HIND_KNEES})
        sw.setup()
        fps, dofs = sw.G["fps"], sw.G["R0"]["dofs"]
        _, lo, hi = k.ci.make_fk(dofs)
        for j in k.HIND_KNEES:
            lo[dofs.index(j)] = k.KNEE_LO
        R = dict(sw.G["R0"], theta=k.smooth_clip(np.load(k.PLAN_NEW)["dof_values"], fps, lo, hi))
        S = cm.simulate("cad", R, fps, friction=mu,
                        servo=dict(mx_kp=k.MX_KP, mx_d=k.MX_D, xm_kp=k.xm_kp(5000), xm_d=k.XM_D, mx_torque=mx_torque))
        default = float(cm.load_standing("uniform")[0].geom_friction[:, 0].max())
    c = [S["dofs"].index(j) for j in ID_TO_JOINT]
    t = np.arange(0, 59.9, 0.04)
    res = lambda A: np.stack([np.interp(t, S["t"], np.asarray(A)[:, i]) for i in c], 1)
    err = np.degrees(res(S["real"]) - res(S["plan"]))
    return dict(mu=default if mu is None else mu, model=mu is None, err=err, tq=np.abs(res(S["torque"])),
                load=np.abs(res(S["load"])), torso=np.asarray(S["torso"])[-1], t=t)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        out = sorted(ex.map(run, FRICTIONS), key=lambda r: r["mu"])
    show = [10, 21, 4, 17, 8, 11, 1]
    print("friction  mean RMS | " + "  ".join(f"ID{i:<2d} rms/max/%full" for i in show) + " | moved right, forward (m)")
    rows = []
    for r in out:
        rms, mx = np.sqrt((r["err"] ** 2).mean(0)), np.abs(r["err"]).max(0)
        full = 100 * (r["tq"] >= 0.95 * 2.5).mean(0)
        print(f"{r['mu']:5.2f}{'*' if r['model'] else ' '}  {rms.mean():7.2f}   | " +
              "  ".join(f"{rms[i]:4.1f}/{mx[i]:5.1f}/{full[i]:4.1f}" for i in show) + f" | {r['torso'][0]:+.2f} {r['torso'][1]:+.2f}")
        rows += [dict(friction=r["mu"], id=i, joint=ID_TO_JOINT[i], rms_deg=round(rms[i], 2), worst_deg=round(mx[i], 2),
                      full_torque_pct=round(full[i], 1)) for i in range(22)]
    with open(os.path.join(PATHS.OUTPUTS, "knee48", "friction_test.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)

    # how strong would the MX-28s have to be? the same walk with their torque limit lifted
    print("\ntorque each MX-28 joint needs with no limit (N m): largest value, and % of the walk above 2.5 (MX-28) and 4.1 (XM430-W350)")
    with ProcessPoolExecutor(2) as ex:
        free = list(ex.map(run, [None, 2.0], [50.0, 50.0]))
    for i in range(22):
        if not ID_TO_JOINT[i].startswith("CTr"):
            print(f"ID {i:2d} {ID_TO_JOINT[i]:11s} " + " | ".join(
                f"friction {r['mu']:.1f}: {r['tq'][:, i].max():.1f}, {100 * (r['tq'][:, i] > 2.5).mean():.1f} %, {100 * (r['tq'][:, i] > 4.1).mean():.1f} %" for r in free))
