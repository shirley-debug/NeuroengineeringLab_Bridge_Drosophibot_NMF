"""
servo_options_test.py (Results C4, "Servo friction and servo strength in simulation"): the robot's plan (plan_D48)
in simulation with the robot's settings, changing one thing at a time, to look for why the real servos stick:
joint friction, a weaker MX-28, and a weaker MX-28 on a grippier floor.
Also: how the MX-28's reported load follows its position error in the robot logs.
Tracking is always scored against the original plan. All numbers are over the 16 MX-28 joints unless a joint is named.
    .venv/bin/python shirley-testing/part_c_real_robot/servo_options_test.py   ->  outputs/knee48/servo_options_test.csv
"""
import os, sys, csv, contextlib, io
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import project_paths as PATHS  # noqa: E402
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from export_plan import ID_TO_JOINT  # noqa: E402

MX = [i for i in range(22) if not ID_TO_JOINT[i].startswith("CTr")]
SHOW = [4, 17, 8, 11, 1, 10, 21]
JOBS = [dict(name="robot settings"),
        *[dict(name=f"joint friction {f} N m", jfric=f) for f in (0.2, 0.4, 0.8, 1.2)],
        *[dict(name=f"MX-28 limit {q} N m", tq=q) for q in (2.1, 1.7, 1.4)],
        *[dict(name=f"MX-28 limit {q} N m, floor friction 2", tq=q, mu=2.0) for q in (2.5, 1.7, 1.4)]]


def run(job):
    import knee48_stage as k, compare_mappings as cm, servo_stage_sweep as sw
    with contextlib.redirect_stdout(io.StringIO()):
        slow = k.SLOW
        cm.ROBOT_STEP_S = cm.FLY_STEP_S * slow
        cm.RANGE_OVERRIDE.update({j: (k.KNEE_LO, np.radians(45.0)) for j in k.HIND_KNEES})
        sw.setup()
        fps, dofs = sw.G["fps"], sw.G["R0"]["dofs"]
        _, lo, hi = k.ci.make_fk(dofs)
        for j in k.HIND_KNEES:
            lo[dofs.index(j)] = k.KNEE_LO
        plan = k.smooth_clip(np.load(k.PLAN_NEW)["dof_values"], fps, lo, hi)
        servo = dict(mx_kp=k.MX_KP, mx_d=k.MX_D, xm_kp=k.xm_kp(5000), xm_d=k.XM_D, mx_torque=job.get("tq", 2.5))

        def tweak(m):
            for a in range(m.nu):
                if "jfric" in job and not m.actuator(a).name.startswith("CTr"):
                    m.dof_frictionloss[m.jnt_dofadr[m.actuator_trnid[a, 0]]] = job["jfric"]

        sim = lambda th: cm.simulate("cad", dict(sw.G["R0"], theta=th), fps, friction=job.get("mu"), servo=servo, tweak=tweak)
        S = sim(plan)
        sw.G["R0"] = dict(sw.G["R0"], theta=plan)
        claw, height = (sw.metrics(S)[c] for c in ("claw_mm", "height_mm"))
    c = [S["dofs"].index(j) for j in ID_TO_JOINT]
    t_plan, t = np.arange(len(plan)) / fps * slow, np.arange(0, (len(plan) - 2) / fps * slow, 0.04 * slow / k.SLOW)
    P = np.stack([np.interp(t, t_plan, plan[:, dofs.index(j)]) for j in ID_TO_JOINT], 1)
    X = np.stack([np.interp(t, S["t"], np.asarray(S["real"])[:, i]) for i in c], 1)
    L = np.abs(np.stack([np.interp(t, S["t"], np.asarray(S["load"])[:, i]) for i in c], 1))
    lim = np.full(22, servo["mx_torque"])
    return dict(job=job, err=np.degrees(X - P), full=100 * (L >= 0.95 * lim)[:, MX].mean(), claw=claw, height=height, t=t)


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        import plot_sandpaper as ps
    walks = {n: r for n, r in ps.R.items() if n.startswith(("normal", "sandpaper"))}
    e = np.concatenate([np.abs(r["err"][:, MX]).ravel() for r in walks.values()])
    ld = np.concatenate([np.abs(r["load"][-len(r["err"]):, MX]).ravel() for r in walks.values()])
    ok = (ld > 10) & (ld < 90)
    print(f"MX-28 reported load against position error, four floor walks: correlation {np.corrcoef(e[ok], ld[ok])[0, 1]:.2f}, "
          f"100 % load at {100 * (e[ok] @ ld[ok]) / (ld[ok] @ ld[ok]):.1f} deg (simulation: {np.degrees(2.5 / 19.8):.1f} deg)")
    print("share of MX-28 joint-time at 95 % load or more: " +
          ", ".join(f"{n} {100 * (np.abs(r['load'][:, MX]) >= 95).mean():.1f} %" for n, r in walks.items()))

    with ProcessPoolExecutor(5) as ex:
        out = list(ex.map(run, JOBS))
    tg = np.arange(1, 58.5, 0.04)
    on = lambda E, t: np.stack([np.interp(tg, t, E[:, i]) for i in range(22)], 1)
    robot = {n: on(r["err"], r["t"][-len(r["err"]):]) for n, r in walks.items()}
    ref = robot["normal 1"]
    rms = lambda E: np.sqrt((E ** 2).mean(0))
    print(f"\n{'':40s} claw  body  MX mean  %full | vs robot | " + " ".join(f"ID{i:<3d}" for i in SHOW))
    for n, E in robot.items():
        print(f"{'ROBOT ' + n:40s}   --    --   {rms(E)[MX].mean():5.2f}     --  |    --    | " + " ".join(f"{v:5.1f}" for v in rms(E)[SHOW]))
    rows = []
    for r in out:
        E, j = r["err"], r["job"]
        diff = rms(on(E, r["t"]) - ref)[MX].mean()
        print(f"{j['name']:40s} {r['claw']:5.1f} {r['height']:5.1f}  {rms(E)[MX].mean():5.2f}   {r['full']:5.2f}  |  {diff:5.2f}   | " +
              " ".join(f"{v:5.1f}" for v in rms(E)[SHOW]))
        rows.append(dict(test=j["name"], claw_mm=round(r["claw"], 1), body_height_mm=round(r["height"], 1), mx_rms_deg=round(rms(E)[MX].mean(), 2),
                         mx_full_torque_pct=round(r["full"], 2), diff_to_robot_deg=round(diff, 2),
                         **{f"ID{i}_rms_deg": round(rms(E)[i], 2) for i in SHOW}))
    with open(os.path.join(PATHS.OUTPUTS, "knee48", "servo_options_test.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
