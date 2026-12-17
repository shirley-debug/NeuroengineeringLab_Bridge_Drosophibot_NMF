"""
failure_analysis.py: why different servos fall behind on the lab floor and on sandpaper (Results C3, "Why these joints fail").
For each joint that fails on either floor: plan speed while it is furthest behind (worst 10 % of the walk),
load in stance, and, per step, what the plan asks the leg to do. Stance is the fly's (fly_stance.py).
"Slide demanded": the part of a planted foot's planned path that no rigid motion of the body can explain
(best rigid 2D fit to all planted feet, every 0.1 s), summed over the stance. If feet do not slide, the legs
must absorb it.
    .venv/bin/python shirley-testing/part_c_real_robot/failure_analysis.py
"""
import os, sys, contextlib, io
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
from scipy.stats import spearmanr
import knee48_stage as k, compare_mappings as cm, servo_stage_sweep as sw  # noqa: E402
import plot_sandpaper as ps  # noqa: E402
from export_plan import ID_TO_JOINT  # noqa: E402

LEG = {10: "rm", 21: "rf", 4: "rh", 17: "rf", 8: "lm", 11: "rm", 1: "lh"}
with contextlib.redirect_stdout(io.StringIO()):
    cm.ROBOT_STEP_S = cm.FLY_STEP_S * k.SLOW
    cm.RANGE_OVERRIDE.update({j: (k.KNEE_LO, np.radians(45.0)) for j in k.HIND_KNEES})
    sw.setup()
dofs, stance = sw.G["R0"]["dofs"], sw.G["stance"]
legs, fk = list(stance), k.ci.make_fk(sw.G["R0"]["dofs"])[0]
tg = np.arange(0.2, 59.6, 0.1)
N = len(tg)
S = {l: np.interp(tg, ps.c["t_plan"], stance[l].astype(float)) > 0.5 for l in legs}
plan = np.stack([np.interp(tg, ps.c["t_plan"], ps.c["plan_c"][:, i]) for i in range(22)], 1)
speed = np.abs(np.gradient(plan, 0.1, axis=0))
ERR = {n: np.stack([np.interp(tg, r["t"][1:], r["err"][:, i]) for i in range(22)], 1) for n, r in ps.R.items()}
LOAD = {n: np.stack([np.interp(tg, r["t"], r["load"][:, i]) for i in range(22)], 1) for n, r in ps.R.items()}
FLOORS = {"lab floor": ("normal 1", "normal 2"), "sandpaper": ("sandpaper 1", "sandpaper 2")}

print("\nplan speed (deg/s) while furthest behind (worst 10 %) / over the walk, and mean load in stance (%)")
for i, l in LEG.items():
    line = f"ID {i:2d} {ID_TO_JOINT[i]:11s}"
    for f, runs in FLOORS.items():
        e = np.concatenate([np.abs(ERR[n][:, i]) for n in runs])
        worst = e >= np.percentile(e, 90)
        line += f" | {f}: {np.tile(speed[:, i], 2)[worst].mean():3.0f} / {speed[:, i].mean():3.0f}, load {np.mean([LOAD[n][S[l], i].mean() for n in runs]):3.0f}"
    print(line)

Q = np.zeros((N, len(dofs)))
Q[:, [dofs.index(j) for j in ID_TO_JOINT]] = np.radians(plan)
X = fk(Q)
Z = {l: X[l][:, 4] for l in legs}
sm = lambda a: np.apply_along_axis(lambda v: np.convolve(np.pad(v, 1, mode="edge"), [.25, .5, .25], "valid"), 0, a)
Zs = {l: sm(Z[l]) for l in legs}
slide = {l: np.zeros((N, 2)) for l in legs}
for q in range(N - 1):
    up = [l for l in legs if S[l][q] and S[l][q + 1]]
    A, B = (np.array([Zs[l][q + d, :2] for l in up]) for d in (0, 1))
    ca, cb = A.mean(0), B.mean(0)
    M = (A - ca).T @ (B - cb)
    th = np.arctan2(M[0, 1] - M[1, 0], M[0, 0] + M[1, 1])
    Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    for l, d in zip(up, (B - ((A - ca) @ Rm.T + cb)) * 1000):
        slide[l][q] = d


def steps(l):
    e = np.flatnonzero(np.diff(np.r_[0, S[l].astype(int), 0]))
    return [(a, b - 1) for a, b in zip(e[::2], e[1::2])]


print("\nID 10, per stance of the right middle leg: time, plan's change (deg), slide demanded (mm), largest error lab / sandpaper (deg)")
rows = []
for a, b in steps("rm"):
    w = slice(a, min(N, b + 9))
    pk = [np.mean([np.abs(ERR[n][w, 10]).max() for n in runs]) for runs in FLOORS.values()]
    rows.append((tg[a], tg[b], plan[b, 10] - plan[a, 10], np.linalg.norm(slide["rm"][a:b].sum(0)), *pk, speed[a:b + 1, 10].max()))
    print("  %5.1f-%5.1f  %6.1f  %5.0f   %5.1f / %5.1f" % rows[-1][:6])
A = np.array(rows)
for name, x in (("slide demanded", A[:, 3]), ("size of the sweep", np.abs(A[:, 2])), ("top speed", A[:, 6])):
    for f, c in (("lab floor", 4), ("sandpaper", 5)):
        rho, p = spearmanr(x, A[:, c])
        print(f"  error vs {name}, {f}: Spearman {rho:+.2f} (p = {p:.3f}, n = {len(A)})")
top = np.argsort(-A[:, 3])[:5]
print("  five steps with the largest slide demanded: sandpaper error", A[top, 5].round(0))

print("\nID 8, stances of the left middle leg where the plan folds the knee by more than 20 deg: largest error lab / sandpaper")
for a, b in steps("lm"):
    if plan[b, 8] - plan[a, 8] < -20:
        w = slice(a, min(N, b + 9))
        print(f"  {tg[a]:.1f}-{tg[b]:.1f}  {plan[b, 8] - plan[a, 8]:.0f} deg  " + " / ".join(f"{np.mean([np.abs(ERR[n][w, 8]).max() for n in r]):.0f}" for r in FLOORS.values()))

print("\nright front foot around the catch of ID 21: time, knee plan (deg), foot height above the planted feet (mm), forward position (mm)")
for u in np.arange(15.0, 17.3, 0.2):
    q = np.abs(tg - u).argmin()
    up = [l for l in legs if S[l][q] and l != "rf"]
    P = np.array([Z[l][q] for l in up])
    co, *_ = np.linalg.lstsq(np.c_[P[:, :2], np.ones(len(P))], P[:, 2], rcond=None)
    print(f"  {u:.1f}  {plan[q, 21]:6.1f}  {(Z['rf'][q, 2] - np.r_[Z['rf'][q, :2], 1] @ co) * 1000:5.0f}  {Z['rf'][q, 1] * 1000:5.0f}  {'stance' if S['rf'][q] else 'swing'}")
print("\nshare of the time the fly's foot is in stance:", {l: f"{100 * stance[l].mean():.0f} %" for l in legs})


def foot_height(pos, t, T, leg="rf"):
    """Height of a foot (mm) above the plane through the other feet the fly has in stance, from joint angles."""
    q = np.zeros((len(T), len(dofs)))
    q[:, [dofs.index(j) for j in ID_TO_JOINT]] = np.radians(np.stack([np.interp(T, t, pos[:, i]) for i in range(22)], 1))
    x = fk(q)
    h = []
    for n, u in enumerate(T):
        up = [l for l in legs if l != leg and np.interp(u, ps.c["t_plan"], stance[l].astype(float)) > 0.5]
        p = np.array([x[l][n, 4] for l in up])
        co, *_ = np.linalg.lstsq(np.c_[p[:, :2], np.ones(len(p))], p[:, 2], rcond=None)
        h.append((x[leg][n, 4, 2] - np.r_[x[leg][n, 4, :2], 1] @ co) * 1000)
    return np.array(h)


T = np.arange(15.0, 18.0, 0.2)
print("\nright front foot: height above the plane of the other planted feet (mm, from joint angles)\n  time", T.round(1))
print("  plan       ", foot_height(ps.c["plan_c"], ps.c["t_plan"], T).round().astype(int))
for n, r in ps.R.items():
    print(f"  {n:11s}", foot_height(r["pos"], r["t"], T).round().astype(int))
print("\nhow a stuck joint comes free: largest jump of the joint in 0.4 s, and how far its goal moved meanwhile (deg)")
for n in FLOORS["sandpaper"]:
    r = ps.R[n]
    for i, times in ((10, (27, 43.6, 46.7, 56.9)), (21, (17,))):
        for u in times:
            p, g = r["pos"][1:, i], (r["pos"][1:] - r["err"])[:, i]
            w = [q for q in range(len(p) - 10) if abs(r["t"][q + 1] - u) < 1 and np.abs(r["err"][q, i]) > 15]
            q = max(w, key=lambda q: abs(p[q + 10] - p[q]))
            print(f"  {n}, ID {i}, {r['t'][q + 1]:.1f} s: joint {p[q + 10] - p[q]:+.0f}, goal {g[q + 10] - g[q]:+.0f}, load before {r['load'][q - 4:q + 1, i].mean():.0f} %")

# the turn the plan asks for: the rigid body motion fitted to the planted feet (+ = left, deg/s)
yaw = np.zeros(N)
for q in range(N - 1):
    up = [l for l in legs if S[l][q] and S[l][q + 1]]
    a_, b_ = (np.array([Zs[l][q + d, :2] for l in up]) for d in (0, 1))
    M = (a_ - a_.mean(0)).T @ (b_ - b_.mean(0))
    yaw[q] = -np.degrees(np.arctan2(M[0, 1] - M[1, 0], M[0, 0] + M[1, 1])) / 0.1
print("\nplanned turn: first 25 s %+.0f deg, after %+.0f deg (+ = left)" % (yaw[tg < 25].sum() * .1, yaw[tg >= 25].sum() * .1))
print("largest error per step vs the turn during that stance (Spearman; + = worse when turning left)")
for i, l in ((8, "lm"), (10, "rm")):
    st = [(a, b) for a, b in steps(l) if b - a >= 4]
    for f, runs in FLOORS.items():
        e = [np.mean([np.abs(ERR[n][a:min(N, b + 9), i]).max() for n in runs]) for a, b in st]
        rho, p = spearmanr([yaw[a:b].mean() for a, b in st], e)
        print(f"  ID {i}, {f}: {rho:+.2f} (p = {p:.3f}, n = {len(st)})")
print("\nwhere in the leg's step each joint is at 93 % load or more (stance 1st half / 2nd half / swing, %)")
for i, l in LEG.items():
    ph = np.full(N, 2)
    for a, b in steps(l):
        h = (a + b + 1) // 2
        ph[a:h], ph[h:b + 1] = 0, 1
    for f, runs in FLOORS.items():
        c_ = np.sum([[((LOAD[n][:, i] >= 93) & (ph == j)).sum() for j in range(3)] for n in runs], 0)
        if c_.sum() >= 10:
            print(f"  ID {i:2d} {f:9s}", (100 * c_ / c_.sum()).round().astype(int))
print("\nshare of the walk at full torque (>= 95 % load), MX-28s:", list(ps.R))
for i in range(22):
    v = [100 * (r["load"][:, i] >= 95).mean() for r in ps.R.values()]
    if i not in ps.XM540 and max(v) > 0.3:
        print(f"  ID {i:2d} {ID_TO_JOINT[i]:11s}", np.round(v, 1))
