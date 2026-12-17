"""
compare_mappings.py

Compares the two ways of placing the robot's 5 points per leg -- AnimatLab (the
BRDF-Solver's leg model) and CAD (keypoints_cad.py) -- with everything else fixed:

  x      fly target: the recorded fly's 5 points per leg (rawpred_egoxyz), scaled
         (robot mid lower leg / fly mid lower leg), each leg hung from the robot's
         own body-coxa point (per-leg targets)
  IK     QuickIK, body held still, all points weight 1, within the joint limits
         -> theta (the plan), smoothed and slowed to 2.02 s per fly step
  x_IK   where the robot's points are when its joints are exactly at theta
  sim    the plan played on the robot with gravity and floor, ideal servos (very
         stiff, no torque limit: SERVOS["perfect"])
         -> theta' (the joints' real angles), x' (the points' real positions,
         in the body's frame), torque (what the motion needs: the servo's torque
         minus what it spends against its own joint damping, which for the ideal
         servo is artificial and large)

So x vs x_IK = what the IK / point definition cannot reach; x_IK vs x' = what the
physics changes even with perfect servos (should be small); torque vs the
MX-28 / XM540 limits = whether the real servos could follow.

Outputs (outputs/compare_mappings/):
  joints_<leg>.png     theta vs theta' per joint (left), torque with the limit (right)
  points_<leg>.png     x, y, z of points 2-5: x, x_IK, x' for both point sets
  foot_paths.png       the claw (point 5) per leg: side and top view from the leg's
                       base, and its height above the floor over time vs the fly's
  leg_plane.png        tilt of the leg plane (the plane holding femur and tibia) from
                       vertical per leg: fly, plan, simulated (Goldsmith, Fig. 3.5)
  summary.csv          per leg and point set: point errors, leg plane, joint error, torque
Time plots show a window (--window, robot seconds); paths and summary use the whole clip.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_b_retargeting/compare_mappings.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
import quickik
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PATHS.PART_B, "quickik"))
from retarget_explore import FLY_TO_ROBOT, LEGS                       # noqa: E402
from keypoints_cad import robot_keypoints                              # noqa: E402
from build_body_plan import build, MODEL_XML, POINTS, POINT_NAME       # noqa: E402
from standing_test import load_standing, foot_geoms                    # noqa: E402
from flygym_demo.spotlight_data import MotionSnippet                   # noqa: E402

OUT = os.path.join(PATHS.OUTPUTS, "compare_mappings")
SOURCES = {"animatlab": ("AnimatLab", "#1f77b4"), "cad": ("CAD", "#e8710a")}
FLY_STEP_S, ROBOT_STEP_S = 0.091, 2.02
SMOOTH_WINDOW_S = 0.03
SETTLE_S, BLEND_S = 3.0, 1.0         # simulation: stand, then blend to the plan's first frame (s)
# servo settings: gain kp (N m/rad), damping d (N m s/rad), torque limit (N m), per servo type
MODEL = dict(mx_kp=8.4, mx_d=0.41, mx_torque=2.5, xm_kp=49.0, xm_d=3.37, xm_torque=10.6)   # as built
SERVOS = {"current": dict(),                                                               # = MODEL
          "perfect": dict(mx_kp=420, mx_d=4.0, mx_torque=1000, xm_kp=2450, xm_d=19.8, xm_torque=1000)}   # ideal
RANGE_OVERRIDE = {}                  # {joint: (lo_rad, hi_rad)} applied in simulate(); empty = the model's
SAMPLE_S = 0.01                      # recording interval in the simulation
DOWN_MM = 5.0                        # fly foot "down": claw within 5 mm of its floor (robot scale)
LIMIT = {"mx": 2.5, "xm": 10.6}      # N m, hardware torque limits (not applied here)
LEG_ORDER = ["lf", "rf", "lm", "rm", "lh", "rh"]
GAIT_LEG = {"lf": "LF", "rf": "RF", "lm": "LM", "rm": "RM", "lh": "LH", "rh": "RH"}
PT_LABEL = {"ctr": "2 coxa-femur", "fti": "3 femur-tibia", "titar": "4 tibia-tarsus", "tip": "5 claw"}


def fly_points():
    s = MotionSnippet()
    f, kp = s.rawpred_egoxyz, s.keypoints
    P = {l: np.einsum("ij,tkj->tki", FLY_TO_ROBOT, f[:, [i for i, k in enumerate(kp) if k[0] == l], :]) / 1000.0
         for l in LEGS}                                                   # m, fly size, body frame
    return P, float(s.data_fps)


# Stance from ground reaction force (fly and robot alike): smoothed (Gaussian, sigma SMOOTH_MS of
# fly time), down above ON_FRAC of the body's weight and up again below OFF_FRAC, pieces shorter than
# MIN_MS of fly time removed. Agreement moves <= 3 points for sigma 0.5-5 ms and thresholds 2-10 %.
SMOOTH_MS, ON_FRAC, OFF_FRAC, MIN_MS = 2.0, 0.05, 0.025, 6.0


def hysteresis(f, on, off):
    out, state = np.zeros(len(f), bool), False
    for i, v in enumerate(f):
        state = v > on if not state else v > off
        out[i] = state
    return out


def drop_short(mask, n_min):
    m = mask.copy()
    for val in (True, False):                                           # short stance, then short swing
        i = 0
        while i < len(m):
            j = i
            while j < len(m) and m[j] == m[i]:
                j += 1
            if m[i] == val and j - i < n_min and i > 0 and j < len(m):
                m[i:j] = not val
            i = j
    return m


def filtered_stance(f, dt, weight, scale=1.0):
    """Ground force (n,) sampled every dt s -> stance mask, with the filter above. scale: how many
    times slower than the fly this body walks (the filter's times are in fly time)."""
    sm = gaussian_filter1d(f, SMOOTH_MS * 1e-3 * scale / dt)
    st = hysteresis(sm, ON_FRAC * weight, OFF_FRAC * weight)
    return drop_short(st, int(MIN_MS * 1e-3 * scale / dt))


NMF_STANCE = os.path.join(PATHS.OUTPUTS, "stance_check", "nmf_stance.npz")
_STANCE = {}


def fly_stance(l):
    """True in each recording frame where the fly's foot (leg l) is in stance: NeuroMechFly replaying
    the same clip, its ground reaction force on that leg's tarsus smoothed and thresholded
    (fly_stance.py writes outputs/stance_check/nmf_stance.npz; run it first)."""
    if not _STANCE:
        if not os.path.exists(NMF_STANCE):
            raise FileNotFoundError(NMF_STANCE + " is missing: run shirley-testing/part_b_retargeting/fly_stance.py first")
        _STANCE.update({k: v.astype(bool) for k, v in np.load(NMF_STANCE).items()})
    return _STANCE[l]


def fit_floor(pts):
    """Median floor plane z = c0 + cx*x + cy*y through points (k, 3): half the points lie above it,
    half below (least absolute deviations, by reweighted least squares). A least-squares plane
    is pulled up and tilted by stance frames where the claw is still lifted (a long upper tail);
    the median plane is not."""
    A, z = np.c_[np.ones(len(pts)), pts[:, :2]], pts[:, 2]
    c = np.linalg.lstsq(A, z, rcond=None)[0]
    for _ in range(200):
        w = np.sqrt(1.0 / np.maximum(np.abs(z - A @ c), 1e-9))
        c = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)[0]
    return c


def fly_claw_height(P):
    """Fly claw height above its floor (fly size, m). Floor = the median plane (fit_floor)
    through the claws while they are in stance (fly_stance), over the whole clip."""
    c = fit_floor(np.concatenate([P[l][fly_stance(l), 4] for l in LEGS]))
    return {l: P[l][:, 4, 2] - (c[0] + c[1] * P[l][:, 4, 0] + c[2] * P[l][:, 4, 1]) for l in LEGS}


def leg_plane_angle(P, right):
    """Tilt of the leg plane from vertical, degrees, per frame. P: (n, 5, 3) leg points in
    the body's frame (z up). The leg plane holds the femur (point 2 -> 3) and the tibia
    (point 3 -> 4); the knee is a hinge, so the tibia never leaves it. 0 = plane upright.
    Sign: the same tilt reads the same on left and right legs. NaN where the knee is
    nearly straight (within 10 deg) and the plane is not defined."""
    fem, tib = P[:, 2] - P[:, 1], P[:, 3] - P[:, 2]
    nrm = np.cross(fem, tib)
    size = np.linalg.norm(nrm, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        bent = size / (np.linalg.norm(fem, axis=1) * np.linalg.norm(tib, axis=1)) > np.sin(np.radians(10))
        a = np.degrees(np.arcsin(np.clip(nrm[:, 2] / size, -1, 1))) * (-1 if right else 1)
    return np.where(bent, a, np.nan)


def retarget(source, fly, fps):
    """QuickIK with this point set. Returns dict with theta (n, ndof), dof names, x, x_IK
    ({leg: (n,5,3)} m, torso frame), scale."""
    plan = build(source, fixed_base=True)
    path = os.path.join(OUT, f"body_plan_{source}.json")
    json.dump(plan, open(path, "w"), indent=1)
    names = [j["name"] for j in plan["joints"]]
    dofs = [d["x-name"] for j in plan["joints"] for d in j["dofs"]]
    model = mujoco.MjModel.from_xml_path(MODEL_XML)
    data = mujoco.MjData(model)
    rk = {l: robot_keypoints(model, data, sl, sf, source) for l, (sl, sf) in LEGS.items()}
    torso = model.body("torso").id

    def fk(qmap):
        data.qpos[:] = 0
        for jn, a in qmap.items():
            data.qpos[model.joint(jn).qposadr[0]] = a
        mujoco.mj_kinematics(model, data)
        return {l: np.array([data.xmat[b].reshape(3, 3) @ p + data.xpos[b] - data.xpos[torso]
                             for b, p in (rk[l][k] for k in POINTS)]) for l in LEGS}

    neutral = {d["x-name"]: d["neutral"] for j in plan["joints"] for d in j["dofs"]}
    rp0 = fk(neutral)
    robot_lower = np.mean([np.linalg.norm(rp0[l][3] - rp0[l][2]) + np.linalg.norm(rp0[l][4] - rp0[l][3])
                           for l in ("lm", "rm")])
    fly_lower = np.nanmean([np.nanmean(np.linalg.norm(fly[l][:, 3] - fly[l][:, 2], axis=1) +
                                       np.linalg.norm(fly[l][:, 4] - fly[l][:, 3], axis=1)) for l in ("lm", "rm")])
    scale = robot_lower / fly_lower
    n = fly["lf"].shape[0]
    x = {l: fly[l] * scale - fly[l][:, :1] * scale + rp0[l][0] for l in LEGS}     # each leg from its own base
    targets, weights = np.zeros((n, len(names), 3)), np.zeros((n, len(names)))
    for l in LEGS:
        for i, key in enumerate(POINTS):
            j = names.index(f"{l}_{POINT_NAME[key]}")
            targets[:, j] = x[l][:, i]
            weights[:, j] = np.isfinite(x[l][:, i]).all(axis=1)
    tree = quickik.KinematicTree.from_json_file(path)
    cfg = quickik.SolverConfig()
    cfg.neutral_weight, cfg.n_iterations = 1e-3, 50
    cfg.position_tolerance, cfg.angle_tolerance = 1e-6, 1e-5
    poses = quickik.SequenceSolver(tree, cfg).solve_sequence(np.nan_to_num(targets), weights)
    Q = np.array([np.asarray(p.dof_angles) for p in poses])
    lo, hi = model.jnt_range[[model.joint(j).id for j in dofs]].T
    Q = np.clip(savgol_filter(Q, int(SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)
    x_ik = {l: np.zeros((n, 5, 3)) for l in LEGS}
    for k in range(n):
        p = fk(dict(zip(dofs, Q[k])))
        for l in LEGS:
            x_ik[l][k] = p[l]
    save_gait(source, Q, dofs, fps)
    print(f"{SOURCES[source][0]}: QuickIK done, scale x{scale:.0f}")
    return dict(theta=Q, dofs=dofs, x=x, x_ik=x_ik, scale=scale)


GAIT_COLUMNS = {"f": ["ThC1", "ThC3", "CTr", "TrF", "FTi", "TiTar"], "m": ["ThC", "CTr", "TrF", "FTi", "TiTar"]}


def save_gait(source, Q, dofs, fps):
    """The plan as a playable gait (solver format): solver_runs/fly_quickik_<source>/gait_angles/<LEG>.csv,
    play with --gait fly_quickik_<source> (gait_playback.py, walk_test.py, the web viewer)."""
    d = os.path.join(PATHS.PART_A, "solver_runs", f"fly_quickik_{source}", "gait_angles")
    os.makedirs(d, exist_ok=True)
    t = np.arange(len(Q)) / fps * ROBOT_STEP_S / FLY_STEP_S
    for l, (sleg, suffix) in LEGS.items():
        cols = GAIT_COLUMNS["f" if l[1] == "f" else "m"]
        out = np.zeros((len(Q), 1 + len(cols)))
        out[:, 0] = t
        for ci, c in enumerate(cols):
            if f"{c}_{suffix}" in dofs:
                out[:, 1 + ci] = Q[:, dofs.index(f"{c}_{suffix}")]
        np.savetxt(os.path.join(d, f"{sleg}.csv"), out, delimiter=",")


def simulate(source, R, fps, frame_times=None, size=(480, 640), friction=None, hold=False, servo="perfect", tweak=None,
             view=(1.05, 160, -18)):
    """Play theta on the gravity model with ideal servos. Returns time series.
    frame_times: walking times (s) at which to render a frame (res["frames"]); view: camera (distance m,
    azimuth deg, elevation deg), the azimuth turning with the robot's heading (default: its left side).
    friction: sliding friction for every geom (None = the model's); hold: keep the
    standing pose for the whole run instead of playing theta (torque for the weight alone).
    servo: key of SERVOS ("perfect" = ideal servos, no torque limit;
    "current" = the model as built: MX-28 8.4 / 0.41, XM540 49 / 3.37, limits 2.5 / 10.6 N m)."""
    model, data, rest = load_standing("uniform")
    for jn, (lo, hi) in RANGE_OVERRIDE.items():        # e.g. the real robot's narrower hind knee (Part C)
        model.jnt_range[model.joint(jn).id] = [lo, hi]
    if friction is not None:
        model.geom_friction[:, 0] = friction
    cfg = {**MODEL, **(servo if isinstance(servo, dict) else SERVOS[servo])}
    for a in range(model.nu):
        if servo == "current":
            break                                   # the model as built
        pre = "xm" if model.actuator(a).name.startswith("CTr") else "mx"
        j = model.actuator_trnid[a, 0]
        model.actuator_gainprm[a, 0] = cfg[f"{pre}_kp"]
        model.actuator_biasprm[a, 1] = -cfg[f"{pre}_kp"]
        model.dof_damping[model.jnt_dofadr[j]] = cfg[f"{pre}_d"]
        model.actuator_forcerange[a] = [-cfg[f"{pre}_torque"], cfg[f"{pre}_torque"]]
    if tweak is not None:                               # tweak(model): last changes to single joints (Part C tests)
        tweak(model)
    act_of = {model.joint(model.actuator_trnid[a, 0]).name: a for a in range(model.nu)}
    dofs = [d for d in R["dofs"] if d in act_of]
    col = [R["dofs"].index(d) for d in dofs]
    act = np.array([act_of[d] for d in dofs])
    qadr = np.array([model.joint(d).qposadr[0] for d in dofs])
    rv = np.array([rest[model.actuator(a).name] for a in act])
    theta = R["theta"][:, col]
    t_plan = np.arange(len(theta)) / fps * ROBOT_STEP_S / FLY_STEP_S
    # point definitions from the fixed-body model (every joint at 0), mapped to this model by body name
    mf = mujoco.MjModel.from_xml_path(MODEL_XML)
    rkf = {l: robot_keypoints(mf, mujoco.MjData(mf), sl, sf, source) for l, (sl, sf) in LEGS.items()}
    rk = {l: {k: (model.body(mf.body(b).name).id, p) for k, (b, p) in v.items()} for l, v in rkf.items()}
    torso = model.body("torso").id
    feet = foot_geoms(model)
    floor = model.geom("floor").id
    floor_z = data.geom_xpos[floor][2]
    m0 = mujoco.MjModel.from_xml_path(MODEL_XML)       # torso orientation with every joint at 0
    d0 = mujoco.MjData(m0)
    mujoco.mj_kinematics(m0, d0)
    R0 = d0.xmat[m0.body("torso").id].reshape(3, 3).copy()
    t_walk = SETTLE_S + BLEND_S
    every = max(1, int(round(SAMPLE_S / model.opt.timestep)))
    vadr = np.array([model.joint(d).dofadr[0] for d in dofs])
    damp = model.dof_damping[vadr].copy()
    out = {k: [] for k in ("t", "plan", "real", "torque", "load", "touch", "torso", "grf")}
    foot_leg = {g: LEG_ORDER.index(next(k for k, v in GAIT_LEG.items() if v == l)) for l, g in feet.items()}
    f6, grf_sum, grf_n = np.zeros(6), np.zeros(len(LEG_ORDER)), 0
    pose0 = None
    out.update(xr={l: [] for l in LEGS}, claw_z={l: [] for l in LEGS})
    step = 0
    frames, fi = [], 0
    if frame_times is not None:
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, size[1])
        model.vis.global_.offheight = max(model.vis.global_.offheight, size[0])
        model.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
        model.vis.headlight.diffuse[:] = [0.6, 0.6, 0.6]
        model.light_specular[:] = 0                     # the model's light sits 0.3 m up: no glare
        model.light_diffuse[:] *= 0.5
        model.mat_specular[:] = 0.1
        renderer = mujoco.Renderer(model, *size)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = False
        cam = mujoco.MjvCamera()                 # robot's left side, head to the right, like the fly video
        cam.distance, cam.azimuth, cam.elevation = view
    yaw0 = None
    while data.time < t_walk + t_plan[-1]:
        t = data.time
        if t < SETTLE_S:
            data.ctrl[act] = rv
        elif t < t_walk:
            w = 0.0 if hold else (t - SETTLE_S) / BLEND_S
            data.ctrl[act] = (1 - w) * rv + w * theta[0]
        elif hold:
            data.ctrl[act] = rv
        else:
            data.ctrl[act] = [np.interp(t - t_walk, t_plan, theta[:, i]) for i in range(len(act))]
        mujoco.mj_step(model, data)
        step += 1
        if data.time >= t_walk:                         # floor's normal force on each foot, averaged per sample
            for i in range(data.ncon):
                c = data.contact[i]
                g = c.geom2 if c.geom1 == floor else c.geom1 if c.geom2 == floor else None
                if g in foot_leg:
                    mujoco.mj_contactForce(model, data, i, f6)
                    grf_sum[foot_leg[g]] += abs(f6[0])
            grf_n += 1
        while frame_times is not None and fi < len(frame_times) and data.time - t_walk >= frame_times[fi]:
            cam.lookat[:] = data.xpos[torso] - [0, 0, 0.08]
            fwd = data.xmat[torso].reshape(3, 3) @ R0.T @ [0, 1, 0]          # follow the robot's heading
            yaw = np.degrees(np.arctan2(fwd[1], fwd[0]))
            if yaw0 is None:
                yaw0 = yaw if fi == 0 and data.time - t_walk < 1.0 else 90.0
            cam.azimuth = view[1] + (yaw - yaw0)
            renderer.update_scene(data, camera=cam)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            frames.append(renderer.render().copy())
            fi += 1
        if data.time < t_walk or step % every:
            continue
        out["t"].append(data.time - t_walk)
        out["plan"].append(data.ctrl[act].copy())
        out["real"].append(data.qpos[qadr].copy())
        out["torque"].append(data.actuator_force[act].copy())
        # what the motion itself needs: the servo's torque minus what it spends against its own
        # joint damping (the ideal servo's damping is artificial: 19.8 N m s/rad on the CTr)
        out["load"].append(data.actuator_force[act] - damp * data.qvel[vadr])
        Rt, pt = data.xmat[torso].reshape(3, 3), data.xpos[torso]
        touch = {l for l, g in feet.items() for i in range(data.ncon)
                 if {data.contact[i].geom1, data.contact[i].geom2} == {g, floor}}
        out["touch"].append([GAIT_LEG[l] in touch for l in LEG_ORDER])
        out["grf"].append(grf_sum / max(grf_n, 1))
        grf_sum, grf_n = np.zeros(len(LEG_ORDER)), 0
        if pose0 is None:
            pose0 = (pt.copy(), Rt.copy())
        out["torso"].append(np.r_[(pt - pose0[0]) @ pose0[1] @ R0.T, pt[2]])   # moved (right, forward, up) from the start of the walk, then torso height (world z)
        for l in LEGS:
            W = np.array([data.xmat[b].reshape(3, 3) @ p + data.xpos[b] for b, p in (rk[l][k] for k in POINTS)])
            out["xr"][l].append((W - pt) @ Rt @ R0.T)       # body frame, axes as the IK's (world at rest)
            out["claw_z"][l].append(W[4, 2] - floor_z)
    res = {k: np.array(v) for k, v in out.items() if k not in ("xr", "claw_z")}
    res["xr"] = {l: np.array(v) for l, v in out["xr"].items()}
    res["claw_z"] = {l: np.array(v) for l, v in out["claw_z"].items()}
    res["dofs"], res["t_plan"], res["frames"] = dofs, t_plan, frames
    res["weight_N"] = float(sum(model.body_mass)) * float(np.linalg.norm(model.opt.gravity))
    # the robot's foot is "down" by its own ground reaction force, filtered as the fly's (fly_stance);
    # filter times are in fly time, so they are stretched by the slow-down
    res["touch_raw"] = res["touch"]
    if len(res["t"]) > 1:
        res["touch"] = np.stack([filtered_stance(res["grf"][:, k], SAMPLE_S, res["weight_N"], ROBOT_STEP_S / FLY_STEP_S)
                                 for k in range(len(LEG_ORDER))], axis=1)
    print(f"{SOURCES[source][0]}: simulated {res['t'][-1]:.0f} s")
    return res


def resample(t_src, arr, t):
    """Values of arr (n, ...) at times t (nearest earlier sample)."""
    i = np.clip(np.searchsorted(t_src, t, side="right") - 1, 0, len(t_src) - 1)
    return arr[i]


def limit_of(dof):
    return LIMIT["xm"] if dof.startswith("CTr") else LIMIT["mx"]


def leg_dofs(dofs, l):
    suffix = LEGS[l][1]
    return [d for d in dofs if d.endswith("_" + suffix)]


def shade(ax, t, down, lo, hi):
    ax.fill_between(t, lo, hi, where=down, color="0.85", lw=0, zorder=0)


def report(R, S, methods, out, h_fly, window, what):
    """The standard set of figures and numbers for any stage (point sets, IKs, servo settings).
    R[m]: theta, dofs, x, x_ik, scale (retarget); S[m]: simulate(); methods: {m: (label, colour)}.
    Writes joints_<leg>.png (theta vs theta', torque), points_<leg>.png (x, y, z of points 2-5),
    foot_paths.png (point 5), leg_plane.png and summary.csv to `out`."""
    ref = next(iter(methods))
    t_plan = S[ref]["t_plan"]
    w0, w1 = window
    os.makedirs(out, exist_ok=True)

    rows = []
    for l in LEG_ORDER:
        fly_down = {s: fly_stance(l) for s in methods}
        dofs = leg_dofs(S[ref]["dofs"], l)

        # ---- joints: theta vs theta', torque
        fig, axes = plt.subplots(len(dofs), 2, figsize=(15, 2.3 * len(dofs)), sharex=True, squeeze=False)
        for r, d in enumerate(dofs):
            for s, (name, c) in methods.items():
                Sd = S[s]
                i = Sd["dofs"].index(d)
                m = (Sd["t"] >= w0) & (Sd["t"] <= w1)
                axes[r, 0].plot(Sd["t"][m], np.degrees(Sd["plan"][m, i]), "--", color=c, lw=1.2, label=f"{name} θ plan")
                axes[r, 0].plot(Sd["t"][m], np.degrees(Sd["real"][m, i]), "-", color=c, lw=1.8, alpha=0.7, label=f"{name} θ' real")
                axes[r, 1].plot(Sd["t"][m], Sd["load"][m, i], "-", color=c, lw=1.2, label=name)
            lim = limit_of(d)
            for v in (lim, -lim):
                axes[r, 1].axhline(v, color="r", ls=":", lw=1)
            m = (t_plan >= w0) & (t_plan <= w1)
            for ax in axes[r]:
                yl = ax.get_ylim()
                shade(ax, t_plan[m], fly_down[ref][m], *yl)
                ax.set_ylim(yl)
                ax.grid(alpha=0.3)
            axes[r, 0].set_ylabel(f"{d.split('_')[0]} (deg)")
            axes[r, 1].set_ylabel("torque (N m)")
        axes[0, 0].legend(fontsize=7, ncol=2)
        axes[0, 1].legend(fontsize=7, title=f"red: hardware limit", title_fontsize=7)
        axes[0, 0].set_title("joint angle: plan θ (dashed) vs real θ' (solid)", fontsize=10)
        axes[0, 1].set_title("torque the motion needs (servo's own damping removed; no limit applied)", fontsize=10)
        axes[-1, 0].set_xlabel("robot time (s); grey = fly's stance")
        axes[-1, 1].set_xlabel("robot time (s)")
        fig.suptitle(f"{l.upper()}: joints, {what}", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"joints_{l}.png"), dpi=100)
        plt.close(fig)

        # ---- points 2-5: x, x_IK, x' (each from the leg's own base)
        fig, axes = plt.subplots(4, 3, figsize=(16, 11), sharex=True)
        m = (t_plan >= w0) & (t_plan <= w1)
        for pi, key in enumerate(POINTS[1:], start=1):
            for ci, axn in enumerate("xyz"):
                ax = axes[pi - 1, ci]
                for s, (name, c) in methods.items():
                    base = R[s]["x"][l][:, 0]
                    tgt = (R[s]["x"][l][:, pi] - base)[m, ci] * 1000
                    ik = (R[s]["x_ik"][l][:, pi] - R[s]["x_ik"][l][:, 0])[m, ci] * 1000
                    xr = S[s]["xr"][l]
                    real = resample(S[s]["t"], xr[:, pi] - xr[:, 0], t_plan[m])[:, ci] * 1000
                    ax.plot(t_plan[m], tgt, ":", color=c, lw=1.5, label=f"{name} x (fly)")
                    ax.plot(t_plan[m], ik, "--", color=c, lw=1.2, label=f"{name} x_IK")
                    ax.plot(t_plan[m], real, "-", color=c, lw=1.8, alpha=0.6, label=f"{name} x' (sim)")
                yl = ax.get_ylim()
                shade(ax, t_plan[m], fly_down[ref][m], *yl)
                ax.set_ylim(yl)
                ax.grid(alpha=0.3)
                if pi == 1:
                    ax.set_title({"x": "x (right)", "y": "y (forward)", "z": "z (up)"}[axn] + ", mm from the leg's base",
                                 fontsize=10)
                if ci == 0:
                    ax.set_ylabel(PT_LABEL[key])
        axes[0, 0].legend(fontsize=7, ncol=2)
        for ax in axes[-1]:
            ax.set_xlabel("robot time (s); grey = fly's stance")
        fig.suptitle(f"{l.upper()}: points 2-5, fly target x (dotted), plan x_IK (dashed), simulated x' (solid); {what}",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"points_{l}.png"), dpi=100)
        plt.close(fig)

        # ---- summary numbers (whole clip)
        for s, (name, _) in methods.items():
            Rs, Ss = R[s], S[s]
            ok = np.isfinite(Rs["x"][l]).all(axis=(1, 2))
            rel = lambda P: P - P[:, :1]
            e_ik = np.linalg.norm(rel(Rs["x"][l]) - rel(Rs["x_ik"][l]), axis=2)[ok] * 1000
            xr_t = resample(Ss["t"], rel(Ss["xr"][l]), t_plan)
            e_sim = np.linalg.norm(rel(Rs["x_ik"][l]) - xr_t, axis=2) * 1000
            e_tot = np.linalg.norm(rel(Rs["x"][l]) - xr_t, axis=2)[ok] * 1000
            d_ik = np.abs(rel(Rs["x"][l]) - rel(Rs["x_ik"][l]))[ok] * 1000      # (n, 5, 3) per axis
            d_tot = np.abs(rel(Rs["x"][l]) - xr_t)[ok] * 1000
            fd = resample(t_plan, fly_down[s], Ss["t"])
            touch = Ss["touch"][:, LEG_ORDER.index(l)]
            row = dict(leg=l, points=name)
            for pi, key in enumerate(POINTS[1:], start=1):
                p = key if key != "tip" else "claw"
                row[f"{p}_x_vs_xIK_mm"] = float(np.median(e_ik[:, pi]))
                row[f"{p}_xIK_vs_xreal_mm"] = float(np.median(e_sim[:, pi]))
                row[f"{p}_x_vs_xreal_mm"] = float(np.median(e_tot[:, pi]))
                for ai, an in enumerate(("right", "fwd", "up")):
                    row[f"{p}_{an}_x_vs_xIK_mm"] = float(np.median(d_ik[:, pi, ai]))
                    row[f"{p}_{an}_x_vs_xreal_mm"] = float(np.median(d_tot[:, pi, ai]))
            a_fly = leg_plane_angle(Rs["x"][l], l[0] == "r")
            a_ik = leg_plane_angle(Rs["x_ik"][l], l[0] == "r")
            a_sim = leg_plane_angle(resample(Ss["t"], Ss["xr"][l], t_plan), l[0] == "r")
            spread = lambda a: float(np.nanpercentile(a, 95) - np.nanpercentile(a, 5))
            row["plane_fly_mean_deg"] = float(np.nanmean(a_fly))
            row["plane_plan_mean_deg"] = float(np.nanmean(a_ik))
            row["plane_sim_mean_deg"] = float(np.nanmean(a_sim))
            row["plane_err_plan_deg"] = float(np.nanmean(np.abs(a_ik - a_fly)))
            row["plane_err_sim_deg"] = float(np.nanmean(np.abs(a_sim - a_fly)))
            row["plane_range_fly_deg"] = spread(a_fly)
            row["plane_range_plan_deg"] = spread(a_ik)
            for d in dofs:
                i = Ss["dofs"].index(d)
                j = d.split("_")[0]
                row[f"{j}_err_deg"] = float(np.degrees(np.sqrt(np.mean((Ss["plan"][:, i] - Ss["real"][:, i]) ** 2))))
                row[f"{j}_peak_torque_Nm"] = float(np.percentile(np.abs(Ss["load"][:, i]), 99))
                row[f"{j}_over_limit"] = float(np.mean(np.abs(Ss["load"][:, i]) > limit_of(d)))
                row[f"{j}_peak_servo_torque_Nm"] = float(np.percentile(np.abs(Ss["torque"][:, i]), 99))
            row["foot_down_when_fly_down"] = float(touch[fd].mean())
            row["foot_down_when_fly_up"] = float(touch[~fd].mean())
            rows.append(row)

    # ---- foot paths: the claw, all legs
    fig, axes = plt.subplots(6, 3, figsize=(17, 22), gridspec_kw=dict(width_ratios=[1, 1, 1.6]))
    for r, l in enumerate(LEG_ORDER):
        m = (t_plan >= w0) & (t_plan <= w1)
        for s, (name, c) in methods.items():
            Rs, Ss = R[s], S[s]
            tgt = (Rs["x"][l][:, 4] - Rs["x"][l][:, 0]) * 1000
            ik = (Rs["x_ik"][l][:, 4] - Rs["x_ik"][l][:, 0]) * 1000
            real = (Ss["xr"][l][:, 4] - Ss["xr"][l][:, 0]) * 1000
            for ax, (i, j) in ((axes[r, 0], (1, 2)), (axes[r, 1], (0, 1))):
                if s == ref:
                    ax.plot(tgt[:, i], tgt[:, j], "-", color="k", lw=0.5, alpha=0.35, label="fly x")
                ax.plot(ik[:, i], ik[:, j], "--", color=c, lw=0.6, alpha=0.6, label=f"{name} x_IK")
                ax.plot(real[:, i], real[:, j], "-", color=c, lw=0.8, alpha=0.8, label=f"{name} x' (sim)")
            hz = resample(Ss["t"], Ss["claw_z"][l], t_plan[m]) * 1000
            axes[r, 2].plot(t_plan[m], hz, "-", color=c, lw=1.5, label=f"{name} robot")
        axes[r, 2].plot(t_plan[m], h_fly[l][m] * R[ref]["scale"] * 1000, "-", color="k", lw=1.5, alpha=0.6,
                        label="fly (scaled)")
        axes[r, 2].axhline(DOWN_MM, color="0.5", ls=":", lw=1)
        yl = axes[r, 2].get_ylim()
        shade(axes[r, 2], t_plan[m], fly_stance(l)[m], *yl)
        axes[r, 2].set_ylim(yl)
        axes[r, 0].set_xlabel("forward (mm)"); axes[r, 0].set_ylabel(f"{l.upper()}\nup (mm)")
        axes[r, 1].set_xlabel("right (mm)"); axes[r, 1].set_ylabel("forward (mm)")
        axes[r, 2].set_xlabel("robot time (s)"); axes[r, 2].set_ylabel("claw above floor (mm)")
        for ax in axes[r]:
            ax.grid(alpha=0.3)
        axes[r, 0].set_aspect("equal", adjustable="datalim"); axes[r, 1].set_aspect("equal", adjustable="datalim")
    axes[0, 0].set_title("side view, claw from the leg's base (whole clip)", fontsize=10)
    axes[0, 1].set_title("top view, claw from the leg's base (whole clip)", fontsize=10)
    axes[0, 2].set_title("claw height above the floor (grey = fly's stance)", fontsize=10)
    axes[0, 0].legend(fontsize=7); axes[0, 2].legend(fontsize=7)
    fig.suptitle(f"Foot paths (claw = point 5): fly vs robot, {what}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(os.path.join(out, "foot_paths.png"), dpi=90)
    plt.close(fig)

    # ---- leg plane: tilt from vertical, fly vs plan vs simulated
    fig, axes = plt.subplots(3, 2, figsize=(15, 9), sharex=True)
    m = (t_plan >= w0) & (t_plan <= w1)
    for k, l in enumerate(LEG_ORDER):
        ax = axes[k // 2, k % 2]
        right = l[0] == "r"
        ax.plot(t_plan[m], leg_plane_angle(R[ref]["x"][l], right)[m], "-", color="k", lw=1.5, alpha=0.7, label="fly")
        for s, (name, c) in methods.items():
            ax.plot(t_plan[m], leg_plane_angle(R[s]["x_ik"][l], right)[m], "--", color=c, lw=1.2, label=f"{name} plan")
            ax.plot(t_plan[m], leg_plane_angle(resample(S[s]["t"], S[s]["xr"][l], t_plan[m]), right), "-", color=c,
                    lw=1.8, alpha=0.6, label=f"{name} simulated")
        yl = ax.get_ylim()
        shade(ax, t_plan[m], fly_stance(l)[m], *yl)
        ax.set_ylim(yl)
        ax.grid(alpha=0.3)
        ax.set_ylabel(f"{l.upper()} leg plane tilt (deg)")
    axes[0, 0].legend(fontsize=7, ncol=3)
    for ax in axes[-1]:
        ax.set_xlabel("robot time (s); grey = fly's stance")
    fig.suptitle(f"Leg plane (femur + tibia) tilt from vertical: fly vs plan (dashed) vs simulated (solid); {what}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "leg_plane.png"), dpi=100)
    plt.close(fig)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print("\nMedian error over the clip, mm (each leg from its own base):  points 2 / 3 / 4 / claw")
    print("leg  points      fly x vs plan x_IK          plan x_IK vs sim x'        fly x vs sim x'")
    for r in rows:
        f = lambda kind: " / ".join(f"{r[f'{p}_{kind}_mm']:4.0f}" for p in ("ctr", "fti", "titar", "claw"))
        print(f"{r['leg']:3s}  {r['points']:22s}  {f('x_vs_xIK'):24s}  {f('xIK_vs_xreal'):24s}  {f('x_vs_xreal')}")
    print("\nPer axis, fly x vs sim x', median |error| mm (right / forward / up):  knee (point 3)   |  claw (point 5)")
    for r in rows:
        f = lambda p: " / ".join(f"{r[f'{p}_{an}_x_vs_xreal_mm']:3.0f}" for an in ("right", "fwd", "up"))
        print(f"  {r['leg']:3s} {r['points']:22s} {f('fti'):16s} |  {f('claw')}")
    print("\nJoint tracking, plan theta vs real theta' (ideal servos), RMS deg, worst joint of the leg")
    for r in rows:
        print(f"  {r['leg']:3s} {r['points']:22s} {max(v for k, v in r.items() if k.endswith('_err_deg') and not k.startswith('plane')):.2f}")
    print("\nLeg plane tilt from vertical, deg:  mean fly / plan / sim | mean abs error plan, sim | range (5-95%) fly / plan")
    for r in rows:
        print(f"  {r['leg']:3s} {r['points']:22s} {r['plane_fly_mean_deg']:5.0f} / {r['plane_plan_mean_deg']:5.0f} / "
              f"{r['plane_sim_mean_deg']:5.0f} | {r['plane_err_plan_deg']:4.0f}, {r['plane_err_sim_deg']:4.0f} | "
              f"{r['plane_range_fly_deg']:4.0f} / {r['plane_range_plan_deg']:4.0f}")
    print("\nFoot on the floor: during the fly's stance / during its swing (drag)")
    for r in rows:
        print(f"  {r['leg']:3s} {r['points']:22s} {r['foot_down_when_fly_down']:4.0%} / {r['foot_down_when_fly_up']:4.0%}")
    print("\nTorque the motion needs (servo's own damping removed), 99th percentile (N m) / share of time over the "
          "hardware limit (MX-28 2.5, XM540 10.6)")
    for r in rows:
        js = [k[:-15] for k in r if k.endswith("_peak_torque_Nm") and not k.endswith("_servo_torque_Nm")]
        print(f"  {r['leg']:3s} {r['points']:22s} " + "  ".join(
            f"{j} {r[j + '_peak_torque_Nm']:4.1f}/{r[j + '_over_limit']:3.0%}" for j in js))
    print(f"\nWrote {out}/")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, nargs=2, default=[10.0, 18.0], help="robot seconds shown in time plots")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    fly, fps = fly_points()
    h_fly = fly_claw_height(fly)
    R = {s: retarget(s, fly, fps) for s in SOURCES}
    S = {s: simulate(s, R[s], fps) for s in SOURCES}
    report(R, S, SOURCES, OUT, h_fly, args.window, "AnimatLab vs CAD points, QuickIK 1, ideal servos")


if __name__ == "__main__":
    main()
