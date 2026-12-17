"""
report_figures.py

The report figures not drawn by a stage script, into outputs/report_figures/ (names as main.tex uses):

  Abstract-1_three_bodies           NeuroMechFly | the robot model | the real robot (dissertation Fig. 4.1)
  Results-A1a_air_foot_paths        the model's foot vs the solver's, solver gait, no physics
  Results-A2_solver_vs_fly          step length, lift and side-view foot paths, solver gait vs fly
  Results-B1b_scaled_fly_stills     NeuroMechFly normal vs big + slow, with robot-strength actuators
  Results-B2_angle_copy             robot angle vs fly angle per joint (left legs)
  Results-B5b_servo_sweep           gain/damping sweep on plan D
and copies under report names of: the scaled-fly height plot, the knee test, the fly-vs-robot stance figure (Appendix, from fly_stance.py) and
the right hind B6d joints figure (from figure_servo_joints.py --all-legs).
With --all-legs it draws only the A1a, A2 and B2 figures again with all six legs (the report shows the
left legs), into outputs/report_figures/not_in_report/ (names end in _all_legs).

Needs scaled_fly_replay.py, compare_solver_vs_fly.py, test_mapping_problems.py, compare_ik.py and
servo_stage_sweep.py to have run, and the dissertation PDF in part_a_model/ (for its Fig. 4.1; the PDF is
not in the GitHub copy: without it the Abstract figure is skipped and the others are drawn).

USAGE (from flygym/):
    .venv/bin/python shirley-testing/report/report_figures.py [--all-legs]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapy
import mujoco
import numpy as np
import scipy.io as sio
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PATHS.PART_B, "quickik"))
import compare_mappings as cm                                     # noqa: E402
import compare_ik as ci                                           # noqa: E402
import compare_solver_vs_fly as csf                               # noqa: E402
import retarget_explore as rex                                    # noqa: E402
from solver_convention import _tip_in_tibia, P                    # noqa: E402
from gait_versions import solver_kinematics_mat, gait_angles_dir   # noqa: E402
from standing_test import load_standing                           # noqa: E402

O = os.path.join(PATHS.OUTPUTS)
OUT = os.path.join(O, "report_figures")
PLAN = os.path.join(O, "compare_ik", "quickik2_claw3_dofs.npz")
PDF = os.path.join(PATHS.PART_A, "Goldsmith - A framework for biomimetic robot design applied to.pdf")
STRETCH = cm.ROBOT_STEP_S / cm.FLY_STEP_S


ALL_LEGS = ("lf", "lm", "lh", "rf", "rm", "rh")


def save(fig, name):
    os.makedirs(os.path.dirname(os.path.join(OUT, name)), exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  ", name)


def video_frame(path, frac):
    v = mediapy.read_video(path)
    return v[min(len(v) - 1, int(frac * len(v)))]


def render_robot(axes_on, cam_az=150, cam_el=-22, dist=1.0, size=(720, 900)):
    from view_light import light_model                # light sky and floor
    model, data = light_model()
    model.vis.global_.offwidth, model.vis.global_.offheight = size[1], size[0]
    model.vis.scale.jointlength, model.vis.scale.jointwidth = 1.6, 0.07
    if axes_on:                                   # see-through parts so the axes show
        model.geom_rgba[:, 3] = np.minimum(model.geom_rgba[:, 3], 0.3)
        model.mat_rgba[:, 3] = np.minimum(model.mat_rgba[:, 3], 0.3)
        model.geom_rgba[model.geom("floor").id, 3] = 1.0
    r = mujoco.Renderer(model, *size)
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = axes_on
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = dist, cam_az, cam_el
    cam.lookat[:] = data.xpos[model.body("torso").id] - [0, 0, 0.06]
    r.update_scene(data, camera=cam, scene_option=opt)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    return r.render().copy()


def plan_d():
    fly, fps = cm.fly_points()
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        R1 = cm.retarget("cad", fly, fps)
    fk_all, lo, hi = ci.make_fk(R1["dofs"])
    theta = np.clip(savgol_filter(np.load(PLAN)["dof_values"], int(cm.SMOOTH_WINDOW_S * fps) | 1, 3, axis=0), lo, hi)
    return dict(theta=theta, dofs=R1["dofs"], x=R1["x"], x_ik=fk_all(theta), scale=R1["scale"]), fps, fly


# ---------------------------------------------------------------- Abstract and Methods
def abstract_and_methods(R0, fps):
    import fitz
    doc = fitz.open(PDF)
    xref = [i[0] for i in doc[115].get_images(full=True) if i[2] > 1000][0]      # Fig. 4.1, main photo
    pix = fitz.Pixmap(doc, xref)
    if pix.n - pix.alpha >= 4:                                   # CMYK -> RGB
        pix = fitz.Pixmap(fitz.csRGB, pix)
    photo_path = os.path.join(OUT, "_robot_photo.png")
    pix.save(photo_path)
    photo = plt.imread(photo_path)
    nmf = video_frame(os.path.join(O, "scaled_fly", "normal.mp4"), 0.3)    # side view, head to the right
    robot = render_robot(False)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
    for a, img, t in zip(ax, (nmf, robot, photo), ("NeuroMechFly (simulated fly)", "Drosophibot II model (MuJoCo, this project)",
                                                    "Drosophibot II (dissertation, Fig. 4.1)")):
        a.imshow(img); a.set_title(t, fontsize=12); a.axis("off")
    save(fig, "Abstract-1_three_bodies.png")
    os.remove(photo_path)



# ---------------------------------------------------------------- Results, Part A
def part_a(all_legs=False):
    model = mujoco.MjModel.from_xml_path(rex.MODEL_XML)
    data = mujoco.MjData(model)
    S = sio.loadmat(solver_kinematics_mat("uniform"), squeeze_me=True, struct_as_record=False)["S"]
    fig, axes = plt.subplots(2 if all_legs else 1, 3, figsize=(16, 9.2 if all_legs else 4.6), squeeze=False)
    errs = {}
    for l, (sleg, suffix) in rex.LEGS.items():
        s = getattr(S, sleg)
        front = sleg.endswith("F")
        names = ["ThC1", "ThC3", "CTr", "TrF", "FTi", "TiTar"] if front else ["ThC", "CTr", "TrF", "FTi", "TiTar"]
        theta = np.loadtxt(os.path.join(gait_angles_dir("uniform"), f"{sleg}.csv"), delimiter=",")[:, 1:]
        tip_local, tibia = _tip_in_tibia(model, data, suffix)
        mod, sol = [], []
        for k in range(len(theta)):
            data.qpos[:] = 0
            for jt, a in zip(names, theta[k]):
                if jt not in ("ThC", "TiTar"):
                    data.qpos[model.joint(f"{jt}_{suffix}").qposadr[0]] = a
            mujoco.mj_kinematics(model, data)
            mod.append(data.xmat[tibia].reshape(3, 3) @ tip_local + data.xpos[tibia])
            sol.append(P @ s.foot[k])
        mod, sol = np.array(mod) * 1000, np.array(sol) * 1000
        sol = sol - sol.mean(0) + mod.mean(0)                    # same placement; compare the path shape
        errs[l] = np.linalg.norm(mod - sol, axis=1)
        if all_legs or l[0] == "l":
            ax = axes["lr".index(l[0]) if all_legs else 0, "fmh".index(l[1])]
            ax.plot(sol[:, 1], sol[:, 2], "--", color="0.4", lw=2, label="BRDF-Solver foot")
            ax.plot(mod[:, 1], mod[:, 2], "-", color="#1f4e8c", lw=2.5, alpha=0.8, label="MuJoCo model foot")
            ax.set_title(f"{l.upper()}: side view of one gait cycle\nerror median {np.median(errs[l]):.1f} mm, "
                         f"max {errs[l].max():.1f} mm", fontsize=10)
            ax.set_xlabel("forward (mm)"); ax.set_ylabel("up (mm)"); ax.set_aspect("equal", adjustable="datalim")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("In the air, no physics: the solver's joint angles on the MuJoCo model put the foot where the solver does.\n"
                 "Median error per leg: " + ", ".join(f"{l} {np.median(e):.1f}" for l, e in errs.items()) + " mm",
                 fontsize=11)
    fig.tight_layout()
    save(fig, "not_in_report/Results-A1a_air_foot_paths_all_legs.png" if all_legs else "Results-A1a_air_foot_paths.png")



def solver_vs_fly(all_legs=False):
    R, tr = csf.robot_gait("uniform")
    rl = np.mean([np.linalg.norm(R[l][0, 3] - R[l][0, 2]) + np.linalg.norm(R[l][0, 4] - R[l][0, 3]) for l in ("lm", "rm")])
    F, tf, scale = csf.fly_data(rl)
    R, F = csf.centre(R), csf.centre(F)
    mR, hR, _ = csf.heights(R, fly=False)
    mF, hF, _ = csf.heights(F, fly=True)
    sR, sF = csf.leg_stats(R, mR, hR, cyclic=True), csf.leg_stats(F, mF, hF, cyclic=False)
    legs = ALL_LEGS if all_legs else ("lf", "lm", "lh")
    fig = plt.figure(figsize=(18, 9.2 if all_legs else 4.8))
    gs = fig.add_gridspec(2 if all_legs else 1, 4, width_ratios=[1.5, 1, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    x = np.arange(6)
    for i, (k, n, cf) in enumerate([("length", "step length", "#e69138"), ("lift", "swing lift", "#6aa84f")]):
        ax.bar(x + i * 0.4 - 0.3, [sR[l][k] for l in csf.LEG_ORDER], 0.18, color="#555", label="solver" if i == 0 else None)
        ax.bar(x + i * 0.4 - 0.1, [sF[l][k] for l in csf.LEG_ORDER], 0.18, color=cf, label=f"fly {n}")
    ax.set_xticks(x); ax.set_xticklabels([f"{l}\n{sR[l]['duty']:.2f}/{sF[l]['duty']:.2f}" for l in csf.LEG_ORDER], fontsize=8)
    ax.set_ylabel("mm"); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
    ax.set_title("Step length (left bars) and swing lift (right bars) per leg;\nduty factor solver / fly under each leg", fontsize=10)
    for k, l in enumerate(legs):
        ax = fig.add_subplot(gs[k // 3, k % 3 + 1])
        ax.plot(F[l][:, 4, 1], hF[l], "-", color="#7e57c2", alpha=0.3, lw=0.8, label="fly (scaled), every step")
        ax.plot(R[l][:, 4, 1], hR[l], "-", color="k", lw=2.2, label="solver gait")
        ax.set_title(f"{l.upper()}: side view of the claw path", fontsize=10)
        ax.set_xlabel("forward (mm)"); ax.set_ylabel("height above stance level (mm)"); ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(fontsize=8)
    fig.suptitle(f"The solver's designed gait vs the recorded fly (fly x{scale:.0f}, slowed to 2.02 s per step)", fontsize=12)
    fig.tight_layout()
    save(fig, "not_in_report/Results-A2_solver_vs_fly_all_legs.png" if all_legs else "Results-A2_solver_vs_fly.png")


# ---------------------------------------------------------------- Results, Part B
def scaled_fly_stills():
    names = [("normal", "fly as recorded"), ("big_slow", "170x bigger, 22x slower"),
             ("big_slow_robot_servos", "... with robot-strength actuators")]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for a, (n, t) in zip(ax, names):
        a.imshow(video_frame(os.path.join(O, "scaled_fly", f"{n}.mp4"), 0.5)); a.set_title(t, fontsize=11); a.axis("off")
    fig.suptitle("NeuroMechFly at the same moment: the body sits lower with robot-strength actuators", fontsize=12)
    save(fig, "Results-B1b_scaled_fly_stills.png")


def angle_copy(all_legs=False):
    model = mujoco.MjModel.from_xml_path(rex.MODEL_XML)
    data = mujoco.MjData(model)
    snip = rex.MotionSnippet()
    kp, fly_pts = snip.keypoints, snip.fwdkin_egoxyz
    n = fly_pts.shape[0]
    legs = ALL_LEGS if all_legs else ("lf", "lm", "lh")
    fig, axes = plt.subplots(len(legs), 5, figsize=(18, 3.5 * len(legs)), constrained_layout=True)
    for row, leg in enumerate(legs):
        sleg, suffix = rex.LEGS[leg]
        rk = rex.robot_keypoints_local(model, data, sleg, suffix)
        order = ["thc", "ctr", "fti", "titar", "tip"]
        fly_idx = [kp.index(k) for k in kp if k[0] == leg]
        joints = rex.ROBOT_JOINTS[leg[1]]
        adr = [model.joint(f"{j}_{suffix}").qposadr[0] for j in joints]
        lo = np.array([model.jnt_range[model.joint(f"{j}_{suffix}").id][0] for j in joints])
        hi = np.array([model.jnt_range[model.joint(f"{j}_{suffix}").id][1] for j in joints])
        use = [0, 1, 2] if leg[1] == "f" else [1, 2]
        q = np.clip(np.zeros(len(joints)), lo, hi)
        sol = []
        for k in range(n):
            target = rex.directions([rex.FLY_TO_ROBOT @ fly_pts[k, i] for i in fly_idx])

            def resid(x):
                data.qpos[:] = 0
                data.qpos[adr] = x
                mujoco.mj_kinematics(model, data)
                got = rex.directions([data.xmat[b].reshape(3, 3) @ p + data.xpos[b] for b, p in (rk[o] for o in order)])
                return np.concatenate([got[u] - target[u] for u in use])
            q = least_squares(resid, q, bounds=(lo - 1e-9, hi + 1e-9)).x
            sol.append(q.copy())
        sol = np.degrees(np.array(sol))
        li = snip.legs.index(leg)
        for ji, jt in enumerate(joints):
            ax = axes[row, ji]
            flyang = np.degrees(snip.joint_angles[:, li, snip.dofs_per_leg.index(rex.FLY_DOF_FOR[jt])])
            A = np.c_[flyang, np.ones(n)]
            (a, b), *_ = np.linalg.lstsq(A, sol[:, ji], rcond=None)
            r2 = 1 - np.sum((sol[:, ji] - A @ [a, b]) ** 2) / max(np.sum((sol[:, ji] - sol[:, ji].mean()) ** 2), 1e-12)
            ax.plot(flyang, sol[:, ji], ".", ms=2, alpha=0.5, color="#1f4e8c")
            xs = np.linspace(flyang.min(), flyang.max(), 10)
            ax.plot(xs, a * xs + b, "-", color="#c0392b", lw=1.5)
            ax.set_title(f"{leg.upper()} {jt} vs fly {rex.FLY_DOF_FOR[jt][2]}: R² = {r2:.2f}", fontsize=10)
            ax.set_xlabel("fly angle (deg)"); ax.set_ylabel("robot angle (deg)"); ax.grid(alpha=0.3)
        for ji in range(len(joints), 5):
            axes[row, ji].axis("off")
    fig.suptitle("Copying angles: the robot angle that points each segment the fly's way, against the fly's own angle "
                 "(one dot per frame, red = best straight line)", fontsize=12)
    save(fig, "not_in_report/Results-B2_angle_copy_all_legs.png" if all_legs else "Results-B2_angle_copy.png")


def servo_sweep():
    import csv
    rows = list(csv.DictReader(open(os.path.join(O, "servo_sweep_stage.csv"))))
    f = lambda r, k: float(r[k])
    mx = [r for r in rows if r["name"].startswith("MX") or r["name"] == "as built"]
    xm = [r for r in rows if r["name"].startswith("XM") or r["name"] == "as built"]
    ideal = [r for r in rows if r["name"] == "ideal"][0]
    import servo_stage_sweep as ss
    combos = [(dict(mx_kp=24, xm_kp=100), "MX 24 + XM 100"), (dict(mx_kp=32, xm_kp=100), "MX 32 + XM 100"),
              (dict(mx_kp=48, xm_kp=150), "MX 48 + XM 150")]
    comb = [ss.run((n, c, None)) for c, n in combos]           # None: the report's speed (22.2x)
    for r in comb:
        r["sink"] = (f(ideal, "height_mm") - r["height_mm"]) / f(ideal, "height_mm")
    panels = [("claw_mm", "M1 claw error, fly vs simulation (mm)", 1), ("track_worst_deg", "M4 worst joint, plan vs real (deg)", 1),
              ("sink", "M6 sink (%)", 100), ("at_limit_worst", "M5 worst joint, time at torque limit (%)", 100)]
    g = lambda r, key, base: (f(r, key) if r[key] else base) / base
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
    for ax, (k, title, mul) in zip(axes, panels):
        for d, c in ((0.41, "#1f4e8c"), (1.0, "#5b9bd5"), (2.0, "#a9c9ec")):
            rs = [r for r in mx if (float(r["mx_d"]) if r["mx_d"] else 0.41) == d or (r["name"] == "as built" and d == 0.41)]
            rs = sorted(rs, key=lambda r: g(r, "mx_kp", 8.4))
            ax.plot([g(r, "mx_kp", 8.4) for r in rs], [f(r, k) * mul for r in rs], "o-", color=c, label=f"MX-28 only, damping {d:g}")
        for d, c, mk in ((3.37, "#e8710a", "s--"), (6.7, "#f4b183", "s:")):
            rs = [r for r in xm if (float(r["xm_d"]) if r["xm_d"] else 3.37) == d or (r["name"] == "as built" and d == 3.37)]
            rs = sorted(rs, key=lambda r: g(r, "xm_kp", 49))
            ax.plot([g(r, "xm_kp", 49) for r in rs], [f(r, k) * mul for r in rs], mk, color=c, label=f"XM540 only, damping {d:g}")
        for r, (c, n) in zip(comb, combos):
            ax.plot(c["mx_kp"] / 8.4, r[k] * mul, "*", ms=14, color="#2ca02c", label="both stiffer (x = MX-28 multiple)" if n.startswith("MX 24") else None)
            if k == "claw_mm":
                ax.annotate(n, (c["mx_kp"] / 8.4, r[k] * mul), fontsize=7, xytext=(4, 4), textcoords="offset points")
        if k in ("claw_mm", "track_worst_deg", "sink"):
            ax.axhline(f(ideal, k) * mul, color="0.5", ls=":", label="ideal servos")
        ax.set_xlabel("gain / gain as built"); ax.set_title(title, fontsize=10); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7.5)
    fig.suptitle("Servo sweep on plan D, torque limits on (damping as built unless stated): more gain helps, more damping hurts, "
                 "stiffening both servo types does most", fontsize=11)
    fig.tight_layout()
    save(fig, "Results-B5b_servo_sweep.png")


def copies():
    for src, dst in [("scaled_fly/thorax_height.png", "Results-B1a_scaled_fly_height.png"),
                     ("mapping_problems/knee_test.png", "Results-B3b_knee_test.png"),
                     ("stance_check/stance_fly_vs_robot_force.png", "Appendix-stance_fly_vs_robot_force.png"),
                     ("report_figures/not_in_report/Results-B6d_stiffest_joints_rh.png", "Results-B6d_stiffest_joints_rh.png"),
                     ]:
        shutil.copy(os.path.join(O, src), os.path.join(OUT, dst))
        print("  ", dst, "(copy)")


def main():
    os.makedirs(OUT, exist_ok=True)
    if "--all-legs" in sys.argv[1:]:
        part_a(True)
        solver_vs_fly(True)
        angle_copy(True)
        return
    R0, fps, _ = plan_d()
    copies()
    if os.path.exists(PDF):
        abstract_and_methods(R0, fps)
    else:
        print("no dissertation PDF in part_a_model/: Abstract-1_three_bodies.png not redrawn")
    part_a()
    solver_vs_fly()
    scaled_fly_stills()
    servo_sweep()
    angle_copy()


if __name__ == "__main__":
    main()
