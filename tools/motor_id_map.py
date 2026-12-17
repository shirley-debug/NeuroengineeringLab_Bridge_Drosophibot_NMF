"""
motor_id_map.py: the robot model seen from above with all 22 servos labelled by ID.
Motor colours: orange = XM540 (CTr), blue = MX-28. Other parts are drawn faint so no motor is hidden.
Pose: first pose of plan_D48 (the pose the robot moves to before a walk).
    .venv/bin/python shirley-testing/tools/motor_id_map.py   ->  outputs/report_figures/Methods-C_motor_ids.png
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "part_c_real_robot")]
import project_paths as PATHS  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import mujoco
import numpy as np
import compare_ik as ci  # noqa: E402
from export_plan import ID_TO_JOINT  # noqa: E402

OUT = os.path.join(PATHS.OUTPUTS, "report_figures", "Methods-C_motor_ids.png")
W, H = 2000, 2000
MESH = {"CTr": "xm540", "TrF": "mx28_trf", "FTi": "mx28_fti", "ThC1": "mx28_thc1", "ThC3": "mx28_thc2"}
NAMES = {"CTr": "CTr", "TrF": "TrF", "FTi": "FTi (knee)", "ThC1": "ThC1", "ThC3": "ThC3"}
ORANGE, BLUE = (0.93, 0.49, 0.16), (0.16, 0.43, 0.80)

spec = mujoco.MjSpec.from_file(ci.MODEL_XML)
spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
m = spec.compile()
d = mujoco.MjData(m)
q0 = np.load(os.path.join(PATHS.OUTPUTS, "knee48", "sim_robot_settings_D48.npz"))["plan_c"][0]
for j, q in zip(ID_TO_JOINT, q0):
    d.qpos[m.joint(j).qposadr[0]] = np.radians(q)
mujoco.mj_forward(m, d)

geom = {}
for i, j in enumerate(ID_TO_JOINT):
    kind, leg = j.split("_")
    name = f"{leg}_{MESH[kind]}"
    geom[i] = next(g for g in range(m.ngeom) if m.geom_type[g] == 7 and m.mesh(m.geom_dataid[g]).name == name)
m.geom_matid[:] = -1
for g in range(m.ngeom):
    m.geom_rgba[g] = (0.62, 0.64, 0.67, 0.30)
    if m.geom_bodyid[g] == 0:
        m.geom_rgba[g, 3] = 0
for i, g in geom.items():
    m.geom_rgba[g] = (*(ORANGE if ID_TO_JOINT[i].startswith("CTr") else BLUE), 1)

cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = d.body("torso").xpos + np.array([0, -0.005, 0])
cam.distance, cam.azimuth, cam.elevation = 0.82, 90, -90            # straight down, front of the robot up
r = mujoco.Renderer(m, H, W)
r.update_scene(d, cam)
s = r.scene
s.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
s.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
s.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
img = r.render().copy()
r.enable_segmentation_rendering()
r.update_scene(d, cam)
seg = r.render()
back = seg[..., 0] < 0
img[back] = 255

c = s.camera[0]
pos = np.mean([s.camera[k].pos for k in (0, 1)], axis=0)
fwd, up = np.array(c.forward), np.array(c.up)
right = np.cross(fwd, up)
f = (H / 2) / np.tan(np.radians(m.vis.global_.fovy) / 2)


def px(p):
    v = p - pos
    z = v @ fwd
    return W / 2 + f * (v @ right) / z, H / 2 - f * (v @ up) / z


P = {i: np.array(px(d.geom_xpos[g])) for i, g in geom.items()}
fig, ax = plt.subplots(figsize=(13, 10.5))
ax.imshow(img)
groups = {"left": [("Left front leg", (12, 13, 14, 15, 16)), ("Left middle leg", (6, 7, 8)), ("Left hind leg", (0, 1, 2))],
          "right": [("Right front leg", (17, 18, 19, 20, 21)), ("Right middle leg", (9, 10, 11)), ("Right hind leg", (3, 4, 5))]}
for side, gs in groups.items():
    x = 60 if side == "left" else W - 60
    for (title, ids), y0 in zip(gs, (500, 1020, 1420)):
        ax.text(x, y0 - 62, title, ha="right" if side == "left" else "left", va="center", fontsize=12.5, fontweight="bold")
        for k, i in enumerate(sorted(ids)):
            col = ORANGE if ID_TO_JOINT[i].startswith("CTr") else BLUE
            y = y0 + 88 * k
            ax.text(x, y, f"{i}  {NAMES[ID_TO_JOINT[i].split('_')[0]]}", ha="right" if side == "left" else "left",
                    va="center", fontsize=12, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col, lw=1.8))
# badge offsets (pixels): CTr badges move out to the visible part of the motor; IDs 14 and 19 sit under
# 13 and 18 (ThC3), so their badges stand beside the leg with an arrow
SHIFT = {0: (-45, 0), 6: (-45, 0), 3: (45, 0), 9: (45, 0), 13: (-15, 15), 18: (15, 15)}
ARROW = {14: ((-5, -175), (0, -75)), 19: ((0, 190), (15, 88))}
for i, (b, tip) in ARROW.items():
    ax.annotate("", xy=P[i] + tip, xytext=P[i] + b, zorder=9,
                arrowprops=dict(arrowstyle="-|>", color="#1c1c1c", lw=2, shrinkB=0))
    P[i] = P[i] + b
for i, sh in SHIFT.items():
    P[i] = P[i] + sh
for i, p in P.items():
    ax.text(*p, str(i), color="white", fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=10,
            bbox=dict(boxstyle="circle,pad=0.22", fc="#1c1c1c", ec="white", lw=1))
ax.text(W / 2, 55, "FRONT", ha="center", fontsize=13, fontweight="bold")
ax.text(W / 2, H + 45, "BACK (computer side)", ha="center", fontsize=13, fontweight="bold")
ax.legend(handles=[Patch(color=ORANGE, label="XM540 (6 motors)"), Patch(color=BLUE, label="MX-28 (16 motors)")],
          loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False, fontsize=12)
ax.set_xlim(-330, W + 330); ax.set_ylim(H + 80, 0); ax.axis("off")
fig.savefig(OUT, dpi=170, bbox_inches="tight", facecolor="white")
print(OUT)
