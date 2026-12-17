"""
solver_convention.py

Helper for build_full_fly.py (imported, not run directly). Finds, for every
joint, the axis direction and zero that make the model use the BRDF-Solver's
joint-angle convention, so a solver angle can be sent to the model unchanged.

INPUTS
  - a compiled MuJoCo model of the robot in its CAD pose, with every hinge on
    axis +z of its body and ref = 0 (build_full_fly.py's first pass)
  - solver_kinematics.mat: the solver's own forward kinematics
    (leg.computeJacobian) for every gait frame: joint points and foot tip
  - gait_angles/<leg>.csv: the joint angles of those frames

METHOD
  In the first-pass model, qpos = q rotates a joint by q about +z away from
  the CAD pose. For each leg we fit
      q = sign * solver_angle + offset          (per joint)
  with sign = +1 or -1 and offset a constant, by least squares over all gait
  frames, so that
    - the model's tarsus tip (the tip vertex farthest from the FTi joint)
      lands on the solver's foot point (TarTip), and
    - each solver joint point lies on the model's matching joint axis (the
      two models put a joint at different points along its axis).
  One translation between the solver's body frame and the model's is fitted
  with it. Every sign combination is tried (8 per mid/hind leg, 32 per front
  leg) and the lowest RMS error wins.

  Frames: solver X forward, Y up, Z right -> model y forward, z up, x right.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import itertools
import numpy as np
import scipy.io as sio
import mujoco
from scipy.optimize import least_squares

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# The fit uses the uniform-floor run. Joint directions and zeros are properties of
# the joints, so the per-leg-floor run gives the same convention (same robot).
from gait_versions import solver_kinematics_mat, gait_angles_dir
SOLVER_MAT = solver_kinematics_mat("uniform")
GAIT_DIR = gait_angles_dir("uniform")

# solver leg -> model leg suffix (x < 0 is the robot's left)
LEGS = {"LH": "hind1", "RH": "hind2", "LM": "mid1", "RM": "mid2",
        "LF": "frontL", "RF": "frontR"}
# solver joint order, proximal to distal (gait CSV columns and
# computeJacobian joint points). ThC on mid/hind is the immobile AnimatLab
# coxa; TiTar is fixed on the robot; TarTip is the foot point.
SOLVER_ORDER = {"mid_hind": ["ThC", "CTr", "TrF", "FTi", "TiTar", "TarTip"],
                "front": ["ThC1", "ThC3", "CTr", "TrF", "FTi", "TiTar", "TarTip"]}
NOT_IN_MODEL = {"ThC", "TiTar", "TarTip"}
P = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])   # solver axes -> model axes


def _tip_in_tibia(model, data, suffix):
    """Tarsus-tip vertex farthest from the FTi joint, in the tibia body frame."""
    mujoco.mj_resetData(model, data)
    mujoco.mj_kinematics(model, data)
    mesh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, f"{suffix}_tarsus_tip")
    g = int(np.where((model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
                     & (model.geom_dataid == mesh))[0][0])
    a, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    world = model.mesh_vert[a:a + n] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
    j = model.joint(f"FTi_{suffix}").id
    tip = world[np.argmax(np.linalg.norm(world - data.xanchor[j], axis=1))]
    b = model.jnt_bodyid[j]
    return data.xmat[b].reshape(3, 3).T @ (tip - data.xpos[b]), b


def _fit_leg(model, data, leg, solver):
    suffix = LEGS[leg]
    order = SOLVER_ORDER["front" if leg.endswith("F") else "mid_hind"]
    moving = [jt for jt in order if jt not in NOT_IN_MODEL]
    cols = [order.index(jt) for jt in moving]
    theta = np.loadtxt(os.path.join(GAIT_DIR, f"{leg}.csv"), delimiter=",")[:, 1:][:, cols]
    joints = [model.joint(f"{jt}_{suffix}") for jt in moving]
    adr = [j.qposadr[0] for j in joints]
    jid = [j.id for j in joints]

    s = getattr(solver, leg)
    foot = s.foot @ P.T                                     # (frames, 3), m
    jpts = np.einsum("ij,tjk->tik", P, s.jointPts)           # (frames, 3, points)
    tip_local, tibia = _tip_in_tibia(model, data, suffix)
    nj = len(joints)

    def pose(signs, offs, k):
        data.qpos[:] = 0
        data.qpos[adr] = np.asarray(signs) * theta[k] + offs
        mujoco.mj_kinematics(model, data)

    def tip_world():
        return data.xmat[tibia].reshape(3, 3) @ tip_local + data.xpos[tibia]

    def residual(x, signs):
        offs, shift = x[:nj], x[nj:]
        r = []
        for k in range(len(theta)):
            pose(signs, offs, k)
            r.append(tip_world() - (foot[k] + shift))
            for jt, i in zip(moving, jid):
                v = jpts[k, :, order.index(jt)] + shift - data.xanchor[i]
                u = data.xaxis[i]
                r.append(v - np.dot(v, u) * u)
        return np.concatenate(r) * 1000             # mm

    results = []
    for signs in itertools.product([1, -1], repeat=nj):
        tips = []
        for k in range(len(theta)):
            pose(signs, np.zeros(nj), k)
            tips.append(tip_world())
        x0 = np.r_[np.zeros(nj), np.mean(np.array(tips) - foot, axis=0)]
        sol = least_squares(residual, x0, args=(signs,), max_nfev=300)
        results.append((np.sqrt(np.mean(sol.fun ** 2)), signs, sol.x))
    results.sort(key=lambda t: t[0])
    rms, signs, x = results[0]
    fit = {f"{jt}_{suffix}": (int(sg), float(off)) for jt, sg, off in zip(moving, signs, x[:nj])}
    return fit, rms, results[1][0], x[nj:]


def fit_solver_convention(model):
    """Returns ({joint_name: (sign, offset_rad)}, report_lines) for every leg
    whose joints exist in the model. q_first_pass = sign * solver + offset."""
    if not os.path.exists(SOLVER_MAT):
        raise FileNotFoundError(
            f"{os.path.basename(SOLVER_MAT)} not found. Export it from MATLAB first "
            f"(replication guide, Step 2).")
    solver = sio.loadmat(SOLVER_MAT, squeeze_me=True, struct_as_record=False)["S"]
    data = mujoco.MjData(model)
    names = {model.joint(j).name for j in range(model.njnt)}
    out, report = {}, []
    for leg, suffix in LEGS.items():
        if f"FTi_{suffix}" not in names:
            report.append(f"  {leg}: not in model, skipped")
            continue
        fit, rms, runner_up, shift = _fit_leg(model, data, leg, solver)
        out.update(fit)
        report.append(f"  {leg}: fit RMS {rms:4.1f} mm (next best sign choice {runner_up:4.1f} mm), "
                      f"solver->model shift {np.round(shift * 1000, 1)} mm")
    return out, report
