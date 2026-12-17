"""
gait_versions.py

Helper (imported, not run): where each BRDF-Solver gait's exports live.
See solver_runs/README.txt.

  uniform   solver_runs/uniform_floor/   every leg's floor at -0.19 m. For
            simulation (no gear play or flexing parts, so no pre-compensation).
            The default.
  per_leg   solver_runs/per_leg_floor/   hind -0.165, mid -0.190, front -0.180 m,
            pre-compensated for the physical robot's weight and gear play. Use on
            the real robot.
  fly_quickik_animatlab, fly_quickik_cad   solver_runs/fly_quickik_<points>/   NOT solver
            gaits: the fly recording through QuickIK 1 with the AnimatLab or the CAD robot points
            (written by compare_mappings.py). Only gait_angles/; a 44 s recording, not a cycle.
  fly_lsq_own   solver_runs/fly_lsq_own/   the fly recording through our least squares, run A
            (retarget_fly_recording.py, called by compare_ik.py).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(PATHS.PART_A, "solver_runs")
GAITS = {"uniform": "uniform_floor", "per_leg": "per_leg_floor",
         "fly_quickik_animatlab": "fly_quickik_animatlab", "fly_quickik_cad": "fly_quickik_cad",
         "fly_lsq_own": "fly_lsq_own"}
SOLVER_GAITS = ["uniform", "per_leg"]       # have kinematics + rest pose exports
DEFAULT_GAIT = "uniform"
# keyframe in full_fly_physics_gravity.xml holding each gait's standing pose
STANDING_KEYFRAME = {"uniform": "standing", "per_leg": "standing_per_leg",
                     "fly_spotlight": "standing", "fly_quickik": "standing",
                     "fly_own_base": "standing", "fly_quickik_animatlab": "standing",
                     "fly_quickik_cad": "standing", "fly_lsq_floor": "standing", "fly_lsq_own": "standing", "fly_lsq_titar3": "standing", "fly_lsq_knee3": "standing",
                     "fly_quickik2_cad": "standing", "fly_lsq_stance": "standing"}


def run_dir(gait=DEFAULT_GAIT):
    if gait not in GAITS:
        raise ValueError(f"Unknown gait '{gait}'. Choose from {list(GAITS)}.")
    return os.path.join(RUNS_DIR, GAITS[gait])


def gait_angles_dir(gait=DEFAULT_GAIT):
    return os.path.join(run_dir(gait), "gait_angles")


def solver_kinematics_mat(gait=DEFAULT_GAIT):
    return os.path.join(run_dir(gait), "solver_kinematics.mat")


def solver_rest_pose_mat(gait=DEFAULT_GAIT):
    return os.path.join(run_dir(gait), "solver_rest_pose.mat")


def add_gait_argument(parser):
    parser.add_argument("--gait", choices=list(GAITS), default=DEFAULT_GAIT,
                        help="which gait: 'uniform' floor solver gait (simulation, "
                             "default), 'per_leg' floor solver gait (pre-compensated "
                             "for the physical robot), or 'fly_spotlight' (NeuroMechFly "
                             "fly recording retargeted onto the robot)")
