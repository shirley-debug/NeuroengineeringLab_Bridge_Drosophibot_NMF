# outputs/: what is where

Everything here is written by the scripts (`run_all.sh` reruns them all). The folders are named after the
script or experiment that writes them, not after the report. This page maps them to the report.

- **The report's figures** are in `report_figures/`, under the names `main.tex` uses
  (`Results-A1a_…`, `Results-B4c_…`). That folder holds the report's figures and nothing else.
- **Related figures not in the report** are in `report_figures/not_in_report/`: where the report shows only
  some legs or joints, the same figure for every leg or joint. Each is named after the report figure it
  belongs to (`Results-A1b_designed_gait_walk_RF.png` goes with `Results-A1b_designed_gait_walk_LH.png`).
- **Per-leg figures** in the experiment folders: `joints_<leg>.png` (each joint's plan angle θ against its
  real angle θ′, and its torque) and `points_<leg>.png` (the five leg points: fly x, plan x_IK, simulation x′).
  Legs: `lf lm lh rf rm rh` (left/right, front/middle/hind).
- **Robot runs (Part C)** are not here: their figures are next to the logs, in
  `part_c_real_robot/logs/` (see the README there).

## By report section

The section names are the Results subsections. Some figure file names carry an older section number
(the B3 angle-copy figure is `Results-B2_…`, the B6 sweep is `Results-B5b_…`); go by this table.

| Report | What | Where | All legs? |
|---|---|---|---|
| A1, in the air | Model foot vs solver foot, no physics | `report_figures/Results-A1a_air_foot_paths.png` (left legs) | `not_in_report/Results-A1a_air_foot_paths_all_legs.png` |
| A1, walking | Designed gait walked with the servos as built | `report_figures/Results-A1b_designed_gait_walk_LH.png` (left hind; the hind legs have the largest foot error) | `not_in_report/Results-A1b_designed_gait_walk_<LEG>.png`, one per leg. Numbers for every joint are printed by `report/part_a_walk_figure.py` |
| A1, standing and walking numbers | Height, sink, distance per cycle | printed by `part_a_model/standing_test.py`, `walk_test.py` (no files) | yes, in the printout |
| A2 | Designed gait vs the fly | `solver_vs_fly/`, `report_figures/Results-A2_solver_vs_fly.png` (claw paths of the left legs; bars for all six) | `not_in_report/Results-A2_solver_vs_fly_all_legs.png` |
| B2 | NeuroMechFly scaled to robot size and speed | `scaled_fly/` (videos, thorax height) | whole body |
| Methods B1, B6 | The fly's stance from its ground force; fly vs robot stance (`stance_fly_vs_robot_force.png`) | `stance_check/` | yes |
| B3 | Copying joint angles | `report_figures/Results-B2_angle_copy.png` (left legs) | `not_in_report/Results-B2_angle_copy_all_legs.png` |
| B4 | Keypoint mapping: AnimatLab vs CAD points | `compare_mappings/` (`joints_*`, `points_*`, `summary.csv`, videos) | yes |
| B4 | Problems 1–3 (missing joint, floor) | `mapping_problems/` (`knee_test.png`: middle and hind legs, the ones the test is about) | yes, in `results.csv` |
| B5 | Inverse kinematics, runs A–E; **plan D** is `quickik2_claw3_dofs.npz` | `compare_ik/` (`joints_*`, `points_*`, `summary.csv`, the plans `*_dofs.npz`) | yes |
| B6 | Servos as built | `servo_current/` | yes |
| B6 | Gain × damping sweep | `servo_sweep_stage.csv`, `report_figures/Results-B5b_servo_sweep.png` | whole robot |
| B6 | Stiffest setting | `servo_stiff/`; report figure `report_figures/Results-B6d_stiffest_joints_rh.png` (right hind) | `not_in_report/Results-B6d_stiffest_joints_<leg>.png` |
| C1, C2 | The stiffest setting at 30× and 40× slower; XM540 gain with the MX-28 at P 2000 | `servo_stiff_slow30/`, `servo_stiff_slow40/`, `servo_sweep_stage_mx19.8_slow30.csv` | yes |
| C3, C4 | Plan D re-solved with the hind knees ≥ −48° (**plan D48**, the one the robot walks) and its simulation with the robot's settings | `knee48/` (`quickik2_claw3_knee48_dofs.npz`, `summary.csv`, `sim_robot_settings_D48.npz`) | yes |
| C3 | Sandpaper vs lab floor | `report_figures/Results-C3_sandpaper.png` (the four joints the text discusses) | `not_in_report/Results-C3_sandpaper_all_joints.png` (all 22 servos) |
| C3 | Why these joints fail (zoomed views with stance and load) | `report_figures/Results-C3_failures.png` | — (the five joints that fail; all servos: row above) |
| C4 | Robot vs simulation | `report_figures/Results-C4_robot_vs_sim.png` (five joints around 19 s) | `not_in_report/Results-C4_robot_vs_sim_<leg>.png`, one per leg, whole walk (the same for every robot run: `part_c_real_robot/logs/<run>_vs_sim_<leg>.png`) |
| C4 | Floor friction and servo tests in simulation | `knee48/friction_test.csv`, `knee48/servo_options_test.csv` | yes |
| C3, C4 | Video of the final walk, all 30× slower than the fly: NeuroMechFly replaying the fly, the simulated robot (flat floor, friction 1.0), the robot on the lab floor, the robot on sandpaper (`part_c_real_robot/make_robot_video.py`) | `videos/robot_vs_sim_floor_sandpaper.mp4`, `videos/nmf_fly_slow30.mp4`, `videos/sim_final_walk.mp4` (not in the GitHub copy) | — |

## Other folders

| Folder | Content |
|---|---|
| `slide_figures/` | Simplified figures for the presentation (not in the GitHub copy) |

## Every report figure and the script that draws it

Run from `flygym/` with `.venv/bin/python shirley-testing/<script>`. `run_all.sh figures` runs them all, after
parts A–C. Not drawn by code: the photos (`*.jpg`), the EPFL logo, the MuJoCo viewer screenshot, the
hand-drawn leg diagram (Methods B2; part 1 uses a drawing from the dissertation) and the Gantt chart
(made for the presentation, `report/final_presentation/make_figures.py`).

| Report figure (`report_figures/`) | Script |
|---|---|
| `Abstract-1_three_bodies.png` | `report/report_figures.py` (needs the dissertation PDF in `part_a_model/`, not in the GitHub copy) |
| `Methods-0_pipeline.png` | `report/figure_methods_pipeline.py` (diagram; script not in the GitHub copy) |
| `Methods-A1_build_steps.png` | `report/figure_build_steps.py` (diagram; script not in the GitHub copy) |
| `Methods-A1_mujoco_screenshot.png` | none: a screenshot of the MuJoCo viewer |
| `Methods-B_pipeline.png` | `report/figure_pipeline.py` (diagram; script not in the GitHub copy) |
| `Methods-B2_five_points_and_joints.png` | none: drawn by hand |
| `Methods-C_motor_ids.png` | `tools/motor_id_map.py` |
| `Results-A1a_air_foot_paths.png`, `Results-A2_solver_vs_fly.png` | `report/report_figures.py` |
| `Results-A1b_designed_gait_walk_LH.png` | `report/part_a_walk_figure.py` |
| `Results-B1a_scaled_fly_height.png` | `part_b_retargeting/scaled_fly_replay.py` (copied by `report/report_figures.py`) |
| `Results-B1b_scaled_fly_stills.png`, `Results-B2_angle_copy.png`, `Results-B5b_servo_sweep.png` | `report/report_figures.py` |
| `Results-B3b_knee_test.png` | `part_b_retargeting/test_mapping_problems.py` (copied by `report/report_figures.py`) |
| `Results-B4a_mapping_claw_all_legs.png`, `Results-B5_ik_claw_all_legs.png` | `report/figure_plan_points.py` |
| `Results-B4c_mapping_all_legs.png`, `Results-B5_ik_all_legs.png`, `Results-B6e_stiffest_all_legs.png` | `report/figure_stage_summary.py` |
| `Results-B4d_joint_grid.png`, `Results-B5c_joint_grid.png`, `Results-B6g_joint_grid.png` | `report/figure_joint_grid.py` |
| `Results-B6d_stiffest_joints_rh.png` | `report/figure_servo_joints.py --all-legs` (copied by `report/report_figures.py`) |
| `Results-B6f_claw_xyz_all_legs.png` | `report/figure_claw_xyz.py` |
| `Appendix-stance_fly_vs_robot_force.png` | `part_b_retargeting/fly_stance.py` (copied by `report/report_figures.py`) |
| `Results-C3_sandpaper.png` | `part_c_real_robot/plot_sandpaper.py` |
| `Results-C3_failures.png` | `part_c_real_robot/plot_failures.py` |
| `Results-C4_robot_vs_sim.png` | `part_c_real_robot/plot_robot_vs_sim.py <floor log> --report` |
| `Management-gantt.png` | none (see above) |
| `not_in_report/*` | `report/part_a_walk_figure.py --all-legs`, `report/report_figures.py --all-legs`, `report/figure_servo_joints.py --all-legs`, `part_c_real_robot/plot_sandpaper.py`, `part_c_real_robot/plot_robot_vs_sim.py … --report` |
