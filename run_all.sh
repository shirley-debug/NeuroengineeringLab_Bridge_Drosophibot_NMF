#!/bin/bash
# run_all.sh: reruns every computed step of the report, in the order of the replication guides.
# Run from flygym/:   bash shirley-testing/run_all.sh          (everything, about 4 minutes)
#                     bash shirley-testing/run_all.sh B        (only one part: A, B, C or figures)
#
# Not here, because they need other software or the robot (see the guides):
#   Part A steps 1-2: the Fusion 360 and MATLAB exports (their outputs are in part_a_model/)
#   Part C robot runs: run_robot.py, leg_test.py, servo_speed_test.py on the robot (their logs are in
#                      part_c_real_robot/logs/); this script only re-analyses those logs.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
S=shirley-testing
ONLY=${1:-all}
run() { echo; echo "=== $*"; $PY $S/"$@"; }
part() { [ "$ONLY" = all ] || [ "$ONLY" = "$1" ]; }
opt() { if [ -f "$S/$1" ]; then run "$@"; else echo; echo "=== $1: not in this copy (one-off diagram), skipped"; fi; }

if part A; then
# Part A: build the model (guide A, step 3-4). Each script reads the previous one's XML.
run part_a_model/build_full_fly.py                 # full_fly.xml: bodies, hinges, solver convention (about 30 s)
run part_a_model/apply_joint_limits.py             # full_fly_with_limits.xml
run part_a_model/add_viewer_keyframes.py           # full_fly_with_limits_and_keyframes.xml
run part_a_model/add_physical_props.py             # full_fly_physics.xml: masses, servos (torso fixed, no gravity)
run part_a_model/add_floor_and_gravity.py          # full_fly_physics_gravity.xml: free body, floor, gravity
# Part A: validate against the BRDF-Solver gait (Results A1) and compare it with the fly (A2)
run part_a_model/gait_playback.py --check          # A1, in the air
run part_a_model/standing_test.py                  # A1, standing
run part_a_model/walk_test.py                      # A1, walking
run part_a_model/walk_test.py --ideal              # A1, walking with ideal servos (distance per cycle)
run part_b_retargeting/fly_stance.py               # the fly's stance (NeuroMechFly ground force); A2 and all of Part B use it
run part_a_model/compare_solver_vs_fly.py          # A2: designed gait vs the fly
fi

if part B; then
# Part B: retargeting a fly walk (guide B). Later steps read what earlier ones write.
run part_b_retargeting/fly_stance.py               # the fly's stance (again here, so Part B also runs on its own)
run part_b_retargeting/scaled_fly_replay.py        # B2: NeuroMechFly made robot-sized and robot-slow
run part_b_retargeting/compare_mappings.py         # B4: AnimatLab vs CAD points (also writes the QuickIK body plan)
run part_b_retargeting/test_mapping_problems.py    # B4: problems 1-3
run part_b_retargeting/compare_ik.py               # B5: runs A-D (+ knee check); writes plan D
run part_b_retargeting/test_floor_quickik2.py      # B5: run E (claw on the floor)
run part_b_retargeting/fly_stance.py               # again, now plan D exists: fly-vs-robot stance (B6 figure)
run part_b_retargeting/servo_stage.py              # B6: ideal vs as built (and the torque-limit test)
run part_b_retargeting/servo_stage_sweep.py        # B6: gain x damping sweep
run part_b_retargeting/servo_stiff_stage.py        # B6: ideal, as built, stiffest (Table B6)
fi

if part C; then
# Part C: the simulation side of the real-robot work (guide C), in the order it was done
# C1: plan_D_slow22.2.csv is NOT re-exported: the kept file is the one the speed test played (2026-11-30).
#     It came from an earlier plan D (middle and hind legs up to 1.7 deg off); re-exporting gives CTr peaks
#     3.88 / 3.65 rad/s instead of the report's 3.92 / 3.72. The 30x and 40x files re-export unchanged.
run part_c_real_robot/export_plan.py --slow 30     # C1/C2: plan D at 30x (speed test, leg tests)
run part_c_real_robot/export_plan.py --slow 40     # C1: plan D at 40x (speed test)
run part_b_retargeting/servo_stiff_stage.py --slow 30                  # C1: the stiffest setting at 30x
run part_b_retargeting/servo_stage_sweep.py --mx-fixed 19.8 --slow 30  # C2: XM540 gain with the MX-28 at P 2000
run part_c_real_robot/knee48_stage.py              # C3/C4: plan D re-solved with the hind knee >= -48 deg, simulated with the real settings
run part_c_real_robot/export_plan.py --knee48 --slow 30   # C3: the plan the robot walks (plan_D48_slow30.csv)
# re-analyse the robot logs (C1-C4)
for log in $S/part_c_real_robot/logs/*.csv; do
  case "$log" in *speedtest*) continue;; esac       # speed-test logs: numbers are printed by servo_speed_test.py on the robot
  run part_c_real_robot/analyze_robot_log.py "$log"
done
run part_c_real_robot/plot_robot_vs_sim.py $S/part_c_real_robot/logs/plan_D48_slow30_floor_all22_stiff_2026-12-07_175318.csv
run part_c_real_robot/plot_robot_vs_sim.py $S/part_c_real_robot/logs/plan_D48_slow30_floor_all22_stiff_2026-12-07_165516.csv --report  # C4 table and figure
run part_c_real_robot/plot_robot_vs_sim.py $S/part_c_real_robot/logs/plan_D48_slow30_floor_all22_stiff_2026-12-14_145922.csv           # sandpaper runs, per leg
run part_c_real_robot/plot_robot_vs_sim.py $S/part_c_real_robot/logs/plan_D48_slow30_floor_all22_stiff_2026-12-14_151032.csv
run part_c_real_robot/plot_sandpaper.py            # C3: the sandpaper walk's figure and numbers (+ all 22 servos, report_figures/not_in_report/)
run part_c_real_robot/friction_test.py             # C4: the robot's plan in simulation at seven floor frictions
run part_c_real_robot/servo_options_test.py        # C4: why servos stick (joint friction, weaker MX-28, grippier floor)
run part_c_real_robot/failure_analysis.py          # Results C3: why different servos fail on each floor
run part_c_real_robot/plot_failures.py             # Results C3: zoomed views of the joints that fail
run part_c_real_robot/make_robot_video.py         # video: NeuroMechFly, simulated robot, robot on the lab floor, robot on sandpaper (needs media/)
run tools/motor_id_map.py                          # Methods C: the servo IDs on the robot model
fi

if part figures; then
# Report figures (into outputs/report_figures/, under the names main.tex uses)
opt report/figure_build_steps.py                   # Methods A1 build steps (diagram; not in the GitHub copy)
opt report/figure_methods_pipeline.py              # Methods overview (diagram; not in the GitHub copy)
opt report/figure_pipeline.py                      # Methods B pipeline (diagram; not in the GitHub copy)
run report/part_a_walk_figure.py                   # Results A1 walking, left hind leg
run report/part_a_walk_figure.py --all-legs        # the same for all six legs, into report_figures/not_in_report/
run report/figure_plan_points.py                   # B4, B5 claw figures
run report/figure_claw_xyz.py                      # B6 claw x/y/z, all legs
run report/figure_servo_joints.py --all-legs       # B6 joints per leg, into report_figures/not_in_report/ (the report uses RH)
run report/figure_stage_summary.py                 # B4, B5, B6 all-legs bar charts
run report/figure_joint_grid.py                    # B4, B5, B6 joint grids
run report/report_figures.py                       # abstract, A1 air, A2, B2, B3 angle copy, sweep, copies
run report/report_figures.py --all-legs            # A1 air, A2 and B3 angle copy with all six legs, into report_figures/not_in_report/
run report/report_tables.py                        # Methods A tables: masses and servo values (printed)
fi
echo "ALL DONE"
