# Replication Guide, Part B: Retargeting a Fly Walk

Last updated 2026-12-17. Code: https://github.com/shirley-debug/NeuroengineeringLab_Bridge_Drosophibot_NMF (setup in its README).

## What Part B does

Part B replays a recorded fly walk on the MuJoCo model of Drosophibot II built in Part A. It turns the fly's leg movement into joint angles for the robot (retargeting), plays them in simulation and measures where the replay falls short. Each step has a choice, tested one at a time with everything else fixed: the keypoint mapping (B4), the inverse kinematics (B5) and the servo settings (B6). Each step keeps the best choice of the one before.

Part B gives the report's Methods B1–B6 and Results B2–B6. Its result, plan D on the stiffest servo setting tested, is what Part C plays on the real robot. This guide lists only the final steps, in the order to run them. Earlier attempts are listed at the end (Other tests). The other guides: [Part A guide](A_model.md) (the model) and [Part C guide](C_real_robot.md) (the real robot).

**Quick rerun.** Every step below runs with one command, from `flygym/` (a few minutes):

```bash
bash shirley-testing/run_all.sh B
```

Then `bash shirley-testing/run_all.sh figures` redraws the report figures. Part B needs the Part A model (`part_a_model/full_fly_physics_gravity.xml`), which is in the repository; rerun Part A only if the model changes.

## Before you start

**Folders.** The same layout as the Part A guide. Part B's scripts are in `shirley-testing/part_b_retargeting/`, and everything they write goes to `shirley-testing/outputs/`. Run every script from `flygym/` with `.venv/bin/python`.

**Two Python environments.**

- `flygym/.venv`: flygym, mujoco, numpy, scipy, pandas, matplotlib. Runs every script, and QuickIK 1, which comes with flygym.
- `FlyRobotics/quickik2/.venv`: QuickIK 2. It is the lab's repository `github.com/NeLy-EPFL/quickik`, branch `solver-api-redesign2` (commit 970b700), with its Python bindings built into this environment (`cd python && maturin develop --release`, see its README). The scripts call it through `part_b_retargeting/quickik/solve_quickik2.py`. If it sits elsewhere, change `QUICKIK2_PY` in `shirley-testing/project_paths.py`.

**Fly data.** The NeuroMechFly Spotlight recording used in flygym's replay example: a fly walking freely on flat ground, 2 s at 330 frames per second (660 frames), 5 tracked points per leg (`rawpred_egoxyz`). flygym provides it; nothing to download.

## Settings used everywhere

Every step uses these values. Change one and every number in the report moves.

| Setting | Value | Why | In the code |
|---|---|---|---|
| Length scale | ×170 = robot middle lower leg 200.6 mm / fly middle lower leg 1.181 mm (knee → tibia–tarsus → claw) | The robot's femur includes its long trochanter, so the lower leg is used | `keypoints_cad.SCALE` |
| Time scale | ×22.2 = 2.02 s robot step / 0.091 s fly step | The designed gait's step period | `compare_mappings.ROBOT_STEP_S`, `FLY_STEP_S` |
| Robot points | Five per leg on the CAD hinges (chosen in B4) | Points on the real hinges | `keypoints_cad.robot_keypoints` |
| Targets | Points 2–5 of each leg, measured from that leg's own base; body held still | As in the dissertation's kinematic analysis | `compare_mappings.retarget` |
| Plan smoothing | Savitzky–Golay over 0.03 s of fly time, order 3, then within the joint limits | Removes tracking noise | `compare_mappings.SMOOTH_WINDOW_S` |
| Fly's stance | NeuroMechFly replaying the clip: ground force on each tarsus, smoothed (σ 2 ms); down above 5% of body weight, up again below 2.5%, pieces under 6 ms removed | The recording has no contact data | `fly_stance.py` |
| Robot's stance | The same rule on the robot's own ground force and weight | One rule for both bodies | `compare_mappings.filtered_stance` |
| Fly's floor | Median plane through the fly's stance claws | Not pulled up by lifted claws | `compare_mappings.fit_floor` |
| IK, plan D (chosen in B5) | QuickIK 2; points 2–4 weight 1, claw 3; pull to the standing pose 0.001; up to 50 steps |  | `compare_ik.py`, `quickik/solve_quickik2.py` |
| Ideal servos | Gain 420 (MX-28) and 2450 (XM540) N·m/rad, damping 4.0 and 19.8 N·m·s/rad, no torque limit | Isolates the retargeting | `compare_mappings.SERVOS["perfect"]` |
| Servos as built | MX-28 8.4 N·m/rad, 0.41 N·m·s/rad, 2.5 N·m; XM540 49, 3.37, 10.6 | Part A | `compare_mappings.MODEL` |
| Stiffest setting tested (chosen in B6) | MX-28 48, XM540 150 N·m/rad, damping as built |  | `servo_stiff_stage.STIFF` |
| Simulation | Stand 3 s, blend over 1 s into the plan's first pose, then play the plan; sampled every 10 ms | As Part A's walking test | `compare_mappings.SETTLE_S`, `BLEND_S`, `SAMPLE_S` |

**Metrics.** Every step is scored on the same six (report Methods B1): M1 point positions, M2 floor contact, M3 leg plane, M4 joint tracking, M5 torque, M6 whole body (sink, drift, forward travel). They compare three versions of each quantity: the fly target x, the plan (x_IK, θ) and the simulation (x′, θ′). `compare_mappings.py` computes them for every step.

## Step 1: The fly's stance

```bash
.venv/bin/python shirley-testing/part_b_retargeting/fly_stance.py
```

Replays the clip in NeuroMechFly and reads when each foot is down from its ground force (rule above). Writes `outputs/stance_check/nmf_stance.npz`. Every later step reads it: the grey bands in the figures and every contact number. It also reruns the replay without foot adhesion. Expected: NeuroMechFly's hind feet are down 81–96% of the clip (80–94% without adhesion), so the hind legs' contact numbers are less reliable.

## Step 2: Scale the fly (B2)

```bash
.venv/bin/python shirley-testing/part_b_retargeting/scaled_fly_replay.py
```

Asks whether a robot-sized, robot-slow fly still walks. A body scaled ×170 and slowed ×22 moves like the original, except that gravity is 22²/170 = 2.9 times stronger relative to its inertia. So the script replays NeuroMechFly normally and with gravity ×2.9: with its own actuators, and with actuators as weak as the robot's MX-28s (gain × 8.4/43), with and without adhesion. Writes `outputs/scaled_fly/` (`thorax_height.png` and one video per variant). Expected: the scaled fly walks with its body 10% lower with its own actuators, 40% lower with robot-strength ones.

## Step 3: Try copying the joint angles (B3)

Drawn by `report/report_figures.py` (function `angle_copy`), with the report figures (Step 8). For each robot joint, it finds the angle that points the robot's segment the fly's way, then fits robot angle = a × fly angle + b. Expected, left legs: R² 0.89–1.00 for the pitch joints except the middle CTr (0.73); 0.20–0.79 for the TrF roll; 0.08 for the front ThC3 yaw. So from Step 4 on, positions are matched instead of angles.

## Step 4: Choose the keypoint mapping (B4)

```bash
.venv/bin/python shirley-testing/part_b_retargeting/compare_mappings.py
.venv/bin/python shirley-testing/part_b_retargeting/test_mapping_problems.py
```

**`compare_mappings.py`** retargets the fly with two point definitions: the AnimatLab points (from the solver's simplified leg model) and the CAD points (on the model's real hinges, `keypoints_cad.py`). Both use QuickIK 1 with all weights 1, the body held still, and ideal servos. It scores both on M1–M5. It also writes the QuickIK body plans (`body_plan_cad.json`) that Step 5 uses. Writes `outputs/compare_mappings/` and `part_a_model/solver_runs/fly_quickik_cad/`, `fly_quickik_animatlab/`.

This file is also the shared library of Part B: fly points, retargeting, servo settings, simulation, stance, floor, metrics and the standard figures. Every later script imports it.

Expected, all six legs:

- Claw 8–21 mm from the fly's in simulation, with either mapping.
- Middle and hind coxa–femur point: CAD 4–7 mm, AnimatLab 20–29 mm. Knee: middle 53 against 41 mm, hind 89–91 against 68–72 mm.
- Leg plane off by 2–6° (front), 21–27° (middle), 33–47° (hind).
- Foot down in the fly's stance: 69–71% (front), 98–100% (middle), 50–59% (hind). Middle feet drag in 25–38% of the fly's swing.
- Torque: the CTr needs 3–6 N·m; the MX-28 joints are over their limit 1.9% of the joint-time.

**`test_mapping_problems.py`** tests the three problems the report names. Writes `outputs/mapping_problems/` (`results.csv`, `knee_test.png`).

- Problem 1, knees: adds the missing body–coxa joint to the middle and hind legs, in the IK only. One hinge: knee 53–91 → 16–19 mm, leg plane 26–47° → 4–11°. Three hinges: 13–19 mm and 2–4°.
- Problem 2, floor contact: the planned claw height is already 4–17 mm off the fly's. Counting a foot as down within 5 mm adds about 7 points, on the hind legs only.
- Problem 3, torque: on a slippery floor, time over the limit drops from 1.9% to 0.7%, and the FTi needs 2.4 instead of 4.5 N·m. Standing on six feet needs at most 3.2 N·m.

Choice: the CAD points.

## Step 5: Choose the IK (B5)

```bash
.venv/bin/python shirley-testing/part_b_retargeting/compare_ik.py
.venv/bin/python shirley-testing/part_b_retargeting/test_floor_quickik2.py
```

**`compare_ik.py`** runs four IKs on the same targets (CAD points, body held, ideal servos):

- A: our least squares, claw weight 3. It calls `retarget_fly_recording.py --keypoints raw --method own-base --out-gait fly_lsq_own`, which writes `part_a_model/solver_runs/fly_lsq_own/`.
- B: QuickIK 1, all weights 1.
- C: QuickIK 2, all weights 1 (in its own environment).
- D: QuickIK 2, claw weight 3.

It writes `outputs/compare_ik/`. The most important file is `quickik2_claw3_dofs.npz`: **plan D, which every later step reads.** Expected: B and C identical (0.00°); planned claw A 5–9 mm, C 9–20 mm, D 6–12 mm; foot down in the fly's stance D 78%, C 75%; joint tracking within 0.6° in every run.

**`test_floor_quickik2.py`** runs E: plan D with each stance claw target moved onto the floor (claw weight 30 in stance). Writes `quickik2_claw3_floortarget30_dofs.npz` and `floor_summary.csv`. Expected: stance claws 1.0 mm from the floor (D: 9.5 mm); foot down 84% (D: 78%); 3.7 feet down at once (D: 3.5, fly 4.2); claw 10–15 mm from the fly's (D: 6–12 mm).

Choice: plan D.

## Step 6: The fly against the robot, by ground force

```bash
.venv/bin/python shirley-testing/part_b_retargeting/fly_stance.py
```

Run it again now that plan D exists. This time it also plays plan D on the stiffest servos and reads the robot's stance by the same rule. Writes `stance_check.csv` and `stance_fly_vs_robot_force.png` in `outputs/stance_check/` (the stance figure in Results B6). Expected: robot and fly agree on stance 83–92% of the time per leg.

## Step 7: Choose the servo settings (B6)

```bash
.venv/bin/python shirley-testing/part_b_retargeting/servo_stage.py
.venv/bin/python shirley-testing/part_b_retargeting/servo_stage_sweep.py
.venv/bin/python shirley-testing/part_b_retargeting/servo_stiff_stage.py
```

**`servo_stage.py`**: plan D on ideal servos and on the servos as built, then as built with the torque limits removed. Writes `outputs/servo_current/`. Expected: worst joint per leg 3.1–4.5° (front) and 5.2–7.5° (middle, hind); claw 7–13 → 25–37 mm; leg plane changes at most 6°; hind feet drag in 31–48% of the fly's swing; sink 10.7%. Without torque limits: the same (4.0° mean, 7.5° worst, sink 10.7%).

**`servo_stage_sweep.py`**: the three-step sweep (MX-28 gain 8.4–48 × damping 0.41, 1, 2; XM540 gain 49–150 × damping 3.37, 6.7; then both stiffer together). Runs in parallel. Writes `outputs/servo_sweep_stage.csv`. Expected: MX-28 48 alone, sink 5.9% and claw 19 mm; XM540 150 alone, 8.5% and 26 mm; both, 3.1% and 14 mm with the worst joint at 1.8°. More damping makes the worst joint lag 9–11°.

**`servo_stiff_stage.py`**: ideal, as built and the stiffest setting (48 / 150). Writes `outputs/servo_stiff/` (`summary.csv`, `whole_body.csv`). These are the numbers of Table B6:

|  | Ideal | As built | Stiffest |
|---|---|---|---|
| Claw from the fly's (mm) | 10 | 32 | 14 |
| Worst joint, plan vs real (°) | 0.5 | 7.5 | 1.8 |
| Foot down in the fly's stance | 78% | 96% | 88% |
| Feet down at once (fly 4.2) | 3.5 | 4.5 | 4.0 |
| Hind feet dragging in the fly's swing | 0% | 39% | 2% |
| Sink | 0 | 10.7% | 3.1% |
| Worst joint at its torque limit | – | 2% | 6% |

Choice: plan D on the stiffest setting. Part C starts from here. `servo_stiff_stage.py --slow 30` and `servo_stage_sweep.py --mx-fixed 19.8 --slow 30` are Part C runs (see the Part C guide).

## Step 8: Report figures from Part B

```bash
bash shirley-testing/run_all.sh figures
```

Writes every report figure into `outputs/report_figures/`, under the names `main.tex` uses. Copy them into Overleaf's `image/` folder (local copy: `report/report_latex/image/`).

**Figures not in the report.** Where a report figure shows only some legs or joints, the same figure for every leg or joint is in `outputs/report_figures/not_in_report/`, named after the report figure it belongs to (list in `outputs/README.md`). For Part B: `Results-B2_angle_copy_all_legs.png` (all six legs; the report shows the left legs) and `Results-B6d_stiffest_joints_<leg>.png` (one per leg; the report shows the right hind).

The Part B figures:

| Report | File | Made by (in `report/` unless noted) |
|---|---|---|
| Abstract, the three bodies | `Abstract-1_three_bodies.png` | `report_figures.py` (needs the dissertation PDF in `part_a_model/`, not in the GitHub copy; skipped without it) |
| Methods B pipeline | `Methods-B_pipeline.png` | `figure_pipeline.py` (diagram; script not in the GitHub copy) |
| Methods B3, five points and joints | `Methods-B2_five_points_and_joints.png` | Drawing, image only (copied by `report_figures.py`) |
| B2, scaled fly height | `Results-B1a_scaled_fly_height.png` | `part_b_retargeting/scaled_fly_replay.py` (copied by `report_figures.py`) |
| B2, scaled fly stills | `Results-B1b_scaled_fly_stills.png` | `report_figures.py` |
| B3, angle copy | `Results-B2_angle_copy.png` | `report_figures.py` |
| B4, all legs | `Results-B4c_mapping_all_legs.png` | `figure_stage_summary.py` |
| B4, claw | `Results-B4a_mapping_claw_all_legs.png` | `figure_plan_points.py` |
| B4, knee test | `Results-B3b_knee_test.png` | `part_b_retargeting/test_mapping_problems.py` (copied by `report_figures.py`) |
| B4, B5, B6 joint grids | `Results-B4d_joint_grid.png`, `Results-B5c_joint_grid.png`, `Results-B6g_joint_grid.png` | `figure_joint_grid.py` |
| B5, all legs | `Results-B5_ik_all_legs.png` | `figure_stage_summary.py` |
| B5, claw | `Results-B5_ik_claw_all_legs.png` | `figure_plan_points.py` |
| B6, all legs | `Results-B6e_stiffest_all_legs.png` | `figure_stage_summary.py` |
| B6, servo sweep | `Results-B5b_servo_sweep.png` | `report_figures.py` |
| B6, stance by ground force | `Appendix-stance_fly_vs_robot_force.png` | `part_b_retargeting/fly_stance.py`, second run (file `outputs/stance_check/stance_fly_vs_robot_force.png`) |
| B6, claw x/y/z | `Results-B6f_claw_xyz_all_legs.png` | `figure_claw_xyz.py` |
| B6, right hind joints | `Results-B6d_stiffest_joints_rh.png` | `figure_servo_joints.py --all-legs` (copied by `report_figures.py`; every leg in `report_figures/not_in_report/Results-B6d_stiffest_joints_<leg>.png`) |

## Files

All in `part_b_retargeting/`.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1, 6 | `fly_stance.py` | Fly clip; plan D (second run) | `outputs/stance_check/` |
| 2 | `scaled_fly_replay.py` | NeuroMechFly | `outputs/scaled_fly/` |
| 4 | `compare_mappings.py` | Model, fly clip, stance | `outputs/compare_mappings/`, body plans |
| 4 | `test_mapping_problems.py` | As above | `outputs/mapping_problems/` |
| 5 | `compare_ik.py` | Body plan, fly clip | `outputs/compare_ik/` (plan D) |
| 5 | `retarget_fly_recording.py` | Fly clip | Run A, `part_a_model/solver_runs/fly_lsq_own/` |
| 5 | `test_floor_quickik2.py` | Plan D's targets | Run E in `outputs/compare_ik/` |
| 7 | `servo_stage.py` | Plan D | `outputs/servo_current/` |
| 7 | `servo_stage_sweep.py` | Plan D | `outputs/servo_sweep_stage.csv` |
| 7 | `servo_stiff_stage.py` | Plan D | `outputs/servo_stiff/` |
| – | `keypoints_cad.py` (imported) | Model | The robot's five points per leg; the ×170 scale |
| – | `retarget_explore.py` (imported) | – | Fly and robot leg names and frames |
| – | `quickik/build_body_plan.py` (imported) | Model | QuickIK body plan JSON |
| – | `quickik/solve_quickik2.py` (QuickIK 2 environment) | Body plan, targets | `*_dofs.npz` |

## Assumptions

- The fly's stance comes from NeuroMechFly's simulated ground force, not from the recording. Its hind feet stay down most of the time, so hind-leg contact numbers are less reliable.
- The fly walks on a flat floor (the Spotlight clip is flat ground).
- The robot's body is held still in the IK; each leg is matched from its own base.
- The robot is simulated at the fly's speed ×22.2. The real robot walks slower (Part C).

## Other tests (archive)

Tried in Part B, not used in the report. They are in `archive/part_b_tests/` (details in `archive/README.md`; the archive is only in the author's copy, not on GitHub). `run_all.sh` does not run them, and their paths still point at the old folder layout.

- **First QuickIK retargeting with the body free** (`retarget_quickik.py`). The robot's legs folded, because its leg bases sit elsewhere than the fly's. Replaced by holding the body and matching each leg from its own base.
- **Body plan check** (`verify_body_plan.py`). QuickIK's body plan against the MuJoCo model, over random poses. A one-time check of `quickik/build_body_plan.py`.
- **Global IK check** (`check_ik_global.py`). A brute-force grid over every joint, to see whether the IK finds the best pose. The report's argument rests on runs B, C and D instead.
- **Early scoring** (`evaluate_retargeting.py`). Sink and hind-foot drag only. Replaced by the metrics M1–M6.
- **Scaled-fly foot drag** (`scaled_fly_drag.py`). B2 reports body height only.
- **Servo sweep on the designed gait** (`servo_sweep.py`). Replaced by `servo_stage_sweep.py`, on plan D.
- **Floor shape** (`test_fly_floor_shape.py`). Plane against sphere fit to the fly's stance claws, to check the clip is on flat ground.
- **Stance targets on the floor, two early versions** (`test_stance_on_floor.py`, `test_stance_quickik2.py`). Replaced by run E (`test_floor_quickik2.py`).
- **Old outputs** (`archive/old_outputs/`). Data from these and earlier IK runs.
