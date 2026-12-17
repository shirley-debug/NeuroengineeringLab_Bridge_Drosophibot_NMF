# Replication Guide, Part C: the Real Robot

Last updated 2026-12-17. Code: https://github.com/shirley-debug/NeuroengineeringLab_Bridge_Drosophibot_NMF (setup in its README).

## What Part C does

Part C plays the plan chosen in Part B (plan D on the stiffest servo setting tested) on the real Drosophibot II, and compares the robot with the simulation. The simulation assumed three things about the hardware that had not been checked: the servos are fast enough, they can be set as stiff as in the simulation, and every joint reaches the plan's angles. So Part C works in three steps, each on more of the robot: one spare servo (C1), one leg (C2), the whole robot (C3). Where the hardware differed, the plan or the settings were changed, and the simulation was rerun with the same changes (C4).

Part C gives the report's Methods C1–C4 and Results C1–C4. It was done on three lab days: 2026-11-30 (C1, C2 MX-28), 2026-12-07 (C2 XM540, C3 in the air and on the lab floor) and 2026-12-14 (C3 on sandpaper). This guide lists the final runs, in the order they were done. Earlier runs are listed at the end. The other guides: [Part A guide](A_model.md) (the model) and [Part B guide](B_retargeting.md) (the plan).

**Two kinds of steps.** Robot runs need the robot, and their logs are in `part_c_real_robot/logs/`. Everything else (exporting plans, the simulations, the log analysis, the figures) reruns from the laptop with one command, from `flygym/`:

```bash
bash shirley-testing/run_all.sh C
```

## Hardware and software

**Robot.** Drosophibot II: 22 Dynamixel servos on a 12 V supply. Six XM540-W270 on the CTr joints, MX-28 on all other joints. They connect through a U2D2 interface and a U2D2 power hub (Protocol 2.0, 1 Mbaud). The robot carries the NUC (the 600 g lab weight), as in the model.

**Servo IDs.** 0–21, legs in the solver's order LH, RH, LM, RM, LF, RF. Middle and hind legs: CTr, TrF, FTi. Front legs: ThC1, ThC3, CTr, TrF, FTi. The XM540s are IDs 0, 3, 6, 9, 14, 19. Every robot log and plan file uses this order. `tools/motor_id_map.py` draws the map (report figure `Methods-C_motor_ids.png`).

**Cabling for one spare servo (C1).** Laptop → USB adapter → U2D2 (3-pin TTL port) → power hub (TTL port) → servo. 12 V into the hub's round jack.

**Software.**

- Laptop: the flygym environment (`flygym/.venv`) for every script.
- The computer on the U2D2: Python with `pip install dynamixel-sdk numpy`. The robot scripts need nothing else. The U2D2 port is found automatically by `run_robot.py`; the other scripts take `--port` (on a Mac `/dev/tty.usbserial-…`, on Linux `/dev/ttyUSB0`). On Linux, also `sudo chmod a+rw /dev/ttyUSB0` and set the USB latency to 1 ms: `echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer`.

**How the robot is driven.** The scripts follow the logic of Clarus Goldsmith's MATLAB control script for the robot (`runDrosophibot2_InvKin.m`, repository Run-Drosophibot-II). 25 times a second, the laptop sends all goal positions in one packet and reads back every servo's position, load and temperature. Every tick is logged. A plan angle converts to a servo position directly (`position = deg / 0.088 + 2048`), because the model uses the solver's joint convention. Unlike that script, no torque offset (expected torque / servo stiffness) is added to the goal, because the simulation has none.

**Tracking error.** A servo's position is read right after its new goal is sent, so each reading belongs to the previous tick's goal (40 ms). The analysis scripts compare each reading with the previous tick's goal.

**Load.** An MX-28 reports a load estimated from its own output, which grows as the joint falls behind (100% at about 5° behind in our logs). An MX-28 counts as at full torque when it reports at least 95%. The XM540s report current instead.

## Step 1: Export the plan for the robot

```bash
.venv/bin/python shirley-testing/part_c_real_robot/export_plan.py --slow 30
.venv/bin/python shirley-testing/part_c_real_robot/export_plan.py --slow 40
```

Turns plan D (`outputs/compare_ik/quickik2_claw3_dofs.npz`) into goal positions at 25 Hz, one row per tick, in servo-ID order. `--slow` is the playback speed: robot time / fly time. Writes `part_c_real_robot/plan_D_slow<speed>.csv`. At 30× the walk lasts 60 s (1,498 ticks). It also prints the fastest joint speed the plan asks for.

`plan_D_slow22.2.csv` (the simulation's speed) is kept as it was played on 2026-11-30, and `run_all.sh` does not re-export it. It came from an earlier version of plan D, whose middle and hind legs differ by up to 1.7°. Re-exported from today's plan D, its CTr peaks are 3.88 and 3.65 rad/s instead of 3.92 and 3.72.

## Step 2: Is the servo fast enough? (C1)

On one spare XM540-W270, no load, nothing on the horn, body held by hand. The spare servo still had its factory settings: find its ID and baud rate first.

```bash
python scan_servos.py --port <port>
python servo_speed_test.py --port <port> --id 1 --baud 57600 --max
python servo_speed_test.py --port <port> --id 1 --baud 57600 --track 0 --plan plan_D_slow22.2.csv
python servo_speed_test.py --port <port> --id 1 --baud 57600 --track 0 --plan plan_D_slow30.csv
python servo_speed_test.py --port <port> --id 1 --baud 57600 --track 0 --plan plan_D_slow40.csv
```

Run from `part_c_real_robot/` on the U2D2 computer. `--max` steps the horn 90° with no speed limit and prints the top speed. `--track 0` plays servo 0's column of the plan (the left hind CTr, the fastest XM540 joint), prints the tracking error and writes a log. In this test each reading lags its goal by two ticks (80 ms), and the script scores it that way.

Expected (report C1):

- Top speed with no load: 3.33 rad/s (datasheet 3.14).
- At 22.2× the left hind CTr asks for up to 3.92 rad/s and the left middle CTr 3.72. More than 3.33 rad/s in 1.4% and 0.3% of their ticks.
- Tracking (RMS / worst): 1.1 / 4.0° at 22.2×, 0.8 / 2.9° at 30×, 0.6 / 2.2° at 40×.

**Change 1:** the robot plays the walk 30× slower than the fly. The fastest XM540 joint then needs 2.9 rad/s, the fastest MX-28 joint (left hind TrF) 3.42 rad/s.

The matching simulation (laptop): `servo_stiff_stage.py --slow 30` (in `part_b_retargeting/`). Writes `outputs/servo_stiff_slow30/`. Expected on the stiffest setting: mean tracking 0.9° at 30× (1.1° at 22.2×), claw 13.7 mm (14.0 mm).

## Step 3: How stiff can the servos be set? (C2)

The gain is the Position P Gain register (address 84; MX-28 default 850, XM540 800; RAM, so a power cycle resets it). Raise it step by step and listen: holding a pose, with the leg pushed by hand, and walking the plan. Keep the highest gain that stays quiet while moving, with a margin below the first one that buzzes. Stiffness is not measured (that needs a test fixture). It is assumed to scale with P: MX-28 8.4 N·m/rad at P 850, XM540 49 N·m/rad at P 800.

**MX-28, on one leg.** A right middle leg section (servo 10 = TrF, 11 = FTi), held in the air. From `part_c_real_robot/`:

```bash
python leg_test.py --port <port> show             # torque off: turn the joints by hand near the first pose
python leg_test.py --port <port> hold --p 850     # hold the first pose; push the leg, listen
python leg_test.py --port <port> play --p 850     # play the two joints of plan_D_slow30.csv, log it
```

`hold` was repeated at P 1500, 2000, 2500, 3500 and 4857, and `play` at P 850, 1500 and 2000. Expected: P 1500 quiet; P 2000 louder and slightly vibrating; P 2500 and 4857 buzz even when still; P 3500 buzzes when pushed. Kept: **MX-28 P 2000**. Playing the plan: 0.1–0.2° RMS at P 2000, 0.1–0.3° at P 1500, 0.6° at P 850.

**XM540, on one leg.** The robot's left middle leg (servo 6 = CTr, the XM540; 7, 8 = TrF, FTi), with the MX-28s at P 2000, in the air:

```bash
.venv/bin/python shirley-testing/part_c_real_robot/run_robot.py --ids 6,7,8 xm-gains --values 800 1500 2449
.venv/bin/python shirley-testing/part_c_real_robot/run_robot.py --ids 6,7,8 walk --mx 2000 --xm 5000
```

`xm-gains` holds the first pose, steps the XM540 through the gains given, and asks at each whether it hummed or buzzed; it can save the highest quiet one to `gains.json`. `walk --xm` plays the plan with one chosen gain. Expected: every gain below P 8000 quiet; at P 8000 it buzzes while moving to the first pose. Kept: **XM540 P 5000**, saved in `gains.json`. The leg then walks within 0.2° RMS on all three joints.

**Change 2:** "stiff" gains on the robot are MX-28 P 2000 (19.8 N·m/rad) and XM540 P 5000 (306 N·m/rad).

The matching simulation (laptop):

```bash
.venv/bin/python shirley-testing/part_b_retargeting/servo_stage_sweep.py --mx-fixed 19.8 --slow 30
```

The XM540 gain swept with every MX-28 at 19.8 N·m/rad. Writes `outputs/servo_sweep_stage_mx19.8_slow30.csv`. Used in Results C2: with the MX-28 at 48 instead of 19.8, the claw would be 13.7 mm against 17.6 mm (XM540 at 150).

## Step 4: The whole robot (C3)

Robot on a stand, every foot off the ground, unless a step says floor. `--plan`, `--ids` and `--port` go before the mode; the other options after it. Run every command from `flygym/` on the U2D2 computer, one at a time: two scripts on one port scramble each other. Without `--plan`, `run_robot.py` plays `plan_D48_slow30.csv`, the plan of the final runs (below).

**Checks.**

```bash
.venv/bin/python shirley-testing/part_c_real_robot/run_robot.py check
.venv/bin/python shirley-testing/part_c_real_robot/run_robot.py identify
```

`check` (no torque) lists every servo: model, gain, position, temperature, error flags, distance to the first pose. The CTr rows must be XM540, the rest MX-28. `identify` (torque off) prints which ID moved while you move each joint by hand: each ID must drive the joint the plan expects. Expected: all 22 answer with the right model and ID.

**The hind knee range, and the plan the robot walks.** Moving to the first pose, the left hind knee could not reach it and its servo shut down on overload. By hand both hind knees fold only to about −50°, while plan D asks for −61°. So plan D is solved again with the same IK and the hind knees limited to −48°:

```bash
.venv/bin/python shirley-testing/part_c_real_robot/knee48_stage.py
.venv/bin/python shirley-testing/part_c_real_robot/export_plan.py --knee48 --slow 30
```

`knee48_stage.py` re-solves the plan (QuickIK 2, claw 3, same targets) and simulates it on the floor at 30× with the real gains, the XM540 at P 2449, 3000, 4000 and 5000. Writes `outputs/knee48/` (`quickik2_claw3_knee48_dofs.npz`, `summary.csv`). Expected: the −48° knee costs 1.2 mm at the claw (16.8 → 18.0 mm); XM540 P 2449 → 5000 brings the claw from 19.0 to 18.0 mm and the mean tracking from 1.63 to 1.47°. **Change 3:** `export_plan.py --knee48` writes `plan_D48_slow30.csv`, the plan the robot walks.

**First pose and walks.**

```bash
.venv/bin/python shirley-testing/part_c_real_robot/run_robot.py pose --gains default
.venv/bin/python shirley-testing/part_c_real_robot/run_robot.py walk --gains stiff
.venv/bin/python shirley-testing/part_c_real_robot/run_robot.py walk --gains stiff --floor --keep-on-overload
```

- `pose` moves slowly to the first pose and holds it. Every servo is rebooted, the drive is capped at 35%, and each goal ramps at no more than 10°/s. If a joint falls more than 10° behind for 1 s, every joint stops where it is and the script asks. Compare the pose with the simulation's first frame: a leg bent the wrong way means a sign or ID problem.
- `walk` moves to the first pose, then plays the whole plan once (60 s) and logs it to `part_c_real_robot/logs/`. In the air by default. It only stops early if a servo reaches 60 °C, or on Ctrl+C.
- On the floor: `--floor` asks you to lower the robot onto the floor while it holds the first pose. `--keep-on-overload` turns off the servos' factory overload protection (restored at the end), so a servo at full torque keeps holding instead of switching off; the 60 °C limit protects it instead.

**On sandpaper (2026-12-14).** The same floor command, on strips of sandpaper taped to the floor (photo in the report, Figure "Part C on the hardware" d). Two complete walks, with a walk in the air between them to check the servos. A third was planned, but a loose screw let the left middle leg come off between servos 6 and 7. Other attempts that day, made while arranging the sandpaper or not successful, are not used.

Expected (report C3):

- In the air: the whole 60 s, mean tracking 0.2° RMS, worst joints 0.5–0.6° (right hind knee, both front knees), no servo errors.
- Lab floor: the whole 60 s, hottest servo 49 °C. Mean tracking 1.41° RMS, worst the right hind TrF (4.7°). The repeat run: mean 1.33°, same worst joint (5.6°).
- Five MX-28s spend 2–15% of the walk at full torque: right hind TrF 15%, right front ThC1 12%, middle knees 5–6%, left hind TrF 2%. They are the only five joints worse than 2°.
- Sandpaper: the whole 60 s, hottest servo 53 °C. Mean tracking 1.6 and 1.8° RMS in the two walks. The right middle TrF (ID 10) and the right front knee (ID 21) get stuck: 6.3 / 7.9° RMS (worst 30 / 34°) and 5.9 / 7.5° RMS (worst 49 / 59°). Four of the five worst joints on the lab floor track better. In the air between the walks, IDs 10 and 21 track within 0.8° RMS.

**Safety.** Ctrl+C stops a walk; the script then asks for Enter to switch the torque off. Torque off means the robot drops, so support it first. The P gains are RAM: `run_robot.py` writes the defaults back at the end, and a power cycle also resets them. `run_robot.py` refuses a plan that moves a joint more than 150 units (13°) in one tick. Always run `pose` in the air before the first walk of the day.

## Step 5: Analyse the logs (C3)

On the laptop, after copying the logs into `part_c_real_robot/logs/`:

```bash
.venv/bin/python shirley-testing/part_c_real_robot/analyze_robot_log.py shirley-testing/part_c_real_robot/logs/<log>.csv
.venv/bin/python shirley-testing/part_c_real_robot/plot_sandpaper.py
.venv/bin/python shirley-testing/part_c_real_robot/failure_analysis.py
.venv/bin/python shirley-testing/part_c_real_robot/plot_failures.py
```

**`analyze_robot_log.py`** reads any walk log and prints per servo: RMS and worst tracking error, and the load (MX-28 in % of its maximum, XM540 current in A). It saves a goal-vs-actual figure per leg next to the log (`<log>_joints_<leg>.png`). For floor runs it also prints the stiffest Part B setting at the same speed (`servo_stiff_slow30`) as a reference; that is not the report's simulation.

**`plot_sandpaper.py`** puts the four floor walks side by side (lab floor 1 and 2, sandpaper 1 and 2). It prints each walk's mean RMS, the seven joints that fail on either floor (RMS, worst, % at full torque; report Table "servos that fail"), the moments IDs 10 and 21 get stuck, and how much the walks differ from each other (lab 0.53°, sandpaper 0.87°, lab against sandpaper 1.50°). Writes `Results-C3_sandpaper.png` (the four joints the report discusses) and `not_in_report/Results-C3_sandpaper_all_joints.png` (all 22 servos).

**`failure_analysis.py`** asks why these joints fail (report "Why these joints fail"). For each, it prints how fast the plan moves while the joint is furthest behind (its worst 10% of the walk) against the walk's average, and the load in stance, using the fly's stance (`fly_stance.py`). Then, per step, what the plan asks the leg to do: the slide demanded (the part of a planted foot's path that no rigid motion of the body can explain, best rigid fit in the floor plane to all planted feet, every 0.1 s), the size of the sweep, and how sharply the fly turns, each against the joint's largest error by Spearman correlation. Expected:

- Plan speed while furthest behind, lab floor (deg/s, worst 10% / whole walk): ID 4 15 / 23, ID 17 13 / 13, ID 8 12 / 20, ID 10 29 / 29. So fast movement is unlikely to be the cause.
- Load in stance: right front ThC1 73% on the lab floor, 45% on sandpaper; right middle TrF 13% → 44%.
- ID 10, error against slide demanded: Spearman +0.60 (p = 0.004, 21 steps) on sandpaper, −0.03 on the lab floor.
- ID 8: the knee folds by 31 and 23° in stance between 17 and 23 s and falls 22 and 15° behind; an equal fold at 5–7 s gives 4°.
- Turning: error against the fly's turn, Spearman 0.81 (ID 8, lab floor) and 0.52 (ID 10, sandpaper).

**`plot_failures.py`** draws the five failing joints zoomed in, with the plan, the robot's angle, the reported load, and the fly's stance of that leg shaded. Writes `Results-C3_failures.png`.

## Step 6: Compare with the simulation (C4)

```bash
.venv/bin/python shirley-testing/part_c_real_robot/plot_robot_vs_sim.py shirley-testing/part_c_real_robot/logs/plan_D48_slow30_floor_all22_stiff_2026-12-07_165516.csv --report
.venv/bin/python shirley-testing/part_c_real_robot/friction_test.py
.venv/bin/python shirley-testing/part_c_real_robot/servo_options_test.py
```

**`plot_robot_vs_sim.py`** simulates the plan with the robot's settings (30×, MX-28 19.8, XM540 306 N·m/rad, hind knees −48°, on the floor) and compares it joint by joint with the robot and the plan, scored the same way (the robot's 25 Hz ticks, previous tick's goal, RMS over 60 s). It prints the table behind the report's per-joint table and writes `<log>_vs_sim_<leg>.png` next to the log. `--report` also writes the report figure `Results-C4_robot_vs_sim.png` and copies the per-leg figures into `not_in_report/Results-C4_robot_vs_sim_<leg>.png`. The simulation is cached in `outputs/knee48/sim_robot_settings*.npz` (delete it to rerun). `run_all.sh` runs it on all four floor walks.

Expected: robot 1.41° mean RMS against the simulation's 1.49° (scored the same way); robot and simulation differ by 1.52° on average; the six XM540s within 0.7° in every comparison. The worst joint is the right hind TrF on both (robot 4.7°, simulation 3.1°).

**`friction_test.py`**: the same simulation at seven floor frictions (0.2 to 2.0). Writes `outputs/knee48/friction_test.csv`. Expected: mean tracking from 1.3° at 0.2 to 1.6° at 2.0; at every friction, the right middle TrF stays at 2.1–2.3° RMS and the right front knee at 1.1–1.4°, so grip alone does not reproduce the sticking.

**`servo_options_test.py`**: the same simulation with joint friction (0.2–1.2 N·m), a weaker MX-28 (2.1, 1.7, 1.4 N·m) and a weaker MX-28 on a floor with friction 2. It also prints how the MX-28's reported load follows its position error in the robot logs (100% at about 5°). Writes `outputs/knee48/servo_options_test.csv`. Expected: joint friction makes every MX-28 worse (1.8° → 3.6° at 1.2 N·m); with a limit of 1.7–2.1 N·m, the MX-28s are at full torque 1.0–3.6% of the time (robot 2.5%, normal limit 0.2%) and the right hind TrF rises from 3.1 to 3.4–4.3°; IDs 10 and 21 do not stick in any run (at most 3.5 and 1.6°).

## Step 7: The video (not in the report's figures)

```bash
.venv/bin/python shirley-testing/part_c_real_robot/make_robot_video.py
```

Four panels side by side, all 30× slower than the fly and starting at the start of the fly clip, with a walk timer: NeuroMechFly replaying the fly recording (the same run as `scaled_fly_replay.py`'s "normal" one, only rendered at 1/30 of real time), the simulated robot with the robot's settings (on MuJoCo's flat floor, friction 1.0, which is not a model of the lab floor), and the phone videos of the robot on the lab floor (2026-12-07) and on sandpaper (2026-12-14, walk 1). The phone videos are lined up with the robot logs by their clocks, to within about 0.5 s (`VIDEO_START_S` in the script). Writes `outputs/videos/robot_vs_sim_floor_sandpaper.mp4`, and the two simulations alone, `nmf_fly_slow30.mp4` and `sim_final_walk.mp4`. The phone videos are in `media/`, which is only in the author's copy, not on GitHub; without them the script prints a note and does nothing.

## Report figures from Part C

**Figures not in the report.** Where a report figure shows only some legs or joints, the same figure for every leg or joint is in `outputs/report_figures/not_in_report/`, named after the report figure it belongs to (list in `outputs/README.md`). For Part C: `Results-C3_sandpaper_all_joints.png` (all 22 servos on both floors; the report shows four) and `Results-C4_robot_vs_sim_<leg>.png` (one per leg, the whole walk; the report shows five joints from 12 to 28 s).

| Report | File | Made by |
|---|---|---|
| Methods C, photos | `one-leg gain test.jpg`, `whole robot in air.jpg`, `robot walking on floor.jpg`, `Methods-C_sandpaper_setup.jpg` | Photos from the lab days (originals in `media/`, author's copy only) |
| Methods C, servo IDs | `Methods-C_motor_ids.png` | `tools/motor_id_map.py` |
| Results C3, sandpaper | `Results-C3_sandpaper.png` | `part_c_real_robot/plot_sandpaper.py` |
| Results C3, why joints fail | `Results-C3_failures.png` | `part_c_real_robot/plot_failures.py` |
| Results C4 | `Results-C4_robot_vs_sim.png` | `part_c_real_robot/plot_robot_vs_sim.py … --report` on the floor run 165516 |
| Tables C3, C4 | Tables in `main.tex` | Printed by `plot_robot_vs_sim.py`, `plot_sandpaper.py` and `knee48_stage.py` (`summary.csv`) |

## Files

| Step | Script (in `part_c_real_robot/` unless noted) | Runs on | Reads | Writes |
|---|---|---|---|---|
| 1, 4 | `export_plan.py` | Laptop | Plan D, or the re-solved plan (`--knee48`) | `plan_D_slow<speed>.csv`, `plan_D48_slow30.csv` |
| 2 | `scan_servos.py` | U2D2 computer | – | Prints every servo on the bus |
| 2 | `servo_speed_test.py` | U2D2 computer | A plan CSV | Speed-test log |
| 2 | `part_b_retargeting/servo_stiff_stage.py --slow 30` | Laptop | Plan D | `outputs/servo_stiff_slow30/` |
| 3 | `leg_test.py` | U2D2 computer | `plan_D_slow30.csv` | Leg logs (`…ids10-11_P<gain>…`) |
| 3, 4 | `run_robot.py` (modes `check`, `identify`, `xm-gains`, `pose`, `walk`) | U2D2 computer | A plan CSV, `gains.json` | Walk logs |
| 3 | `part_b_retargeting/servo_stage_sweep.py --mx-fixed 19.8 --slow 30` | Laptop | Plan D | `outputs/servo_sweep_stage_mx19.8_slow30.csv` |
| 4 | `knee48_stage.py` | Laptop | Plan D's targets | `outputs/knee48/` |
| 5 | `analyze_robot_log.py` | Laptop | A log | Printed table, `<log>_joints_<leg>.png` |
| 5 | `plot_sandpaper.py` | Laptop | The four floor logs | Printed numbers, `Results-C3_sandpaper*.png` |
| 5 | `failure_analysis.py` | Laptop | The four floor logs, fly stance | Printed numbers |
| 5 | `plot_failures.py` | Laptop | The floor and sandpaper logs, fly stance | `Results-C3_failures.png` |
| 6 | `plot_robot_vs_sim.py` | Laptop | A floor log | Printed table, `<log>_vs_sim_<leg>.png`, report figure |
| 6 | `friction_test.py`, `servo_options_test.py` | Laptop | The re-solved plan | `outputs/knee48/friction_test.csv`, `servo_options_test.csv` |
| 7 | `make_robot_video.py` | Laptop | NeuroMechFly, the simulated robot, `media/` videos | `outputs/videos/` |
| – | `gains.json` | – | – | The kept XM540 gain (5000) |

The final logs, and which report section each one gives, are listed in `part_c_real_robot/logs/README.md`:

| Report | Logs (`part_c_real_robot/logs/`) |
|---|---|
| C1 | `plan_D_slow22.2_speedtest_…_105217`, `plan_D_slow30_speedtest_…_111017`, `plan_D_slow40_speedtest_…_105453` |
| C2, MX-28 | `plan_D_slow30_air_ids10-11_P850_…_143331`, `…P1500_…_144900`, `…P2000_…_143701` |
| C2, XM540 | `plan_D_slow30_air_ids6-7-8_mx2000-xm6000_…_115856`, `…xm5000_…_120135`, `…_121113` |
| C3, lab floor | `plan_D48_slow30_air_all22_stiff_2026-12-07_164716` (air), `plan_D48_slow30_floor_all22_stiff_2026-12-07_165516` (floor, the report's run), `…_2026-12-07_175318` (repeat) |
| C3, sandpaper | `plan_D48_slow30_floor_all22_stiff_2026-12-14_145922` (walk 1), `…_2026-12-14_151032` (walk 2), `plan_D48_slow30_air_all22_stiff_2026-12-14_150443` (air, between them) |

## Other tests (early runs and archive)

- **Early robot runs** (`part_c_real_robot/logs/early/`, listed with reasons in its README). Middle-leg walks while the gains were being chosen; whole-robot walks of plan D before the re-solve with the −48° knee; the first floor walks, before the overload protection was turned off.
- **Stiffness on a lever** (`archive/part_c_tests/servo_stiffness_test.py`, author's copy only). A known weight on a lever, to measure stiffness at two gains. Dropped on 2026-11-30: a proper measurement needs a dedicated fixture, so the gain is chosen by sound instead (Step 3).
- **40× simulation** (`servo_stiff_stage.py --slow 40`, `outputs/servo_stiff_slow40/`). Run before the speed test settled on 30×. Not in the report.
