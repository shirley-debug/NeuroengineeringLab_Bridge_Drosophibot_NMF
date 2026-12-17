# Replication Guide, Part A: the Drosophibot MuJoCo Model

Last updated 2026-12-17. Code: https://github.com/shirley-debug/NeuroengineeringLab_Bridge_Drosophibot_NMF (setup in its README).

## What Part A does

Part A builds a MuJoCo model of Drosophibot II and checks that it is right. The model comes from two sources: the robot's CAD (Fusion 360) gives the parts and where they sit, and the BRDF-Solver (the design tool from Clarus Goldsmith's dissertation) gives the joint conventions, the leg masses and a designed walking gait. The check plays that designed gait on the model, first in the air, then standing and walking on a floor. Last, the designed gait is compared with the fly's walk that Part B replays.

Part A gives the report's Methods A1–A4 and Results A1–A2. This guide lists only the final steps, in the order to run them. Earlier attempts are listed at the end (Other tests). Parts B and C have their own guides: [Part B guide](B_retargeting.md) and [Part C guide](C_real_robot.md).

**Quick rerun.** Steps 3–6 run with one command, from `flygym/`:

```bash
bash shirley-testing/run_all.sh A
```

Steps 1 and 2 need Fusion 360 and MATLAB. Their outputs are already in `part_a_model/`, so redo them only if the CAD or the solver design changes.

## Folder layout

Every file of the project is in `flygym/shirley-testing/`. The three guides share this layout:

```text
shirley-testing/
  run_all.sh            reruns every computed step: bash shirley-testing/run_all.sh [A|B|C|figures]
  project_paths.py      every folder in one place; each script imports it
  part_a_model/         Part A: CAD and solver exports, the build scripts, the models (*.xml), the checks
  part_b_retargeting/   Part B: fly walk -> robot plan -> simulation
  part_c_real_robot/    Part C: plans for the robot, the robot scripts, logs/ and their analysis
  report/               scripts for the report's figures and tables
  guides/               these three guides
  tools/                viewers and checks used along the way; not needed to reproduce a number
  outputs/              everything the scripts write (outputs/README.md maps each folder to the report)

  Only in the author's copy, not on GitHub:
  media/                phone videos and photos of the real robot
  report/report_latex/  copy of the Overleaf project;  report/final_presentation/
  archive/              earlier attempts, not used by the report
```

Run every Python script from `flygym/`, with the flygym environment: `.venv/bin/python shirley-testing/<folder>/<script>.py`. A script that opens the MuJoCo viewer needs `.venv/bin/mjpython` on macOS. `shirley-testing/` is a git repository; the GitHub copy is https://github.com/shirley-debug/NeuroengineeringLab_Bridge_Drosophibot_NMF.

## Inputs and software

| Input | Where it comes from | Used in |
|---|---|---|
| Full Robot Fusion 360 design (`Full Robot (Assembly)_WIP`) | The lab's Fusion 360 project | Step 1: part shapes and poses |
| BRDF-Solver repo | github.com/CAGoldsmith/BRDF-Solver | Step 2: gait, leg masses, joint convention |
| Dissertation PDF | Clarus Goldsmith (2025); put a copy in `part_a_model/` (not in the GitHub copy) | Step 4: joint limits (Table 4.1), armature and damping (Sec. 3.3.2), stiffness (Table 3.4), lab weight (Sec. 4.1) |
| Hardware joint limits | Clarus Goldsmith (2026-11-02) | Step 4: middle and hind CTr stops, FTi range |
| Weighed torso parts | Clarus Goldsmith | Step 4: NUC 600 g, abdomen 88.7 g, Thorax Hind Mid Combo 50.5 g, Thorax Front 13.3 g, Thorax Brace Bar 11.3 g |
| ROBOTIS e-Manual, MX-28 and XM540-W270 | ROBOTIS website | Step 4: servo mass, stall torque, XM540 gain |

Software:

- Fusion 360, for the two export scripts (Step 1).
- MATLAB with the Optimization Toolbox (`fmincon`) and the Curve Fitting Toolbox (`smooth`), for the solver (Step 2).
- Python: the flygym environment `flygym/.venv`, made with uv (mujoco 3.9.0, trimesh 4.12.2, numpy, scipy, pandas, matplotlib). From `flygym/`: `uv sync`, then use `.venv/bin/python`.

## Step 1: Export the CAD from Fusion 360

Two scripts run inside Fusion 360 and write every CAD input. Neither changes the design.

| Script | Writes |
|---|---|
| `part_a_model/fusion_scripts/DumpTree/DumpTree.py` | `fusion_tree.csv`: every part's path, position (mm) and 3×3 rotation in the robot frame. Also `fusion_tree_joints.csv` (Fusion's own joints, for reference only). |
| `part_a_model/fusion_scripts/ExportMeshes/ExportMeshes.py` | One STL per part, in the part's own frame (mm), skipping screws, nuts and other fasteners, and `manifest.csv` (part → STL file). Ignore its `mass_g_UNRELIABLE` column: it uses Fusion's default material. |

1. Install both scripts: in Fusion, Utilities → Add-Ins → Scripts and Add-Ins (Shift+S) → the + button, and pick each folder.
2. Open the Full Robot design.
3. Run DumpTree. Save as `fusion_tree.csv`.
4. Run ExportMeshes. Pick an empty folder.
5. Copy `fusion_tree.csv`, `fusion_tree_joints.csv` and `manifest.csv` into `part_a_model/`, and the STLs into `part_a_model/stls/` (25 files).

Check: `Trochanter_XSeries.stl` spans x −31.5 to 5.51, y −15 to 15, z −30 to 30 mm.

Every later step uses one rule: a point `p` in a part's STL sits in the robot at `R · p + t`, where `R` and `t` are that part's row in `fusion_tree.csv`.

## Step 2: Export the BRDF-Solver results (MATLAB)

The model uses the solver's walking gait with every foot planned on one floor, 0.19 m below the body (the uniform-floor gait). The solver's original run plans each leg pair's feet at a different height, to make up for the real robot's sag and gear play (hind −0.165, middle −0.190, front −0.180 m). The model has neither, so Clarus Goldsmith suggested the middle-leg height for every leg (2026-10-31). That run does not exist in the solver's results, so 2b makes it.

**2a. Set up.**

```bash
git clone https://github.com/CAGoldsmith/BRDF-Solver.git
```

Set `solverDir` at the top of both scripts in `part_a_model/matlab/` to your clone. The solver's class file `kinematicOrganism.m` must be on MATLAB's path when a result is loaded.

**2b. Rerun the solver with a uniform floor.** In MATLAB, run `part_a_model/matlab/rerun_solver_uniform_floor.m`. It reads the original run (`Drosophibot 2 Alt Hind Legs/Flat/k_spring = 0/T_swing = 0.8/phi_I = 0.5/phi_C = 0.5`), sets `floorLevel` to −0.19 m for every leg, and recomputes the whole gait (resting pose, foot paths, inverse kinematics). It saves to `BRDF-Solver/Drosophibot 2 Alt Hind Legs Uniform Floor/…/allVars.mat`. It calls `design_drosophibot_mac.m`, a copy of the solver's `design_drosophibot.m` with two macOS fixes (path separators, and the AnimatLab project path). The solver's own files are not changed. A "parallel pool" warning is harmless.

**2c. Export.** In `part_a_model/matlab/export_solver_results.m`, set `version = 'uniform_floor'` and run it. It writes into `part_a_model/`:

| File | Content |
|---|---|
| `solver_runs/uniform_floor/gait_angles/<leg>.csv`, `gait_angles.mat` | One 2.02 s gait cycle, 102 samples: time, then the leg's joint angles (rad). Legs LH, RH, LM, RM, LF, RF. |
| `solver_runs/uniform_floor/solver_kinematics.mat` | The solver's own forward kinematics for every frame: each joint point and the foot tip. Used by Step 3. |
| `solver_runs/uniform_floor/solver_rest_pose.mat` | The solver's standing pose and floor height. Used by Step 4. |
| `drosophibot_plastic_props.csv` | Plastic mass and centre of mass of each leg segment (28 rows). |

`add_floor_and_gravity.py` (Step 4) also reads the original run's standing pose, so export it too: set `version = 'per_leg_floor'` and run the export again. It writes `solver_runs/per_leg_floor/`.

## Step 3: Build the model

```bash
.venv/bin/python shirley-testing/part_a_model/build_full_fly.py
```

`build_full_fly.py` writes `part_a_model/full_fly.xml`: 26 bodies and 22 hinge joints. It reads `fusion_tree.csv`, `stls/` and the uniform-floor solver exports. It takes about 30 s. In this model the torso is fixed in space, with no gravity and no collisions.

**Body tree.** The torso carries three leg mounts (front, middle, hind), each holding one leg pair. Middle and hind legs have three joints: CTr, TrF, FTi. Front legs have five: ThC1, ThC3, CTr, TrF, FTi. Joints are named `<joint>_<leg>`, e.g. `CTr_mid1`, `ThC3_frontL` (legs `mid1`, `mid2`, `hind1`, `hind2`, `frontL`, `frontR`). The CTr turns in an XM540-W270; every other joint in an MX-28. The tibia and tarsus are one body: the TiTar joint is fixed on the robot.

**How each joint is placed.**

1. Each part is placed with its `(R, t)` from `fusion_tree.csv`.
2. The joint's point and axis come from its servo: `find_output_axis.py` finds the servo's output shaft as the face of the servo mesh whose edge forms the tightest circle. The circle's centre is the joint point, the face normal the axis.
3. Each child body's frame sits on its joint, with its z axis along the hinge. Body and mesh poses are written relative to their parent (positions in m, quaternions w, x, y, z).

**Joint direction and zero, from the solver.** Each hinge's direction (`axis="0 0 ±1"`) and zero (`ref=`) are set so that a solver angle can be sent to the model unchanged. The script builds the model twice. First every hinge is on +z with zero at the CAD pose. Then `solver_convention.py` fits, for each joint, `model angle = sign × solver angle + offset` over all 102 gait frames, so that the model's foot lands on the solver's foot and each solver joint point lies on the model's hinge. Every sign combination is tried, and the best one is kept. The second build writes the fitted signs and zeros.

**Check.** The script prints each leg's fit: 1–2 mm RMS per leg, and about the same shift between the solver's body frame and the model's for all six legs. A much larger error means the CAD and the solver exports do not match.

## Step 4: Add joint limits, keyframes, physics, then floor and gravity

Four scripts each add one layer and write a new XML, so each stage can be opened on its own in the MuJoCo viewer. After any change, rerun from that script down.

```bash
.venv/bin/python shirley-testing/part_a_model/apply_joint_limits.py
.venv/bin/python shirley-testing/part_a_model/add_viewer_keyframes.py
.venv/bin/python shirley-testing/part_a_model/add_physical_props.py
.venv/bin/python shirley-testing/part_a_model/add_floor_and_gravity.py
```

**`apply_joint_limits.py`** → `full_fly_with_limits.xml`. Writes each joint's range from `joint_limits.csv`, in the solver's angle convention.

| Leg | Joint | Range (°) | Source |
|---|---|---|---|
| Hind | CTr | −25 to 58 | Hardware stop (Clarus Goldsmith) |
| Hind | TrF | −120 to 120 | Dissertation Table 4.1 |
| Hind | FTi | −61 to 45 | The tibia allows ±45; the lower limit is widened to −61 because the solver's gaits go to −56.6 (uniform floor). Going past −45 is printed as a warning, not blocked. |
| Middle | CTr | −25 to 80 | Hardware stop (Clarus Goldsmith) |
| Middle | TrF | −120 to 120 | Table 4.1 |
| Middle, front | FTi | −45 to 45 | Hardware, with the current tibia |
| Front | ThC1 | −120 to 120 | Table 4.1 |
| Front | ThC3 | −90 to 90 | Table 4.1 |
| Front | CTr | −43 to 22 | Table 4.1 |
| Front | TrF | −120 to 120 | Table 4.1 |

The warning comes from `soft_limits.py`, which `gait_playback.py`, `walk_test.py` and Part B's scripts also use.

**`add_viewer_keyframes.py`** → `full_fly_with_limits_and_keyframes.xml`. Adds two poses to the viewer (Simulation → key): `measurement_zero` (every joint at 0, the solver's zero pose) and `range_midpoint`.

**`add_physical_props.py`** → `full_fly_physics.xml`. Adds the mass, centre of mass and inertia of every body, the servo settings of every joint, and one position servo (actuator) per joint. Each part's centre of mass and inertia come from its STL shape, assuming uniform density.

| Part | Mass from |
|---|---|
| Leg plastic parts | `drosophibot_plastic_props.csv` (solver), split across a segment's parts by volume |
| MX-28 | 82.7 g each, horn included (solver) |
| XM540-W270 | 165 g each (e-Manual) |
| NUC (lab weight), abdomen, Thorax Hind Mid Combo, Thorax Front, Thorax Brace Bar | Weighed (`MEASURED_MASS_KG` in the script) |
| Middle and hind leg mounts, two FR07 brackets, winch interface | Not weighed: the leg plastic's average density (1.14 g/cm³) × CAD volume |

The robot comes to 3.69 kg: weighed parts 21%, servos 63%, leg plastic 13%, estimated parts 4% (`report/report_tables.py` prints the full table). The 600 g NUC on the abdomen is the dissertation's lab weight; there is no separate ballast.

|  | MX-28 (ThC1, ThC3, TrF, FTi) | XM540-W270 (CTr) |
|---|---|---|
| Stiffness (position gain) | 8.4 N·m/rad (solver; dissertation Table 3.4) | 49 N·m/rad (e-Manual position controller at the default P gain 800) |
| Damping | 0.41 N·m·s/rad (dissertation pendulum test, recomputed, below) | 3.37 N·m·s/rad (stall torque / no-load speed) |
| Armature (rotor inertia) | 9.54×10⁻³ kg·m² (dissertation Sec. 3.3.2) | 0.0398 kg·m² (measured at WVU) |
| Torque limit | 2.5 N·m (e-Manual, 12 V) | 10.6 N·m (e-Manual, 12 V) |

The MX-28 damping: the dissertation gives 4.50 from a pendulum test, but divides by the pendulum's mass where a rotating pendulum needs its moment of inertia. Redone: c = 4.50 × (J_act + J_pend) / m_pend = 4.50 × (0.0095 + 0.1797) / 2.065 = 0.41 N·m·s/rad. The datasheet gives a close estimate: 2.5 N·m / 5.76 rad/s = 0.43. Clarus Goldsmith confirmed the value.

**`add_floor_and_gravity.py`** → `full_fly_physics_gravity.xml`, the free-standing robot. It adds a free joint on the torso, gravity, a flat floor at z = 0, contacts between the floor and the six foot tips, a 1 ms time step, and a `standing` keyframe at the solver's resting pose (lowest foot 0.5 mm above the floor). `full_fly_physics.xml` stays as it is, for the check in the air.

## Step 5: Check the model against the solver's gait (Results A1)

```bash
.venv/bin/python shirley-testing/part_a_model/gait_playback.py --check
.venv/bin/python shirley-testing/part_a_model/standing_test.py
.venv/bin/python shirley-testing/part_a_model/walk_test.py
.venv/bin/python shirley-testing/part_a_model/walk_test.py --ideal
```

**In the air: ****`gait_playback.py --check`****.** Plays the solver's gait on `full_fly_physics.xml` (torso fixed, no floor), each solver angle sent to its joint unchanged. Played right, the feet trace the flat ground the gait was planned on, like a treadmill: in stance each foot stays at one height and slides straight back, at the same speed for every leg. A wrong joint direction or zero breaks this. Expected:

- No gait angle is outside an enforced limit. The hind FTi passes its soft limit (−56.6°, 14% of the cycle): a warning.
- Per leg, the lowest point of the foot in stance: flatness 0.3–0.8 mm; ground height −154 (hind), −151 (middle), −146 mm (front); slide backward −74, −66, −59 mm/s.

Without `--check` it opens the viewer (`.venv/bin/mjpython`). `--mode actuated` drives the joints through the servos instead of setting them.

**Standing: ****`standing_test.py`****.** Loads `full_fly_physics_gravity.xml` at the `standing` pose and lets go, with every servo holding that pose. Expected: all six feet down within 0.25 s; after 10 s the body is 14.8 mm lower, pitch 0.3°, roll 0°; no servo at its torque limit; the largest joint error 5.5° (hind TrF).

**Walking: ****`walk_test.py`****.** Stands 3 s, blends into the gait over 1 s, then plays 5 gait cycles. Expected: 161 mm per cycle against 142 mm planned (806 mm over 5 cycles), 12 mm sideways, under 1° of turning, pitch 0.4°; each foot down 63–70% of the time against 60% planned; the hind FTi at −56.5° for 14% of the time (warning). Add `--view` to watch (`mjpython`). `--ideal` repeats the walk with ideal servos (50× the gain, no torque limit, as in Part B): 141 mm per cycle, so the extra distance comes mostly from the soft servos.

The A1 figures: `report/report_figures.py` draws the foot in the air (`Results-A1a_air_foot_paths.png`: the model's foot within 0.4–2.9 mm of the solver's, median per leg), and `report/part_a_walk_figure.py` the left hind leg while walking (`Results-A1b_designed_gait_walk_LH.png`).

## Step 6: Compare the designed gait with the fly (Results A2)

```bash
.venv/bin/python shirley-testing/part_b_retargeting/fly_stance.py
.venv/bin/python shirley-testing/part_a_model/compare_solver_vs_fly.py
```

**`fly_stance.py`** (in Part B's folder, because Part B uses it throughout). Replays the recorded fly walk in NeuroMechFly and reads when each foot is down from its ground force. Writes `outputs/stance_check/nmf_stance.npz`. The Part B guide explains it.

**`compare_solver_vs_fly.py`****.** Puts the designed gait and the fly (scaled ×170 in length, slowed ×22.2 to the same 2.02 s step) in one frame, and measures per leg: step length, foot lift and duty factor (the share of the step the foot is down). Writes `outputs/solver_vs_fly/summary.csv` and `foot_paths.png`; `report/report_figures.py` draws the report figure `Results-A2_solver_vs_fly.png`. Expected, front and middle legs: the fly steps 97–120 mm against 85–97 mm, lifts 102–146 mm against 61–72 mm, duty factor 0.56–0.67 against 0.68. Body above the feet: fly 143 mm, designed gait 184 mm. The hind legs are not compared: NeuroMechFly's hind feet stay down most of the time (duty factor 0.78–0.98, only 3 right hind steps).

## Report figures and tables from Part A

All are written to `outputs/report_figures/` under the names `main.tex` uses. Copy them into Overleaf's `image/` folder.

**Figures not in the report.** Where a report figure shows only some legs or joints, the same figure for every leg or joint is in `outputs/report_figures/not_in_report/`, named after the report figure it belongs to (list in `outputs/README.md`). For Part A: `Results-A1a_air_foot_paths_all_legs.png` and `Results-A2_solver_vs_fly_all_legs.png` (all six legs; the report shows the left legs), and `Results-A1b_designed_gait_walk_<leg>.png` (one per leg; the report shows the left hind). They are drawn by `report/report_figures.py --all-legs` and `report/part_a_walk_figure.py --all-legs`, which `run_all.sh figures` runs.

| Report | File | Made by |
|---|---|---|
| Methods overview | `Methods-0_pipeline.png` | `report/figure_methods_pipeline.py` (diagram; script not in the GitHub copy) |
| Methods A1, building the model | `Methods-A1_build_steps.png` | `report/figure_build_steps.py` (diagram; script not in the GitHub copy) |
| Methods A1, the model | `Methods-A1_mujoco_screenshot.png` | Screenshot of the MuJoCo viewer (image only, in `report/report_latex/image/`) |
| Methods A, mass and servo tables | Tables in `main.tex` | `report/report_tables.py` prints them |
| Results A1, in the air | `Results-A1a_air_foot_paths.png` | `report/report_figures.py` |
| Results A1, walking | `Results-A1b_designed_gait_walk_LH.png` | `report/part_a_walk_figure.py` |
| Results A2 | `Results-A2_solver_vs_fly.png` | `report/report_figures.py` (from `compare_solver_vs_fly.py`) |

## Files

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `fusion_scripts/DumpTree/DumpTree.py` (Fusion 360) | Full Robot design | `fusion_tree.csv`, `fusion_tree_joints.csv` |
| 1 | `fusion_scripts/ExportMeshes/ExportMeshes.py` (Fusion 360) | Full Robot design | `stls/*.stl`, `manifest.csv` |
| 2b | `matlab/rerun_solver_uniform_floor.m` (+ `design_drosophibot_mac.m`) | Original solver run | Uniform-floor solver run (in the BRDF-Solver folder) |
| 2c | `matlab/export_solver_results.m` | A solver run's `allVars.mat` | `solver_runs/<version>/`, `drosophibot_plastic_props.csv` |
| 3 | `build_full_fly.py` | CAD exports, `solver_runs/uniform_floor/` | `full_fly.xml` |
| 3 | `find_output_axis.py`, `solver_convention.py` (imported) | Servo meshes; solver kinematics | Joint points and axes; each joint's sign and zero |
| – | `gait_versions.py` (imported) | – | Where each gait's files are |
| 4 | `apply_joint_limits.py` (+ `soft_limits.py`) | `full_fly.xml`, `joint_limits.csv` | `full_fly_with_limits.xml` |
| 4 | `add_viewer_keyframes.py` | `full_fly_with_limits.xml` | `full_fly_with_limits_and_keyframes.xml` |
| 4 | `add_physical_props.py` | the above, `drosophibot_plastic_props.csv`, `stls/` | `full_fly_physics.xml` |
| 4 | `add_floor_and_gravity.py` | `full_fly_physics.xml`, `solver_rest_pose.mat` | `full_fly_physics_gravity.xml` |
| 5 | `gait_playback.py` | `full_fly_physics.xml`, the gait | Printed checks, or the viewer |
| 5 | `standing_test.py`, `walk_test.py` (`--ideal`) | `full_fly_physics_gravity.xml`, the gait | Printed results |
| 6 | `compare_solver_vs_fly.py` | The gait, the fly recording, `nmf_stance.npz` | `outputs/solver_vs_fly/` |

All in `part_a_model/` except `fly_stance.py` (`part_b_retargeting/`) and the figure scripts (`report/`).

## Model assumptions

- Joint directions and zeros follow the BRDF-Solver's convention, so solver angles drive the model unchanged.
- Uniform density inside every part.
- The unweighed mounts and brackets use the leg plastic's density. The weighed parts came out at 0.5–0.7 of that density, so these are probably too heavy.
- The XM540's stiffness and damping are estimates from its e-Manual. Its no-load top speed is not modelled (Part C1 measures it).
- No joint friction. Only the six foot tips touch the floor.

## Other tests (archive and tools)

These were tried while building the model. The report does not use them, and `run_all.sh` does not run them. The `archive/` folder is only in the author's copy, not on GitHub.

- **Incremental build** (`archive/part_a_incremental_build/`). The model was first built one joint (`build_parent_child_xml_testv1.py`), then one middle leg (`build_mid_leg.py`), to check the frame math, before `build_full_fly.py` built the whole robot.
- **The per-leg floor gait** (`--gait per_leg` on `gait_playback.py`, `standing_test.py`, `walk_test.py`). The solver's original gait, planned for the real robot's sag and gear play, which the model does not have. In the model it lifts the hind CTr to 64.7°, past its 58° stop. Standing, the body sinks 24.3 mm and pitches 2.3°. Walking, the front feet are down only 23–25% of the time. So the model uses the uniform-floor gait.
- **`tools/joint_gap_check.py`****.** The smallest distance between two CAD parts, to see which parts are bolted together. Used to work out the body tree.
- **`tools/view_light.py`** opens the standing robot in the viewer in a light scene (used for the report's renders). **`tools/wasm_viewer/`** is a browser viewer of the model (`build_viewer_assets.py` writes its files; open `viewer.html`).
- **Drosophibot in flygym** (`archive/flygym_integration/`). The model wrapped as a flygym fly model, and the designed gait walked through flygym's own simulation. Not used: the report runs the MuJoCo model directly.
