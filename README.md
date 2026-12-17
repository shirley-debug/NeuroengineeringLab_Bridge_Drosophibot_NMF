# Replaying a fly walk on Drosophibot II

Code, data and robot logs of the EPFL semester project. The report's LaTeX is in `report/report_latex/`
(a copy of the Overleaf project; not in the GitHub copy).

## Replication guides

In `guides/`. Read them in this order. Each gives, step by step, the command, what the script reads and
writes, and the numbers it should print, then lists the tests that were tried and dropped.

1. [Part A: the Drosophibot MuJoCo model](guides/A_model.md)
2. [Part B: retargeting a fly walk](guides/B_retargeting.md)
3. [Part C: the real robot](guides/C_real_robot.md)

## Setup

This folder runs inside a clone of [flygym](https://github.com/NeLy-EPFL/flygym), as `flygym/shirley-testing/`,
with QuickIK 2 in its own environment next to it:

```
FlyRobotics/
  flygym/                 flygym repository (its .venv: uv sync)
    shirley-testing/      this repository
  quickik2/.venv/         QuickIK 2's own Python environment
```

```bash
git clone https://github.com/NeLy-EPFL/flygym.git
cd flygym && uv sync
git clone https://github.com/shirley-debug/NeuroengineeringLab_Bridge_Drosophibot_NMF.git shirley-testing
```

Nothing in flygym itself is changed. `project_paths.py` holds every path.

## Rerun everything

From `flygym/`, with the flygym environment (`uv sync`) and QuickIK 2 in `FlyRobotics/quickik2/.venv`:

```bash
bash shirley-testing/run_all.sh            # everything, about 4 minutes
bash shirley-testing/run_all.sh B          # one part: A, B, C or figures
```

Not in `run_all.sh`: the Fusion 360 and MATLAB exports (Part A, steps 1–2) and the robot runs (Part C).
Their outputs and logs are in this folder.

## Not in the GitHub copy

- The dissertation PDF (Goldsmith 2025), which only `report/report_figures.py` reads, for the Abstract figure.
  Without it, that one figure is skipped.
- The phone videos and photos of the robot (`media/`) and the video made from them (`outputs/videos/`).
- The report's LaTeX (`report/report_latex/`), the presentation (`report/final_presentation/`,
  `report/slide_figures.py`) and earlier attempts (`archive/`).
- The scripts of the three one-off diagrams in Methods (overview, model build steps, Part B pipeline).
  Their images are still in `outputs/report_figures/`; `run_all.sh` skips them.

## Folders

| Folder | Content |
|---|---|
| `part_a_model/` | Part A: CAD and solver exports, the scripts that build the model, the models (`*.xml`), the checks |
| `part_b_retargeting/` | Part B: fly walk → robot plan → simulation |
| `part_c_real_robot/` | Part C: plans for the robot, the robot scripts, `logs/` and their analysis |
| `report/` | Scripts for the report's figures and tables (many Results figures are drawn here; `outputs/README.md` lists which), `report_latex/`, `final_presentation/` |
| `guides/` | The three replication guides (above) |
| `tools/` | Viewers and checks used along the way; not needed to reproduce a number |
| `outputs/` | Everything the scripts write; `outputs/README.md` maps each folder to the report section, and says where the figures for every leg are |
| `media/` | Phone videos and photos of the real robot (see `media/README.md`) |
| `archive/` | Earlier attempts, not used in the report (see `archive/README.md`) |
| `project_paths.py` | Every folder in one place; each script imports it |
