# Robot logs

One CSV per run, written by `run_robot.py`, `leg_test.py` or `servo_speed_test.py`. The name says what the run
was: `<plan>_<air|floor>_<all22 | ids…>_<gains>_<date>_<time>.csv`. Each row is one 40 ms tick. The columns are
the time, then every servo's position, load and goal (positions in servo units, 0.088° each). Speed-test logs
hold the time, goal, position and speed of one servo. `analyze_robot_log.py` and `plot_robot_vs_sim.py` write
their figures next to the log.

## Final runs (this folder): the report's numbers

| Report | Log | Run |
|---|---|---|
| C1 | `plan_D_slow22.2_speedtest_id0_default_2026-11-30_105217.csv` | Spare XM540, no load, left hind CTr at 22.2× |
| C1 | `plan_D_slow30_speedtest_id0_default_2026-11-30_111017.csv` | Same, at 30× |
| C1 | `plan_D_slow40_speedtest_id0_default_2026-11-30_105453.csv` | Same, at 40× |
| C2 | `plan_D_slow30_air_ids10-11_P850_2026-11-30_143331.csv` | Right middle TrF and FTi (MX-28), in the air, P 850 |
| C2 | `plan_D_slow30_air_ids10-11_P1500_2026-11-30_144900.csv` | Same, P 1500 |
| C2 | `plan_D_slow30_air_ids10-11_P2000_2026-11-30_143701.csv` | Same, P 2000 (kept) |
| C2 | `plan_D_slow30_air_ids6-7-8_mx2000-xm6000_2026-12-07_115856.csv` | Left middle leg (XM540 CTr + MX-28s at P 2000), in the air, XM540 P 6000 |
| C2 | `plan_D_slow30_air_ids6-7-8_mx2000-xm5000_2026-12-07_120135.csv`, `…121113.csv` | Same, XM540 P 5000 (kept) |
| C3 | `plan_D48_slow30_air_all22_stiff_2026-12-07_164716.csv` | Whole robot, in the air, plan D48, stiff gains |
| C3, C4 | `plan_D48_slow30_floor_all22_stiff_2026-12-07_165516.csv` | Whole robot, on the floor: the run in the report's tables and figure |
| C3 | `plan_D48_slow30_floor_all22_stiff_2026-12-07_175318.csv` | The repeat floor run |
| C3 | `plan_D48_slow30_floor_all22_stiff_2026-12-14_145922.csv` | Sandpaper, walk 1: the run in the sandpaper figure |
| C3 | `plan_D48_slow30_floor_all22_stiff_2026-12-14_151032.csv` | Sandpaper, walk 2: repeatability |
| C3 | `plan_D48_slow30_air_all22_stiff_2026-12-14_150443.csv` | In the air, between the two sandpaper runs: checks the servos |

`plan_D48` is plan D re-solved with the hind knees limited to −48° (`knee48_stage.py`, `export_plan.py --knee48`).
"stiff" gains are MX-28 P 2000 and XM540 P 5000 (`gains.json`).

## early/: runs before the final settings

| Log | Run | Why it is not a final run |
|---|---|---|
| `plan_D_slow30_speedtest_id0_default_2026-11-30_110534.csv` | Speed test at 30× | Started before the servo reached its first position; repeated as 111017. |
| `…ids10-11_mx1500-xm2449_2026-11-30_*.csv`, `…ids7-8_*_2026-11-30_*.csv` | Middle-leg walks while the gains were being chosen | Before the MX-28 gain was settled at P 2000. |
| `plan_D_slow30_air_all22_default_2026-12-07_140932.csv`, `…141510.csv` | First whole-robot walks in the air, default gains | Plan D before the re-solve with the −48° knee limit. |
| `plan_D_slow30_air_all22_stiff_2026-12-07_144650.csv` | Whole robot in the air, stiff gains | Plan D before the re-solve. |
| `plan_D_slow30_floor_all22_default_2026-12-07_145330.csv` | First floor walk, default gains | Stopped at 18.9 s: a loaded servo switched off (factory overload protection). |
| `plan_D_slow30_floor_all22_stiff_2026-12-07_145452.csv` | First floor walk, stiff gains | Stopped at 19.3 s, same reason. |
| `plan_D_slow30_floor_all22_stiff_2026-12-07_155519.csv` | Floor walk with overload protection off | Stopped at 19.3 s by an early version of `run_robot.py`, which stopped a walk when a joint fell 15° behind (removed since). |
| `plan_D_slow30_floor_all22_stiff_2026-12-07_160340.csv`, `…162130.csv` | Full 60 s floor walks | Plan D before the re-solve with the −48° knee limit. |
