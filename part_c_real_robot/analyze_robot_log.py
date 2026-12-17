"""
analyze_robot_log.py   (run on your laptop, in the flygym environment, after a robot run)

Reads any walk log from run_robot.py or leg_test.py (t_s, then pos<ID>, load<ID>, goal<ID> for every
servo that ran; raw servo units). Log names say what the run was:
    plan_D_slow30_<air|floor>_<all22|ids10-11>_<default|stiff|P1500>_<date>.csv
and reports, per servo:
  - joint tracking: RMS and worst |actual - goal| in degrees (RMS over time per joint, the simulation's M4).
    The scripts read the position right after sending that tick's goal, so the error is taken against
    the goal of the tick before (removes that 40 ms read delay; the raw same-tick mean is printed too).
  - load: MX-28 Present Load in % of its maximum, XM540 Present Current in A (99th percentile of |.|)
  - control-loop timing
  - FLOOR runs only: the simulation's value for the same joint and servo setting
    (servo_stiff_stage.py --slow <slow>). The simulation walks on the floor, so an AIR run is not
    compared with it (in the air the joints carry no body weight).
and saves a figure (goal vs actual, every joint) per leg that ran.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_c_real_robot/analyze_robot_log.py shirley-testing/part_c_real_robot/logs/<log>.csv
    ... --sim shirley-testing/outputs/servo_stiff_slow30/summary.csv    (default: from the log's name)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import argparse
import csv
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from export_plan import ID_TO_JOINT, XM540_IDS                         # noqa: E402

UNIT_DEG = 0.088
LEG_OF = {"hind1": "lh", "hind2": "rh", "mid1": "lm", "mid2": "rm", "frontL": "lf", "frontR": "rf"}
SIM_SETTING = {"stiff": "Stiffest tested (48 / 150)", "default": "Servos as built"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--sim", default=None)
    a = ap.parse_args()
    name = os.path.basename(a.log)
    slow = (re.search(r"slow([0-9.]+?)_", name) or [None, "30"])[1]
    where = "floor" if "_floor_" in name else "air"
    setting = "stiff" if "_stiff_" in name else ("default" if "_default_" in name else None)
    if a.sim is None:
        a.sim = os.path.join(PATHS.OUTPUTS, f"servo_stiff_slow{slow}", "summary.csv")

    d = np.genfromtxt(a.log, delimiter=",", names=True)
    ids = [int(c[3:]) for c in d.dtype.names if c.startswith("pos")]   # the servos that ran
    t = d["t_s"]
    pos = np.stack([d[f"pos{i}"] for i in ids], 1)
    load = np.stack([d[f"load{i}"] for i in ids], 1)
    goal = np.stack([d[f"goal{i}"] for i in ids], 1)
    raw = (pos - goal) * UNIT_DEG
    err = (pos[1:] - goal[:-1]) * UNIT_DEG                             # vs the previous tick's goal (see above)
    rms, worst = np.sqrt(np.mean(err ** 2, 0)), np.abs(err).max(0)
    rms_raw = np.sqrt(np.mean(raw ** 2, 0))

    sim = {}
    if where == "floor" and setting:
        if os.path.exists(a.sim):
            for r in csv.DictReader(open(a.sim)):
                if r["points"] == SIM_SETTING[setting]:
                    sim[r["leg"]] = r
        else:
            print(f"(no simulation summary at {a.sim}; run servo_stiff_stage.py --slow {slow} first)")

    dt = np.diff(t)
    print(f"{name}: {where.upper()} run, servos {ids if len(ids) < 22 else 'all 22'}, {len(t)} ticks over {t[-1]:.1f} s "
          f"(tick {np.median(dt) * 1000:.0f} ms median); gains '{setting or name.split('_')[-3]}', slow x{slow}")
    if where == "air":
        print("  in the air: no comparison with the simulation (it walks on the floor, carrying the body)")
    print(f"\nID  joint         RMS err  worst" + ("   sim RMS" if sim else "") + "   load (99th pct)")
    for k, i in enumerate(ids):
        j = ID_TO_JOINT[i]
        jname, side = j.split("_")
        s = sim.get(LEG_OF[side], {}).get(f"{jname}_err_deg") if sim else None
        ld = np.percentile(np.abs(load[:, k]), 99)
        ld_s = f"{ld * 2.69e-3:.2f} A" if i in XM540_IDS else f"{ld / 10:.0f} %"
        sim_s = (f"   {float(s):6.1f}" if s else "        -") if sim else ""
        print(f"{i:2d}  {j:12s}  {rms[k]:5.1f}   {worst[k]:5.1f}{sim_s}    {ld_s}")
    print(f"\nrobot: tracking mean {rms.mean():.1f} deg, worst joint {rms.max():.1f} deg ({ID_TO_JOINT[ids[int(rms.argmax())]]})"
          f"   [same-tick, with the 40 ms read delay: mean {rms_raw.mean():.1f} deg]")
    if sim:
        sim_all = [float(r[k]) for r in sim.values() for k in r if k.endswith("_err_deg") and not k.startswith("plane")
                   and r[k] not in ("", "nan")]
        print(f"sim  : tracking mean {np.mean(sim_all):.1f} deg, worst joint {np.max(sim_all):.1f} deg")

    # one figure per leg that ran: goal vs actual
    base = os.path.splitext(a.log)[0]
    for side, leg in LEG_OF.items():
        cols = [k for k, i in enumerate(ids) if ID_TO_JOINT[i].endswith("_" + side)]
        if not cols:
            continue
        fig, axs = plt.subplots(len(cols), 1, figsize=(10, 1.8 * len(cols)), sharex=True, squeeze=False)
        for ax, k in zip(axs[:, 0], cols):
            ax.plot(t, (goal[:, k] - 2048) * UNIT_DEG, "k--", lw=1, label="goal (plan)")
            ax.plot(t, (pos[:, k] - 2048) * UNIT_DEG, color="#1baf7a", lw=1.2, label="actual")
            ax.set_ylabel(f"{ID_TO_JOINT[ids[k]].split('_')[0]} (deg)")
        axs[0, 0].legend(loc="upper right", fontsize=8, ncol=2)
        axs[0, 0].set_title(f"{leg.upper()}: goal vs actual ({where}, {setting or name.split('_')[-3]})")
        axs[-1, 0].set_xlabel("time (s)")
        fig.tight_layout()
        fig.savefig(f"{base}_joints_{leg}.png", dpi=150)
        plt.close(fig)
    print(f"figures: {base}_joints_<leg>.png")


if __name__ == "__main__":
    main()
