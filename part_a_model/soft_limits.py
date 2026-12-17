"""
soft_limits.py

Helper (imported, not run): soft joint limits from joint_limits.csv.

joint_limits.csv has two kinds of limit per joint:
  lower/upper_limit_deg   ENFORCED: written into the model by apply_joint_limits.py,
                          so MuJoCo stops the joint there.
  soft_lower/upper_deg    SOFT (only some joints, e.g. FTi): the current hardware's
                          range, which could be extended (C. Goldsmith: the tibia
                          could be modified). Not enforced; scripts print a warning
                          when a gait or the simulated robot goes past it.

    from soft_limits import load_soft_limits, soft_limit_report
    soft = load_soft_limits()                         # {joint name: (lo, hi) rad}
    for line in soft_limit_report(names, angles, soft):   # angles: (n, len(names)) rad
        print(line)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import csv
import math
import os

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LIMITS_CSV = os.path.join(PATHS.PART_A, "joint_limits.csv")
LEG_SUFFIXES = {"Hind Leg": ["hind1", "hind2"], "Middle Leg": ["mid1", "mid2"],
                "Front Leg": ["frontL", "frontR"]}


def load_soft_limits(csv_path=LIMITS_CSV):
    """{model joint name (e.g. 'FTi_hind1'): (lo_rad, hi_rad)} for joints with a
    soft limit."""
    out = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            lo, hi = (row.get("soft_lower_deg") or "").strip(), (row.get("soft_upper_deg") or "").strip()
            if not lo or not hi:
                continue
            for suffix in LEG_SUFFIXES[row["leg_group"].strip()]:
                out[f"{row['joint'].strip()}_{suffix}"] = (math.radians(float(lo)), math.radians(float(hi)))
    return out


TOLERANCE_DEG = 0.5   # ignore joints resting on a limit (contacts let them overshoot slightly)


def soft_limit_report(names, angles, soft=None, what="of the time"):
    """One warning line per joint whose angles go past its soft limit, or a single
    'all within' line. `angles` is (n_samples, len(names)) in radians."""
    soft = load_soft_limits() if soft is None else soft
    angles = np.atleast_2d(angles)
    lines = []
    for j, name in enumerate(names):
        if name not in soft:
            continue
        tol = math.radians(TOLERANCE_DEG)
        lo, hi = soft[name]
        a = angles[:, j]
        past = (a < lo - tol) | (a > hi + tol)
        if past.any():
            worst = a.min() if lo - a.min() > a.max() - hi else a.max()
            edge = lo if worst < lo else hi
            lines.append(f"   WARNING soft limit: {name} reaches {math.degrees(worst):6.1f} deg, "
                         f"{abs(math.degrees(worst - edge)):4.1f} past {math.degrees(edge):.0f} "
                         f"({past.mean():.0%} {what})")
    if not lines:
        checked = sorted(n for n in names if n in soft)
        lines.append(f"   All within their soft limits ({', '.join(checked) or 'none checked'}).")
    return lines
