"""
apply_joint_limits.py

Reads joint_limits.csv and writes those ranges into every <joint> tag in
full_fly.xml, converting degrees -> radians and adding limited="true" so MuJoCo
actually enforces them. Limits are in the BRDF-Solver's joint-angle convention,
which build_full_fly.py gives the model.

Where the limits come from (joint_limits.csv, "source" column):
  - Mid/hind CTr: hardware stops measured on the robot from each joint's zero
    (C. Goldsmith, 2026-11-02). Hard: enforced as given. The per-leg gait goes
    past the hind one (64.7) in swing.
  - FTi: the hardware range is +-45 with the current tibia, but it is SOFT (the
    tibia could be modified for more range). joint_limits.csv keeps it in the
    soft_lower/upper_deg columns: not enforced, but gait_playback.py --check,
    walk_test.py and retarget_fly_recording.py print a warning when an angle
    goes past it (soft_limits.py). The enforced range is +-45 widened only where
    a solver gait needs more: hind FTi lower -61 (gaits reach -56.6 / -60.3).
  - Every other joint: dissertation Table 4.1.
  - Hind and middle legs have separate rows (Table 4.1 lumps them together).

Matching logic:
  - Every joint in the XML is named "{joint_type}_{legname}", e.g.
    "CTr_mid1", "ThC3_frontL".
  - joint_type = the part before the first underscore (CTr, TrF, FTi,
    ThC1, ThC3).
  - leg_group = "Front Leg", "Middle Leg" or "Hind Leg" from the leg name
    (front*, mid*, hind*), matching the CSV's leg_group column.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_a_model/apply_joint_limits.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import re
import csv
import math

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(PATHS.PART_A, "joint_limits.csv")
INPUT_XML = os.path.join(PATHS.PART_A, "full_fly.xml")
OUTPUT_XML = os.path.join(PATHS.PART_A, "full_fly_with_limits.xml")


def load_limits(csv_path):
    """Returns {(leg_group, joint_type): (lower_deg, upper_deg)}."""
    limits = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["leg_group"].strip(), row["joint"].strip())
            limits[key] = (float(row["lower_limit_deg"]), float(row["upper_limit_deg"]))
    return limits


def joint_type_and_leg_group(joint_name):
    """'CTr_mid1' -> ('CTr', 'Middle Leg'); 'FTi_hind2' -> ('FTi', 'Hind Leg');
    'ThC3_frontL' -> ('ThC3', 'Front Leg')."""
    joint_type = joint_name.split("_")[0]
    leg = joint_name.lower()
    if "front" in leg:
        leg_group = "Front Leg"
    elif "mid" in leg:
        leg_group = "Middle Leg"
    elif "hind" in leg:
        leg_group = "Hind Leg"
    else:
        raise ValueError(f"Cannot tell which leg '{joint_name}' belongs to.")
    return joint_type, leg_group


# Matches one whole <joint .../> tag so we can rewrite its range= and
# add limited= without disturbing anything else in the file.
JOINT_TAG_RE = re.compile(r'<joint\b[^>]*?/>')
NAME_RE = re.compile(r'name="([^"]+)"')
RANGE_RE = re.compile(r'range="[^"]*"')
LIMITED_RE = re.compile(r'\blimited="[^"]*"')


def rewrite_joint_tag(tag, limits):
    name = NAME_RE.search(tag).group(1)
    joint_type, leg_group = joint_type_and_leg_group(name)
    key = (leg_group, joint_type)
    if key not in limits:
        raise KeyError(f"No limit found for joint '{name}' (looked up {key}). "
                        f"Check joint_limits.csv covers every joint type.")
    lo_deg, hi_deg = limits[key]
    lo_rad, hi_rad = math.radians(lo_deg), math.radians(hi_deg)
    new_range = f'range="{lo_rad:.5f} {hi_rad:.5f}"'

    new_tag = RANGE_RE.sub(new_range, tag)
    if LIMITED_RE.search(new_tag):
        new_tag = LIMITED_RE.sub('limited="true"', new_tag)
    else:
        # insert right after the tag name
        new_tag = new_tag.replace("<joint ", '<joint limited="true" ', 1)
    return new_tag, name, lo_deg, hi_deg


def main():
    limits = load_limits(INPUT_CSV)
    with open(INPUT_XML) as f:
        xml_text = f.read()

    applied = []

    def replace(match):
        new_tag, name, lo_deg, hi_deg = rewrite_joint_tag(match.group(0), limits)
        applied.append((name, lo_deg, hi_deg))
        return new_tag

    new_xml_text = JOINT_TAG_RE.sub(replace, xml_text)

    with open(OUTPUT_XML, "w") as f:
        f.write(new_xml_text)

    from soft_limits import load_soft_limits
    soft = load_soft_limits()
    print(f"Updated {len(applied)} joints in {os.path.basename(OUTPUT_XML)} "
          "(enforced range; soft = current hardware range, warned about, not enforced):\n")
    for name, lo_deg, hi_deg in applied:
        s = (f"   soft {math.degrees(soft[name][0]):.0f} to {math.degrees(soft[name][1]):.0f}"
             if name in soft else "")
        print(f"  {name:16s}  {lo_deg:>6.1f} deg to {hi_deg:>6.1f} deg{s}")


if __name__ == "__main__":
    main()