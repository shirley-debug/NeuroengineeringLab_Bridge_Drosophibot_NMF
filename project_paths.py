"""project_paths.py: every folder of the project in one place.

Each script starts with two lines that find this file and import it:
    sys.path.insert(0, <project root>)
    import project_paths as PATHS
Importing it also puts the part folders on the import path, so a script in one part
can import a helper from another (e.g. part_b_retargeting/compare_mappings.py imports
part_a_model/standing_test.py).

    shirley-testing/
      part_a_model/         Part A: build the MuJoCo model and validate it (models, CAD, solver exports)
      part_b_retargeting/   Part B: fly walk -> robot plan (plan D) -> simulation
      part_c_real_robot/    Part C: the plan on the real robot, logs and their analysis
      report/               report and presentation figures, report_latex/ (Overleaf copy)
      tools/                viewers and checks used along the way (not needed to reproduce numbers)
      outputs/              everything the scripts write
      archive/              earlier attempts, not used by the report (see archive/README.md)
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))              # flygym/shirley-testing
PART_A = os.path.join(ROOT, "part_a_model")
PART_B = os.path.join(ROOT, "part_b_retargeting")
PART_C = os.path.join(ROOT, "part_c_real_robot")
REPORT = os.path.join(ROOT, "report")
TOOLS = os.path.join(ROOT, "tools")
OUTPUTS = os.path.join(ROOT, "outputs")
FLYGYM = os.path.dirname(ROOT)                                 # the flygym repo (its scripts/ folder is used too)
QUICKIK2_PY = os.path.join(os.path.dirname(FLYGYM), "quickik2", ".venv", "bin", "python")   # QuickIK 2's own environment

for _d in (PART_A, PART_B, os.path.join(PART_B, "quickik"), PART_C, REPORT, TOOLS):
    if _d not in sys.path:
        sys.path.append(_d)
