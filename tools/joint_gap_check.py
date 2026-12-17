"""
joint_gap_check.py

Computes the minimum 3D distance between pairs of exported CAD parts, to figure
out which parts are bolted together (near-zero gap) vs. which are just
sitting near each other with nothing connecting them.

WHY THIS EXISTS
----------------
In the Fusion assembly, every part's position is "baked in" as a fixed pose
(fusion_tree.csv gives you, for every occurrence, a 3x3 rotation matrix +
x/y/z translation). Parts that are bolted together in real life will end up
with their surfaces touching almost exactly (gap of a few hundredths to a
few tenths of a mm). Parts that just happen to be nearby but aren't
physically fastened will have a real gap (multiple mm).

So: load two parts in their true world position, find the closest point
between their two meshes, and read off the distance. Small gap = bolted
together (same rigid link). Big gap = not directly connected.

Note: distance alone can't tell you "this is a rotating joint" vs "this is a
bolt" -- both look like a tiny gap. You additionally need to know which
parts are motors (servos) to know where a real joint COULD be. See the
chat writeup for that reasoning; this script only produces the numbers.

INPUTS YOU NEED
----------------
1. fusion_tree.csv
   One row per CAD occurrence, columns: path, component, x_mm, y_mm, z_mm,
   r00..r22 (the 9 entries of the 3x3 rotation matrix). Produced by
   walking Fusion's browser tree and dumping each occurrence's transform.

2. manifest.csv
   Maps a component name -> the .stl filename it was exported to.
   Columns used here: component, file.

3. A folder of exported STL files (one per *unique part shape*, i.e. one
   file even if that shape appears many times in the assembly).

Edit the CONFIG block below to point at your own files, then run:
    python joint_gap_check.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import pandas as pd
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from itertools import combinations

# ----------------------------- CONFIG ---------------------------------- #

FUSION_TREE_CSV = os.path.join(PATHS.PART_A, "fusion_tree.csv")
MANIFEST_CSV = os.path.join(PATHS.PART_A, "manifest.csv")
STL_FOLDER = os.path.join(PATHS.PART_A, "stls")   # folder containing the exported .stl files

# The chain you want to check, as (path_suffix, component_name) pairs.
# `path_suffix` is appended to LEG_PREFIX to get the full path as it
# appears in fusion_tree.csv's "path" column.
# `component_name` must match fusion_tree.csv's "component" column exactly
# (this is what gets looked up in manifest.csv to find the .stl file).
LEG_PREFIX = "Middle Legs (Assembly):1+Full Leg (Assembly):1+"
CHAIN = [
    ("XM-540.N101.I101:1",        "XM-540.N101.I101"),
    ("Trochanter_XSeries:1",      "Trochanter_XSeries"),
    ("MX-28T_R:1",                "MX-28T_R"),
    ("HN07-N101:1",               "HN07-N101"),
    ("Femur:1",                   "Femur"),
    ("MX-28T_R:2",                "MX-28T_R"),
    ("HN07-N101:2",               "HN07-N101"),
    ("HN07-i101:1",               "HN07-i101"),
    ("Tibia Roomier:1",           "Tibia Roomier"),
    ("Tarsus Roomier:1",          "Tarsus Roomier"),
]

# Only print pairs whose gap is below this (mm). Everything above is
# clearly "not connected" and just clutters the output.
GAP_THRESHOLD_MM = 5.0

# ------------------------------------------------------------------------ #


def load_world_mesh(tree_df, comp_to_file, full_path, component_name):
    """
    Load one part's mesh and move it into world coordinates using its
    occurrence's position + rotation from fusion_tree.csv.
    """
    row = tree_df[tree_df.path == full_path]
    if len(row) == 0:
        print(f"  [!] path not found in fusion_tree.csv: {full_path}")
        return None
    row = row.iloc[0]

    fname = comp_to_file.get(component_name)
    if fname is None:
        print(f"  [!] no STL filename found in manifest.csv for: {component_name}")
        return None

    mesh = trimesh.load(f"{STL_FOLDER}/{fname}")
    if hasattr(mesh, "dump"):        # handle Scene objects (multi-body STLs)
        mesh = trimesh.util.concatenate(mesh.dump())

    R = np.array([
        [row.r00, row.r01, row.r02],
        [row.r10, row.r11, row.r12],
        [row.r20, row.r21, row.r22],
    ])
    t = np.array([row.x_mm, row.y_mm, row.z_mm])

    mesh = mesh.copy()
    mesh.vertices = mesh.vertices @ R.T + t   # rotate then translate
    return mesh


def min_gap_mm(mesh_a, mesh_b):
    """
    Minimum distance between any vertex of mesh_a and the surface of
    mesh_b (approximated as nearest-vertex distance, which is good enough
    at this scale -- true surface distance would need point-to-triangle
    queries, but vertex density on these meshes makes the difference
    negligible for a go/no-go "are these touching" check).
    """
    tree = cKDTree(mesh_b.vertices)
    d, _ = tree.query(mesh_a.vertices, k=1)
    return d.min()


def main():
    tree_df = pd.read_csv(FUSION_TREE_CSV)
    manifest_df = pd.read_csv(MANIFEST_CSV)
    comp_to_file = dict(zip(manifest_df.component, manifest_df.file))

    meshes = {}
    for suffix, component in CHAIN:
        full_path = LEG_PREFIX + suffix
        print(f"Loading {suffix} ...")
        mesh = load_world_mesh(tree_df, comp_to_file, full_path, component)
        if mesh is not None:
            meshes[suffix] = mesh

    print()
    print(f"Loaded {len(meshes)} / {len(CHAIN)} parts.\n")

    results = []
    for a, b in combinations(meshes.keys(), 2):
        gap = min_gap_mm(meshes[a], meshes[b])
        results.append((a, b, gap))

    results.sort(key=lambda r: r[2])   # smallest gap first

    print(f"{'Part A':28s} {'Part B':28s} {'min gap (mm)':>12s}")
    print("-" * 70)
    for a, b, gap in results:
        if gap < GAP_THRESHOLD_MM:
            flag = "  <-- essentially touching" if gap < 0.3 else ""
            print(f"{a:28s} {b:28s} {gap:12.3f}{flag}")


if __name__ == "__main__":
    main()
