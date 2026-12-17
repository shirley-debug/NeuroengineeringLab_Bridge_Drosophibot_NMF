"""
report_tables.py

Prints the two parameter tables for the report (Methods A2): the mass of every part of the
model and where each value comes from, and the servo (actuator) parameters. Uses the same
classification and sources as add_physical_props.py, without writing anything.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/report/report_tables.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import csv
import os
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import add_physical_props as ap      # noqa: E402

NICE = {"MX-28T_R.stl": "MX-28 servo", "XM-540.N101.I101.stl": "XM540 servo"}


def main():
    root = ET.parse(ap.INPUT_XML).getroot()
    mesh_file = {m.get("name"): m.get("file") for m in root.iter("mesh")}
    plastic = {(r["leg"], int(r["segment_idx"])): r for r in csv.DictReader(open(ap.PLASTIC_CSV))}
    parts = []
    for body in root.iter("body"):
        name = body.get("name")
        leg = next((p for p in ap.LEG_CSV_NAME if name.startswith(p + "_")), None)
        seg_map = ap.FRONT_SEGMENTS if leg and leg.startswith("front") else ap.MID_HIND_SEGMENTS
        for g in body.findall("geom"):
            if g.get("type") != "mesh":
                continue
            stl = mesh_file[g.get("mesh")]
            if stl.startswith(ap.HORN_PREFIX):
                kind, key = "horn", None
            elif stl in ap.SERVOS:
                kind, key = "servo", stl
            elif leg and stl in seg_map:
                kind, key = "leg_plastic", (ap.LEG_CSV_NAME[leg], seg_map[stl])
            elif stl in ap.MEASURED_MASS_KG:
                kind, key = "weighed", None
            else:
                kind, key = "other_plastic", None
            parts.append((stl, kind, key, leg))
    seg_volume = {}
    for stl, kind, key, _ in parts:
        if kind == "leg_plastic":
            seg_volume[key] = seg_volume.get(key, 0.0) + ap.load_mesh(stl).volume
    density = sum(float(plastic[k]["plastic_mass"]) for k in seg_volume) / sum(seg_volume.values())
    source = {"servo": "datasheet (e-Manual) / BRDF-Solver", "leg_plastic": "BRDF-Solver leg model (plasticMass)",
              "weighed": "weighed on the robot", "other_plastic": "ESTIMATED: our density estimate x CAD volume",
              "horn": "inside the servo mass (0 g)"}
    rows = {}
    for stl, kind, key, leg in parts:
        if kind == "horn":
            m = 0.0
        elif kind == "servo":
            m = ap.SERVOS[stl]["mass"]
        elif kind == "leg_plastic":
            m = float(plastic[key]["plastic_mass"]) * ap.load_mesh(stl).volume / seg_volume[key]
        elif kind == "weighed":
            m = ap.MEASURED_MASS_KG[stl]
        else:
            m = density * ap.load_mesh(stl).volume
        group = "front" if leg and leg.startswith("front") else ("mid/hind" if leg else "body")
        label = NICE.get(stl, stl.replace(".stl", "").replace("_", " "))
        if kind == "leg_plastic":
            label = f"{label} ({group} leg)"
        k = (label, kind)
        n, tot = rows.get(k, (0, 0.0))
        rows[k] = (n + 1, tot + m)
    total = sum(t for _, t in rows.values())
    print(f"Plastic density estimate (from the leg parts): {density * 1e-3:.3f} g/cm^3; total robot mass {total * 1000:.0f} g\n")
    print("part | count | mass each (g) | total (g) | source")
    order = ["weighed", "servo", "leg_plastic", "other_plastic", "horn"]
    for kind in order:
        for (label, kd), (n, tot) in sorted(rows.items(), key=lambda kv: -kv[1][1]):
            if kd != kind or (kind == "horn"):
                continue
            print(f"{label} | {n} | {tot / n * 1000:.1f} | {tot * 1000:.1f} | {source[kind]}")
    by_kind = {}
    for (label, kd), (n, tot) in rows.items():
        by_kind[kd] = by_kind.get(kd, 0) + tot
    print("\nby source: " + ", ".join(f"{k} {v * 1000:.0f} g ({v / total:.0%})" for k, v in by_kind.items()))


if __name__ == "__main__":
    main()
