"""
add_viewer_keyframes.py

MuJoCo's Reset button doesn't go to qpos=0 -- it goes to qpos0, which
MuJoCo's compiler sets equal to each joint's ref= value by default (i.e.
the CAD export pose, since that's what ref anchors). There's no way to
change what Reset does from the XML.

What you CAN do: add named <key> entries. In the MuJoCo viewer
(python -m mujoco.viewer, or the standalone `simulate` app), open the
"Simulation" tab -> "key" selector: pick a key by name and click "Load",
or just press its index as a number key (0, 1, 2, ...) if it's one of the
first 10 keyframes. That jumps straight to it, no custom code needed.

Adds two keyframes to full_fly_with_limits.xml:
  - "measurement_zero" : qpos = 0 for every joint (the BRDF-Solver's
                          zero pose, set by build_full_fly.py)
  - "range_midpoint"   : qpos = midpoint of each joint's Table 4.1
                          range= (a generic "centered" pose, not tied to
                          any dissertation table -- just (lo+hi)/2)

Run this AFTER apply_joint_limits.py (it reads each joint's already-
written range= to compute the midpoint).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import os
import re
import math

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_XML = os.path.join(PATHS.PART_A, "full_fly_with_limits.xml")
OUTPUT_XML = os.path.join(PATHS.PART_A, "full_fly_with_limits_and_keyframes.xml")

JOINT_RE = re.compile(
    r'<joint\b[^>]*?\bname="([^"]+)"[^>]*?\brange="([-\d.eE]+)\s+([-\d.eE]+)"[^>]*?/>'
)


def main():
    with open(INPUT_XML) as f:
        xml_text = f.read()

    joints = JOINT_RE.findall(xml_text)
    if not joints:
        raise RuntimeError("No <joint range=...> tags found -- run apply_joint_limits.py first.")

    zero_qpos = " ".join("0.00000" for _ in joints)
    mid_qpos = " ".join(f"{(float(lo) + float(hi)) / 2:.5f}" for _, lo, hi in joints)

    keyframe_xml = (
        "  <keyframe>\n"
        f'    <key name="measurement_zero" qpos="{zero_qpos}"/>\n'
        f'    <key name="range_midpoint" qpos="{mid_qpos}"/>\n'
        "  </keyframe>\n"
    )

    if "<keyframe>" in xml_text:
        xml_text = re.sub(r"<keyframe>.*?</keyframe>\n?", "", xml_text, flags=re.S)
    xml_text = xml_text.replace("</mujoco>", keyframe_xml + "</mujoco>")

    with open(OUTPUT_XML, "w") as f:
        f.write(xml_text)

    print(f"Added 2 keyframes for {len(joints)} joints:")
    print("  key 0 'measurement_zero' -> all zeros (solver zero pose)")
    print("  key 1 'range_midpoint'   -> midpoint of each joint's Table 4.1 range")
    print("\nIn the viewer: Simulation tab -> key dropdown -> pick one -> Load")
    print("(or press '0' / '1' on the keyboard once the sim is focused)")


if __name__ == "__main__":
    main()