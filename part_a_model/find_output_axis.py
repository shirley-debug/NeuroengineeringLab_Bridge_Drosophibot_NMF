"""
find_output_axis.py

Generic version of the manual check we did earlier: given ANY servo mesh
(in its own local frame), automatically find its output-shaft face --
a tight circular ring sitting on one of the part's own local axes -- and
return the local point + axis to use as that joint's location/direction.

Works by slicing a thin layer of vertices near each of the 6 extremes of
the mesh's bounding box (+x,-x,+y,-y,+z,-z) and checking how "circular"
that slice is: a real circular face has all its points sitting at almost
exactly the same radius from the slice's own center (tiny r_std). A flat
rectangular mounting face, by contrast, has points scattered across a
range of radii (large r_std). We pick whichever face is the tightest ring.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import numpy as np
import trimesh


def find_output_axis(mesh, slice_thickness=0.15, min_points=8):
    """
    Returns (local_point, local_axis, info) for the most circular face
    found on this mesh. local_axis always points OUTWARD from the mesh
    (away from its center), so it's consistent regardless of which side
    of the bounding box the ring was found on.

    Raises if no face looks convincingly circular (r_std/r_mean too high),
    since that means this mesh probably isn't a servo with a clean output
    face, and the result shouldn't be trusted.
    """
    V = mesh.vertices
    bounds = mesh.bounds          # shape (2,3): [min_xyz, max_xyz]
    mesh_center = V.mean(axis=0)

    candidates = []
    for axis in range(3):
        for sign, val in [(-1, bounds[0, axis]), (+1, bounds[1, axis])]:
            mask = np.abs(V[:, axis] - val) < slice_thickness
            pts = V[mask]
            if len(pts) < min_points:
                continue
            other = [a for a in range(3) if a != axis]
            planar = pts[:, other]
            center_planar = planar.mean(axis=0)
            r = np.linalg.norm(planar - center_planar, axis=1)
            tightness = r.std() / max(r.mean(), 1e-6)   # coefficient of variation
            local_point = np.zeros(3)
            local_point[axis] = val
            local_point[other] = center_planar
            local_axis = np.zeros(3)
            local_axis[axis] = 1.0
            # make sure it points outward, away from the mesh's own center
            if np.dot(local_point - mesh_center, local_axis) < 0:
                local_axis = -local_axis
            candidates.append({
                "axis_idx": axis, "sign": sign, "n_points": len(pts),
                "radius": r.mean(), "tightness": tightness,
                "local_point": local_point, "local_axis": local_axis,
            })

    candidates.sort(key=lambda c: c["tightness"])
    best = candidates[0]

    if best["tightness"] > 0.05:   # not a clean circle -- don't trust it silently
        raise ValueError(
            f"No convincingly circular face found (best tightness={best['tightness']:.3f}, "
            f"n_points={best['n_points']}). This mesh may not have a clean output face, "
            f"or slice_thickness may need adjusting. Inspect `candidates` manually."
        )

    return best["local_point"], best["local_axis"], best


if __name__ == "__main__":
    for fname in ["XM-540.N101.I101.stl", "MX-28T_R.stl"]:
        m = trimesh.load(f"/tmp/stls/fly_stls/{fname}")
        if hasattr(m, "dump"):
            m = trimesh.util.concatenate(m.dump())
        point, axis, info = find_output_axis(m)
        print(f"{fname}:")
        print(f"  local_point = {np.round(point, 3)}")
        print(f"  local_axis  = {np.round(axis, 3)}")
        print(f"  (radius={info['radius']:.2f}mm, tightness={info['tightness']:.4f}, "
              f"n_points={info['n_points']})")
        print()
