"""
view_light.py

Opens the robot model in the MuJoCo viewer with a light scene (white sky, light floor with a
faint grid, brighter light), standing in the solver's resting pose, so screenshots for the
report are not dark. The viewer's own side panels stay dark; hide them with Tab (left panel)
and Shift+Tab (right panel) before taking a screenshot (macOS: Cmd+Shift+4).

Or skip the viewer and save a picture directly with --png (same light scene).

USAGE (from flygym/):
    .venv/bin/python shirley-testing/tools/view_light.py                       # interactive viewer
    .venv/bin/python shirley-testing/tools/view_light.py --png robot_light.png # picture, default camera
    .venv/bin/python shirley-testing/tools/view_light.py --png robot_side.png --azimuth 180 --elevation -10
    .venv/bin/python shirley-testing/tools/view_light.py --png robot_axes.png --axes   # with hinge axes
Options for --png: --azimuth, --elevation (deg), --distance (m), --width, --height (pixels).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402  (every folder; also puts the part folders on the import path)
import argparse
import os

import mujoco
import mujoco.viewer

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(PATHS.PART_A, "full_fly_physics_gravity.xml")


def light_model():
    spec = mujoco.MjSpec.from_file(XML)
    spec.add_texture(name="light_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[1.0, 1.0, 1.0], rgb2=[0.86, 0.89, 0.93], width=512, height=512)
    spec.add_texture(name="light_grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.99, 0.99, 0.98], rgb2=[0.94, 0.94, 0.93], width=512, height=512)
    mat = spec.add_material(name="light_floor", texrepeat=[12, 12], reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "light_grid"
    for g in spec.geoms:
        if g.name == "floor":
            g.material = "light_floor"
            g.rgba = [1, 1, 1, 1]
    spec.visual.headlight.ambient = [0.55, 0.55, 0.55]
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    spec.visual.rgba.haze = [1, 1, 1, 1]
    model = spec.compile()
    model.mat_specular[:] = 0.1
    model.light_diffuse[:] *= 0.5                # the model's own light sits close above: no glare
    model.light_specular[:] = 0
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("standing").id)
    mujoco.mj_forward(model, data)
    return model, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", help="save a picture instead of opening the viewer")
    ap.add_argument("--axes", action="store_true", help="draw the hinge axes (parts made see-through)")
    ap.add_argument("--azimuth", type=float, default=150)
    ap.add_argument("--elevation", type=float, default=-22)
    ap.add_argument("--distance", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1200)
    args = ap.parse_args()
    model, data = light_model()
    if not args.png:
        mujoco.viewer.launch(model, data)
        return
    model.vis.global_.offwidth, model.vis.global_.offheight = args.width, args.height
    opt = mujoco.MjvOption()
    if args.axes:
        model.vis.scale.jointlength, model.vis.scale.jointwidth = 1.6, 0.07
        opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True
        floor = model.geom("floor").id
        for i in range(model.ngeom):
            if i != floor:
                model.geom_rgba[i, 3] = min(model.geom_rgba[i, 3], 0.3)
    r = mujoco.Renderer(model, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = args.distance, args.azimuth, args.elevation
    cam.lookat[:] = data.xpos[model.body("torso").id] - [0, 0, 0.06]
    r.update_scene(data, camera=cam, scene_option=opt)
    import imageio
    imageio.imwrite(args.png, r.render())
    print("wrote", args.png)


if __name__ == "__main__":
    main()
