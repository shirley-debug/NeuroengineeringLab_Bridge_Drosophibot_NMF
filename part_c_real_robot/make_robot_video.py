"""
make_robot_video.py   (Part C: side-by-side video of the final walk)

Four panels, one walk, all 30x slower than the fly:
  1. NeuroMechFly replaying the fly recording (the "normal" run of scaled_fly_replay.py, B2: same model and
     settings), rendered again at 1/30 of real time so that it keeps pace with the robot;
  2. the simulated robot with the robot's settings (plan D re-solved with the hind knee limit, the C2 gains) on
     MuJoCo's flat floor, friction 1.0 (same run as Figure "robot vs sim", C4). It is not a model of the lab floor;
  3. the real robot on the lab floor   ("normal 1",    logs/..._2026-12-07_165516.csv, video 20271207_walk_on_floor.MOV);
  4. the real robot on sandpaper       ("sandpaper 1", logs/..._2026-12-14_145922.csv, video 20261213_sand_paper_walk1.MOV).
All start at the start of the fly clip (plan time 0).

Alignment. Each phone video starts a little before the walk. VIDEO_START_S is where the walk starts in it,
estimated from the clock: the log's name is the time it was saved, just after the walk ended (walk start =
that time - the walk's length), and the video's creation time is when filming started. Both clocks have
1 s steps, so the start is only good to about +-0.5 s. To fix it, change VIDEO_START_S after watching.

Writes outputs/videos/nmf_fly_slow30.mp4 and sim_final_walk.mp4 (NeuroMechFly and the simulated robot alone,
cached: delete them to render again) and outputs/videos/robot_vs_sim_floor_sandpaper.mp4.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_c_real_robot/make_robot_video.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import project_paths as PATHS  # noqa: E402
import contextlib
import io
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(PATHS.OUTPUTS, "videos")
VIDEOS = os.path.join(PATHS.ROOT, "media")                          # the phone videos
SIM = os.path.join(OUT, "sim_final_walk.mp4")
FLY = os.path.join(OUT, "nmf_fly_slow30.mp4")
FINAL = os.path.join(OUT, "robot_vs_sim_floor_sandpaper.mp4")
FPS, SIZE, WALK_S = 30, 720, 59.9
VIEW = (1.0, 135, -46)                                             # camera: behind the robot, a little to its left, from above
CHUNK_S = 10.0                                                      # render in pieces of 10 s (memory)
PANELS = [("NeuroMechFly, fly recording", "FLY", 0.0, None),
          ("Simulated robot, flat floor (friction 1.0)", "SIM", 0.0, None),
          ("Robot, lab floor (7 Dec)", "20271207_walk_on_floor.MOV", 0.9, None),
          ("Robot, sandpaper (14 Dec)", "20261213_sand_paper_walk1.MOV", 1.5, "1080:1200:0:700")]
# (title, video in media/ (or FLY / SIM), VIDEO_START_S, crop w:h:x:y of the upright video: the sandpaper one is
#  filmed upright, keep its lower part)
FONT = "/System/Library/Fonts/Helvetica.ttc"


def render(chunk):
    """Simulate the whole walk, render the frames of one chunk, write them to a temporary mp4."""
    import imageio.v2 as imageio
    import knee48_stage as k, compare_mappings as cm, servo_stage_sweep as sw
    t0 = chunk * CHUNK_S
    times = np.arange(t0, min(t0 + CHUNK_S, WALK_S), 1 / FPS)
    with contextlib.redirect_stdout(io.StringIO()):
        cm.ROBOT_STEP_S = cm.FLY_STEP_S * k.SLOW
        cm.RANGE_OVERRIDE.update({j: (k.KNEE_LO, np.radians(45.0)) for j in k.HIND_KNEES})
        sw.setup()
        fly, fps = cm.fly_points()
        dofs = sw.G["R0"]["dofs"]
        _, lo, hi = k.ci.make_fk(dofs)
        lo48 = lo.copy()
        for j in k.HIND_KNEES:
            lo48[dofs.index(j)] = k.KNEE_LO
        plan = k.smooth_clip(np.load(k.PLAN_NEW)["dof_values"], fps, lo48, hi)   # as in plot_robot_vs_sim.py

        def big_floor(m):                    # a plane collides everywhere anyway: this only draws more of it
            m.geom_size[m.geom("floor").id][:2] = 20.0

        S = cm.simulate("cad", dict(sw.G["R0"], theta=plan), fps, frame_times=times, size=(SIZE, SIZE),
                        servo=dict(mx_kp=k.MX_KP, mx_d=k.MX_D, xm_kp=k.xm_kp(5000), xm_d=k.XM_D),
                        tweak=big_floor, view=VIEW)
    part = os.path.join(OUT, f"_sim_part{chunk}.mp4")
    imageio.mimwrite(part, S["frames"], fps=FPS, quality=8, macro_block_size=8)
    return part


def render_fly():
    """NeuroMechFly replaying the fly clip, exactly the "normal" run of scaled_fly_replay.py, but rendered
    at 1/30 of real time (30 frames per second of video) and larger, to keep pace with the robot."""
    sys.path.insert(0, os.path.join(PATHS.ROOT, "part_b_retargeting"))
    import scaled_fly_replay as sf
    build = sf.build_model

    def build_slow(*a, **kw):                  # same model; only the camera output changes
        fly, sim, sites, act = build(*a, **kw)
        cams = list(sim.renderer._cameras_names2id)
        sim.set_renderer(cams, camera_res=(480, 640), playback_speed=1 / 30, output_fps=FPS)
        return fly, sim, sites, act
    sf.build_model, sf.OUT = build_slow, OUT
    _, _, _, path = sf.run("_nmf", sf.VARIANTS["normal"], sf.MotionSnippet())
    os.replace(path, FLY)
    print("wrote", FLY)


def main():
    missing = [v for _, v, _, _ in PANELS if v not in (None, "FLY", "SIM") and not os.path.exists(os.path.join(VIDEOS, v))]
    if missing:                                                  # media/ is not in the GitHub copy
        print("phone videos not found in media/ (" + ", ".join(missing) + "): video not made")
        return
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(SIM):
        n = int(np.ceil(WALK_S / CHUNK_S))
        with ProcessPoolExecutor(3) as ex:
            parts = list(ex.map(render, range(n)))
        lst = os.path.join(OUT, "_parts.txt")
        open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", SIM], check=True)
        for p in parts + [lst]:
            os.remove(p)
        print("wrote", SIM)
    if not os.path.exists(FLY):
        render_fly()

    # compose: three panels of the same height, a title over each, the walk's time in the corner
    H, TOP = 400, 50
    args, filt = ["ffmpeg", "-v", "error", "-y"], []
    fly_w = 2 * round(640 * H / 480 / 2)                          # width of the NeuroMechFly panel
    for i, (title, video, start, crop) in enumerate(PANELS):
        if video in ("FLY", "SIM"):
            args += ["-t", f"{WALK_S}", "-i", FLY if video == "FLY" else SIM]
        else:
            args += ["-ss", f"{start}", "-t", f"{WALK_S}", "-i", os.path.join(VIDEOS, video)]
        # NeuroMechFly draws a frame every 11 steps of 0.1 ms = 1.1 ms of fly time (33 ms at 30x), not 1/30 s:
        # retime it so that it keeps pace with the robot to the end
        retime = "setpts=PTS*33/(1000/30)," if video == "FLY" else ""
        filt.append(f"[{i}:v]{retime}fps={FPS}," + (f"crop={crop}," if crop else "") + f"scale=-2:{H},setsar=1,pad=iw:ih+{TOP}:0:{TOP}:white,"
                    f"drawtext=fontfile={FONT}:text='{title}':fontsize=21:fontcolor=black:x=(w-tw)/2:y=16[p{i}]")
    filt.append("".join(f"[p{i}]" for i in range(len(PANELS))) + f"hstack=inputs={len(PANELS)},pad=ceil(iw/2)*2:ih:0:0:white,"
                f"drawtext=fontfile={FONT}:text='walk time %{{eif\\:t\\:d}}.%{{eif\\:mod(t*10\\,10)\\:d}} s  (30x slower than the fly)':"
                f"fontsize=22:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8:x={fly_w + 14}:y=h-th-18[v]")       # over the simulated robot's empty floor
    args += ["-filter_complex", ";".join(filt), "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "22",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", FINAL]
    subprocess.run(args, check=True)
    print("wrote", FINAL)


if __name__ == "__main__":
    main()
