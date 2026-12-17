"""
make_robot_video.py   (Part C: side-by-side video of the final walk)

Three panels, one walk (plan D re-solved with the hind knee limit, 30x slower than the fly, the C2 gains):
  1. the simulation with the robot's settings, on the lab floor (same run as Figure "robot vs sim", C4);
  2. the real robot on the lab floor   ("normal 1",    logs/..._2026-12-07_165516.csv, video 20271207_walk_on_floor.MOV);
  3. the real robot on sandpaper       ("sandpaper 1", logs/..._2026-12-14_145922.csv, video 20261213_sand_paper_walk1.MOV).

Alignment. Each phone video starts a little before the walk. VIDEO_START_S is where the walk starts in it,
estimated from the clock: the log's name is the time it was saved, just after the walk ended (walk start =
that time - the walk's length), and the video's creation time is when filming started. Both clocks have
1 s steps, so the start is only good to about +-0.5 s. To fix it, change VIDEO_START_S after watching.

Writes outputs/videos/sim_final_walk.mp4 (the simulation alone, cached: delete it to render again) and
outputs/videos/robot_vs_sim_floor_sandpaper.mp4.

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
FINAL = os.path.join(OUT, "robot_vs_sim_floor_sandpaper.mp4")
FPS, SIZE, WALK_S = 30, 720, 59.9
VIEW = (1.0, 135, -46)                                             # camera: behind the robot, a little to its left, from above
CHUNK_S = 10.0                                                      # render in pieces of 10 s (memory)
PANELS = [("Simulation (MuJoCo), lab floor", None, None, None),
          ("Robot, lab floor (7 Dec)", "20271207_walk_on_floor.MOV", 0.9, None),
          ("Robot, sandpaper (14 Dec)", "20261213_sand_paper_walk1.MOV", 1.5, "1080:1200:0:700")]
# (title, video in media/, VIDEO_START_S, crop w:h:x:y of the upright video: the sandpaper one is filmed upright, keep its lower part)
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


def main():
    missing = [v for _, v, _, _ in PANELS if v and not os.path.exists(os.path.join(VIDEOS, v))]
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

    # compose: three panels of the same height, a title over each, the walk's time in the corner
    H, TOP = 520, 56
    args, filt = ["ffmpeg", "-v", "error", "-y"], []
    for i, (title, video, start, crop) in enumerate(PANELS):
        if video is None:
            args += ["-t", f"{WALK_S}", "-i", SIM]
        else:
            args += ["-ss", f"{start}", "-t", f"{WALK_S}", "-i", os.path.join(VIDEOS, video)]
        filt.append(f"[{i}:v]fps={FPS}," + (f"crop={crop}," if crop else "") + f"scale=-2:{H},setsar=1,pad=iw:ih+{TOP}:0:{TOP}:white,"
                    f"drawtext=fontfile={FONT}:text='{title}':fontsize=24:fontcolor=black:x=(w-tw)/2:y=16[p{i}]")
    filt.append("[p0][p1][p2]hstack=inputs=3,pad=ceil(iw/2)*2:ih:0:0:white,"
                f"drawtext=fontfile={FONT}:text='walk time %{{eif\\:t\\:d}}.%{{eif\\:mod(t*10\\,10)\\:d}} s  (30x slower than the fly)':"
                f"fontsize=24:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8:x=14:y=h-th-18[v]")
    args += ["-filter_complex", ";".join(filt), "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "22",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", FINAL]
    subprocess.run(args, check=True)
    print("wrote", FINAL)


if __name__ == "__main__":
    main()
