"""
servo_speed_test.py   (computer connected to the U2D2, one spare servo on the bus, nothing on the horn
                       except an optional light lever; the horn must be free to turn)

Checks whether a servo is fast enough for the plan. The plan is played 40x slower than the fly
because the XM540-W270's datasheet no-load speed (30 rpm = 3.1 rad/s) is below what the CTr needs at
22.2x (up to 3.9 rad/s). This test measures it instead of trusting the datasheet.

Two modes:
  --max          step test: jump the servo by --step degrees with no speed limit and measure the
                 top speed it reaches (no load). Compare with the datasheet: MX-28 55 rpm (5.8 rad/s),
                 XM540-W270 30 rpm (3.1 rad/s) at 12 V.
  --track ID     play one joint of a plan on this servo (column of servo ID, e.g. 0 = left hind CTr,
                 the fastest XM540 joint; 1 = left hind TrF, the fastest MX-28 joint) and report how
                 closely it follows: RMS and worst error, peak speed asked vs reached.

Needs:  pip install dynamixel-sdk numpy
USAGE:
    python servo_speed_test.py --port /dev/tty.usbserial-XXXX --id 1 --max
    python servo_speed_test.py --port ... --id 1 --track 0 --plan plan_D_slow22.2.csv
    python servo_speed_test.py --port ... --id 1 --track 0 --plan plan_D_slow40.csv --gains stiff
    add --baud 57600 for a servo still at its factory baud rate
"""
import argparse
import os
import sys
import time

import numpy as np
from dynamixel_sdk import COMM_SUCCESS, PacketHandler, PortHandler

PROTOCOL = 2.0
ADDR_TORQUE, ADDR_HW_ERR, ADDR_P = 64, 70, 84
ADDR_PROFILE_VEL, ADDR_GOAL, ADDR_VEL, ADDR_POS = 112, 116, 128, 132
UNIT_DEG, VEL_UNIT_RAD_S = 0.088, 0.229 * 2 * np.pi / 60          # position unit; velocity unit (0.229 rpm)
MODELS = {30: ("MX-28(2.0)", 5.76, 850, 4857), 1120: ("XM540-W270", 3.14, 800, 2449),
          1130: ("XM540-W150", None, 800, 2449)}                  # name, datasheet no-load rad/s, P default, P stiff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--baud", type=int, default=1_000_000, help="1000000 on the robot; a factory-new servo is 57600")
    ap.add_argument("--max", action="store_true", help="step test for the top speed")
    ap.add_argument("--step", type=float, default=90.0, help="step size in degrees for --max (the horn must be free to turn this far)")
    ap.add_argument("--track", type=int, metavar="ID", help="play this servo ID's column of the plan")
    ap.add_argument("--plan", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan_D_slow22.2.csv"))
    ap.add_argument("--gains", choices=["default", "stiff"], default="default")
    a = ap.parse_args()
    if a.max == (a.track is not None):
        sys.exit("choose one: --max or --track ID")

    port, pk = PortHandler(a.port), PacketHandler(PROTOCOL)
    if not port.openPort() or not port.setBaudRate(a.baud):
        sys.exit(f"could not open {a.port} at {a.baud} baud")

    def ok(res, err, what):
        if res != COMM_SUCCESS:
            raise RuntimeError(f"{what}: {pk.getTxRxResult(res)}")
        if err:
            print(f"  {what}: {pk.getRxPacketError(err)}")

    def rd(addr, n):
        f = {1: pk.read1ByteTxRx, 2: pk.read2ByteTxRx, 4: pk.read4ByteTxRx}[n]
        v, res, err = f(port, a.id, addr)
        ok(res, err, f"read {addr}")
        return v - (1 << 32) if n == 4 and v >= 1 << 31 else v

    def wr(addr, n, v):
        f = {1: pk.write1ByteTxRx, 2: pk.write2ByteTxRx, 4: pk.write4ByteTxRx}[n]
        ok(*f(port, a.id, addr, int(v) & 0xFFFFFFFF), f"write {addr}")

    model, res, err = pk.ping(port, a.id)
    ok(res, err, "ping")
    name, v_sheet, p_def, p_stiff = MODELS.get(model, (str(model), None, 850, 4857))
    print(f"ID {a.id}: {name}, P {rd(ADDR_P, 2)}")

    try:
        wr(ADDR_TORQUE, 1, 0)
        wr(ADDR_P, 2, p_stiff if a.gains == "stiff" else p_def)
        if a.max:
            p0 = rd(ADDR_POS, 4)
            n = int(round(a.step / UNIT_DEG))
            p1 = p0 + n if p0 + n <= 4095 else p0 - n                 # stay inside 0-4095 (position mode)
            input(f"the horn will turn {a.step:g} deg and back, at full speed. Clear the way, then Enter ")
            wr(ADDR_PROFILE_VEL, 4, 0)                                 # 0 = no speed limit
            wr(ADDR_GOAL, 4, p0)
            wr(ADDR_TORQUE, 1, 1)
            time.sleep(0.5)
            peaks = []
            for target in (p1, p0):
                wr(ADDR_GOAL, 4, target)
                t0, vs, ts = time.perf_counter(), [], []
                while time.perf_counter() - t0 < 2.0:
                    vs.append(abs(rd(ADDR_VEL, 4)) * VEL_UNIT_RAD_S)
                    ts.append(time.perf_counter() - t0)
                peaks.append(max(vs))
                print(f"  {'out ' if target == p1 else 'back'}: top speed {max(vs):.2f} rad/s "
                      f"({max(vs) * 60 / (2 * np.pi):.0f} rpm), {len(vs)} readings in 2 s")
            v = max(peaks)
            print(f"\ntop speed, no load: {v:.2f} rad/s" + (f"  (datasheet {v_sheet:.2f})" if v_sheet else ""))
            print("plan needs at most: XM540 (CTr) 2.19 rad/s at 40x, 3.92 at 22.2x; "
                  "MX-28 (TrF) 2.57 rad/s at 40x, 4.65 at 22.2x")
        else:
            with open(a.plan) as f:
                col = f.readline().strip().split(",")[1 + a.track]
            d = np.loadtxt(a.plan, delimiter=",", skiprows=1)
            t, goal = d[:, 0], d[:, 1 + a.track].astype(int)
            dt = t[1] - t[0]
            v_ask = np.abs(np.diff(goal)) * np.radians(UNIT_DEG) / dt
            print(f"playing {col} from {os.path.basename(a.plan)}: {t[-1]:.0f} s, peak speed asked {v_ask.max():.2f} rad/s")
            wr(ADDR_PROFILE_VEL, 4, 15)                                # slow move to the first goal
            wr(ADDR_TORQUE, 1, 1)
            wr(ADDR_GOAL, 4, goal[0])
            print("moving slowly to the first goal ...")
            t0 = time.time()
            while abs(rd(ADDR_POS, 4) - goal[0]) > 5 and time.time() - t0 < 30:   # within 0.44 deg
                time.sleep(0.1)
            print(f"at the first goal ({abs(rd(ADDR_POS, 4) - goal[0]) * UNIT_DEG:.1f} deg off)")
            input("Enter to play ")
            wr(ADDR_PROFILE_VEL, 4, 0)
            pos = np.zeros(len(goal))
            vel = np.zeros(len(goal))
            t_start = time.perf_counter()
            for k in range(len(goal)):
                wr(ADDR_GOAL, 4, goal[k])
                pos[k] = rd(ADDR_POS, 4)
                vel[k] = abs(rd(ADDR_VEL, 4)) * VEL_UNIT_RAD_S
                while time.perf_counter() - t_start < (k + 1) * dt:
                    pass
            err = (pos - goal) * UNIT_DEG
            print(f"tracking ({a.gains} gains): RMS {np.sqrt(np.mean(err ** 2)):.1f} deg, worst {np.abs(err).max():.1f} deg")
            print(f"peak speed: asked {v_ask.max():.2f} rad/s, reached {vel.max():.2f} rad/s")
            os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs"), exist_ok=True)
            out = os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs"), os.path.basename(os.path.splitext(a.plan)[0])) + f"_speedtest_id{a.track}_{a.gains}_{time.strftime('%Y-%m-%d_%H%M%S')}.csv"
            np.savetxt(out, np.column_stack([t, goal, pos, vel]), delimiter=",", comments="",
                       header="t_s,goal,pos,vel_rad_s", fmt="%.4f")
            print("log:", out)
        print(f"hardware error flags: {rd(ADDR_HW_ERR, 1)} (0 = none)")
    finally:
        wr(ADDR_TORQUE, 1, 0)
        wr(ADDR_P, 2, p_def)
        port.closePort()


if __name__ == "__main__":
    main()
