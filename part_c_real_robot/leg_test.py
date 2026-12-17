"""
leg_test.py   (laptop on the U2D2; a leg section with servos 10 and 11 = right mid TrF and FTi, both MX-28)

Two jobs:
  show   torque OFF: prints each joint's angle live next to the plan's first pose, so you can turn the
         joints by hand to the start (the script refuses to switch the torque on if a joint is more than
         60 deg from the first pose, to avoid a large sudden swing;
         the knee alone sags about 45 deg under gravity with the torque off, which is fine).
  hold   torque on at a chosen P gain and hold the plan's first pose. Prints, live, how far each joint is
         pushed from its goal and its Present Load, so you can push the leg by hand and feel/see how
         stiff it is at that gain, and listen for buzzing (too high a gain).
  play   play the plan's columns for these servos (by default 10 and 11) and log goal vs actual;
         prints tracking error (with the 40 ms read delay removed, as analyze_robot_log.py does).

The P gain register (Position P Gain, address 84, RAM) goes back to its default (850) when the script ends
or the power is cycled. The other servos of the plan are not touched.

USAGE (from flygym/):
    .venv/bin/python shirley-testing/part_c_real_robot/leg_test.py --port /dev/tty.usbserial-XXXX show
    .venv/bin/python shirley-testing/part_c_real_robot/leg_test.py --port /dev/tty.usbserial-XXXX hold --p 850
    .venv/bin/python shirley-testing/part_c_real_robot/leg_test.py --port ... hold --p 4857
    .venv/bin/python shirley-testing/part_c_real_robot/leg_test.py --port ... play --p 4857
    options: --ids 10 11 (default) --baud 1000000 (default, the robot's) --plan plan_D_slow30.csv (default)
"""
import argparse
import os
import sys
import time

import numpy as np
from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead, GroupSyncWrite, PacketHandler, PortHandler

HERE = os.path.dirname(os.path.abspath(__file__))
ADDR_TORQUE, ADDR_HW_ERR, ADDR_D, ADDR_I, ADDR_P = 64, 70, 80, 82, 84
ADDR_PROFILE_VEL, ADDR_GOAL, ADDR_LOAD, ADDR_POS = 112, 116, 126, 132
UNIT_DEG = 0.088
ADDR_TEMP = 146                                                # Present Temperature, deg C
TEMP_STOP_C = 60                                               # stop early; the servos themselves cut out at 80 C
P_DEFAULT = {30: 850, 1120: 800, 1130: 800}                    # MX-28(2.0), XM540-W270, XM540-W150
MODEL = {30: "MX-28(2.0)", 1120: "XM540-W270", 1130: "XM540-W150"}


def wrap(units):
    """fold a difference in position units into one turn, -2048..2047 (-180..180 deg)"""
    return (units + 2048) % 4096 - 2048


def signed(v, bits):
    return v - (1 << bits) if v >= 1 << (bits - 1) else v


class Bus:
    def __init__(self, port, baud, ids):
        self.port, self.pk, self.ids = PortHandler(port), PacketHandler(2.0), ids
        if not self.port.openPort() or not self.port.setBaudRate(baud):
            sys.exit(f"could not open {port} at {baud} baud")
        self.sw = GroupSyncWrite(self.port, self.pk, ADDR_GOAL, 4)
        self.sr = GroupSyncRead(self.port, self.pk, ADDR_LOAD, 10)    # load(2) + velocity(4) + position(4)
        for i in ids:
            self.sr.addParam(i)

    def _ok(self, res, err, what):
        if res != COMM_SUCCESS:
            raise RuntimeError(f"{what}: {self.pk.getTxRxResult(res)}")
        if err:
            print(f"  {what}: {self.pk.getRxPacketError(err)}")

    def wr(self, i, addr, n, v):
        f = {1: self.pk.write1ByteTxRx, 2: self.pk.write2ByteTxRx, 4: self.pk.write4ByteTxRx}[n]
        self._ok(*f(self.port, i, addr, int(v) & 0xFFFFFFFF), f"ID {i} write {addr}")

    def rd(self, i, addr, n):
        f = {1: self.pk.read1ByteTxRx, 2: self.pk.read2ByteTxRx, 4: self.pk.read4ByteTxRx}[n]
        v, res, err = f(self.port, i, addr)
        self._ok(res, err, f"ID {i} read {addr}")
        return v

    def state(self):
        for attempt in range(5):                                       # a missed reply is retried, not fatal
            res = self.sr.txRxPacket()
            if res == COMM_SUCCESS:
                break
            time.sleep(0.01)
        else:
            who = {i: self.pk.getTxRxResult(self.pk.ping(self.port, i)[1]) for i in self.ids}
            raise RuntimeError("sync read failed 5 times: " + self.pk.getTxRxResult(res) + "; ping: " + str(who))
        if attempt:
            print(f"  (sync read needed {attempt + 1} tries)")
        pos = np.array([signed(self.sr.getData(i, ADDR_POS, 4), 32) for i in self.ids])
        load = np.array([signed(self.sr.getData(i, ADDR_LOAD, 2), 16) for i in self.ids])
        return pos, load

    def goal(self, pos):
        for i, p in zip(self.ids, pos):
            v = int(p) & 0xFFFFFFFF
            self.sw.addParam(i, [v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF])
        res = self.sw.txPacket()
        self.sw.clearParam()
        time.sleep(0.001)          # a read sent right after a sync write always loses its reply (tested Nov 30: 50/50)
        if res != COMM_SUCCESS:
            raise RuntimeError("sync write: " + self.pk.getTxRxResult(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--ids", type=int, nargs="+", default=[10, 11])
    ap.add_argument("--plan", default=os.path.join(HERE, "plan_D_slow30.csv"))
    sub = ap.add_subparsers(dest="mode", required=True)
    sh = sub.add_parser("show")
    sh.add_argument("--seconds", type=float, default=120)
    h = sub.add_parser("hold")
    h.add_argument("--p", type=int, required=True, help="Position P gain, same for every servo listed")
    h.add_argument("--d", type=int, default=0, help="Position D gain (default 0, the servo default)")
    h.add_argument("--seconds", type=float, default=20)
    pl = sub.add_parser("play")
    pl.add_argument("--p", type=int, required=True)
    pl.add_argument("--d", type=int, default=0)
    a = ap.parse_args()

    with open(a.plan) as f:
        cols = f.readline().strip().split(",")
    d = np.loadtxt(a.plan, delimiter=",", skiprows=1)
    t, plan = d[:, 0], d[:, [1 + i for i in a.ids]].astype(int)
    names = [cols[1 + i] for i in a.ids]
    dt = t[1] - t[0]

    bus = Bus(a.port, a.baud, a.ids)
    torque_on = False
    models = {}
    try:
        for i, n in zip(a.ids, names):
            m, res, err = bus.pk.ping(bus.port, i)
            bus._ok(res, err, f"ping ID {i}")
            models[i] = m
            print(f"ID {i} ({n}): {MODEL.get(m, m)}, P {bus.rd(i, ADDR_P, 2)}, D {bus.rd(i, ADDR_D, 2)}, "
                  f"position {signed(bus.rd(i, ADDR_POS, 4), 32) * UNIT_DEG - 2048 * UNIT_DEG:+.1f} deg, "
                  f"plan's first {(plan[0, a.ids.index(i)] - 2048) * UNIT_DEG:+.1f} deg")

        if a.mode == "show":
            for i in a.ids:
                bus.wr(i, ADDR_TORQUE, 1, 0)
            print(f"torque off. Turn each joint by hand until 'off by' is near 0 (Ctrl+C to stop, {a.seconds:g} s max)")
            t0 = time.time()
            try:
                while time.time() - t0 < a.seconds:
                    pos, _ = bus.state()
                    print("  " + "   ".join(f"ID {i}: {wrap(p_ - 2048) * UNIT_DEG:+7.1f} deg, off by {wrap(p_ - g) * UNIT_DEG:+7.1f}"
                                            for i, p_, g in zip(a.ids, pos, plan[0])), end="\r")
                    time.sleep(0.1)
            except KeyboardInterrupt:
                pass
            print()
            return

        # With the torque off the servo counts whole turns (a joint turned past 0/360 deg reads e.g. -400 deg).
        # A reboot clears the count, so the position is the true angle within one turn before anything moves.
        for i in a.ids:
            bus._ok(*bus.pk.reboot(bus.port, i), f"reboot ID {i}")
        time.sleep(1.0)
        pos, _ = bus.state()
        far = np.abs(pos - plan[0]) * UNIT_DEG
        if far.max() > 60:
            sys.exit("refusing to switch the torque on: " + ", ".join(f"ID {i} is {f:.0f} deg from the first pose"
                     for i, f in zip(a.ids, far) if f > 60) + ". Run 'show' and turn the joint by hand first.")

        for i in a.ids:
            bus.wr(i, ADDR_TORQUE, 1, 0)
            bus.wr(i, ADDR_P, 2, a.p)
            bus.wr(i, ADDR_D, 2, a.d)
            bus.wr(i, ADDR_I, 2, 0)
            bus.wr(i, ADDR_PROFILE_VEL, 4, 15)                          # slow move (3.4 rpm) to the first pose
        input(f"P = {a.p}, D = {a.d}. Clear the leg's path; Enter to switch the torque on and move to the first pose ")
        for i in a.ids:
            bus.wr(i, ADDR_TORQUE, 1, 1)
        torque_on = True
        time.sleep(0.2)                                                # let the motors settle after torque-on
        for attempt in range(5):                                       # a sync write gets no reply, so check it landed
            bus.goal(plan[0])
            time.sleep(0.05)
            got = []
            for i in a.ids:
                v, res, _ = bus.pk.read4ByteTxRx(bus.port, i, ADDR_GOAL)
                got.append(signed(v, 32) if res == COMM_SUCCESS else None)
            if got == [int(g) for g in plan[0]]:
                break
            print(f"  (goal not received yet: {got}; resending)")
        else:
            sys.exit("the servos did not take the first-pose goal after 5 tries; check the cables and power")
        t0 = time.time()
        while time.time() - t0 < 30:
            pos, _ = bus.state()
            if np.abs(pos - plan[0]).max() <= 5:
                break
            time.sleep(0.1)
        pos, _ = bus.state()
        print(f"at the first pose: worst joint {np.abs(pos - plan[0]).max() * UNIT_DEG:.1f} deg off")

        if a.mode == "hold":
            print(f"holding for {a.seconds:g} s. Push the leg gently by hand; listen for buzzing.")
            print("  (deflection = actual - goal in deg; load = Present Load, % of max torque on the MX-28; temperature in C)")
            worst = np.zeros(len(a.ids))
            t0 = time.time()
            while time.time() - t0 < a.seconds:
                pos, load = bus.state()
                temp = [bus.rd(i, ADDR_TEMP, 1) for i in a.ids]
                defl = (pos - plan[0]) * UNIT_DEG
                worst = np.maximum(worst, np.abs(defl))
                print("  " + "   ".join(f"ID {i}: {e:+5.1f} deg {l / 10:+5.0f} % {c:3d} C"
                                         for i, e, l, c in zip(a.ids, defl, load, temp)), end="\r")
                if max(temp) >= TEMP_STOP_C:
                    print(f"\n  STOP: a servo reached {max(temp)} C (limit here {TEMP_STOP_C} C); let it cool")
                    break
                time.sleep(0.1)
            print("\n  largest deflection: " + ", ".join(f"ID {i} {w:.1f} deg" for i, w in zip(a.ids, worst)))
        else:
            input("Enter to play the plan ")
            for i in a.ids:
                bus.wr(i, ADDR_PROFILE_VEL, 4, 0)
            log = np.zeros((len(plan), 1 + 2 * len(a.ids)))
            ts = time.perf_counter()
            for k in range(len(plan)):
                bus.goal(plan[k])
                pos, load = bus.state()
                log[k] = [time.perf_counter() - ts, *pos, *load]
                while time.perf_counter() - ts < (k + 1) * dt:
                    pass
            pos = log[:, 1:1 + len(a.ids)]
            err = (pos[1:] - plan[:-1]) * UNIT_DEG                     # previous tick's goal: removes the 40 ms read delay
            for j, (i, n) in enumerate(zip(a.ids, names)):
                print(f"ID {i} ({n}): RMS {np.sqrt(np.mean(err[:, j] ** 2)):.1f} deg, worst {np.abs(err[:, j]).max():.1f} deg")
            print(f"slowest tick {np.diff(log[:, 0]).max() * 1000:.0f} ms (plan: {dt * 1000:.0f} ms)")
            os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
            out = (os.path.join(HERE, "logs", os.path.basename(os.path.splitext(a.plan)[0])) + f"_air_ids{'-'.join(map(str, a.ids))}_P{a.p}"
                   f"_{time.strftime('%Y-%m-%d_%H%M%S')}.csv")                 # leg_test is always in the air
            hdr = ["t_s"] + [f"pos{i}" for i in a.ids] + [f"load{i}" for i in a.ids] + [f"goal{i}" for i in a.ids]
            np.savetxt(out, np.column_stack([log, plan]), delimiter=",", comments="", header=",".join(hdr), fmt="%.4f")
            print("log:", out)
        print("hardware error flags: " + ", ".join(f"ID {i} {bus.rd(i, ADDR_HW_ERR, 1)}" for i in a.ids) + " (0 = none)")
    finally:
        if torque_on:
            try:
                input("Enter to switch the torque off (hold the leg) ")
            except (KeyboardInterrupt, EOFError):
                print()
        bus.port.is_using = False          # Ctrl+C in the middle of a read leaves the port marked busy
        for i in a.ids:                    # torque off always, even after Ctrl+C or an error
            for addr, n, v in ((ADDR_TORQUE, 1, 0), (ADDR_P, 2, P_DEFAULT.get(models.get(i), 850)), (ADDR_D, 2, 0)):
                try:
                    bus.wr(i, addr, n, v)
                except RuntimeError as e:
                    print(f"  WARNING: {e}; switch the power off if the leg is still stiff")
        print("torque off")
        bus.port.closePort()


if __name__ == "__main__":
    main()
