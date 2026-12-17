"""
run_robot.py   (run on the computer connected to the robot's U2D2; all 22 servos)

Plays a plan exported by export_plan.py on Drosophibot II and logs what the servos did. Follows the
logic of Clarus's runDrosophibot2_InvKin.m (Protocol 2.0, 1 Mbaud, IDs 0-21, sync write of Goal Position,
sync read of position and load), with the fixes found on the leg test (Nov 30).

MODES (always start with the robot on a stand, feet off the ground):
  check      ping every servo: model, gains, position, distance to the plan's first pose. No torque.
  identify   torque off; move one joint at a time by hand and it prints which ID moved, to confirm each
             servo's ID matches the joint the plan expects (two MX-28s swapped would pass check).
  xm-gains   all servos hold the first pose (MX-28 at their stiff gain); the six XM540 (CTr) step through
             P gains (default 800 1500 2449). At each gain you push the legs and answer whether it hummed
             or buzzed; the highest quiet gain can be saved as the XM540 stiff gain (gains.json).
  pose       move safely to the plan's first pose and hold it until Enter.
  walk       pose, then play the whole plan once and log it (no tracking-error stop; only a servo
             reaching 60 C stops it). IN THE AIR by default (robot stays on the stand);
             --floor asks you to put the robot on the floor first (only once the air runs are settled).

Log names: <plan>_<air|floor>_<all22|ids10-11>_<default|stiff>_<date>.csv

Safe move to the first pose (pose, walk, xm-gains):
  1. reboot every servo (torque off): clears the turn count, so a joint turned past 0/360 deg is not read
     a full turn off;
  2. list the joints far from the first pose and ask to go on (no hard refusal);
  3. cap the drive (Goal PWM 35 %) and RAMP the goal from where each joint is to the first pose, at most
     10 deg/s, so nothing jumps;
  4. if any joint falls more than 10 deg behind the ramp for 1 s (stuck or hitting something), every joint
     freezes where it is and you choose to go on or stop.

Gains (Position P Gain, address 84, RAM: back to the default at power-off):
  default  MX-28 850, XM540 800 (the simulation's "as built": 8.4 and about 49 N m/rad)
  stiff    MX-28 2000: chosen with Clarus after the leg tests (Nov 30; 1500 was the quietest, 2000 hummed at
           about 100 Hz but is fine, 4857 buzzed); about 20 N m/rad if stiffness scales with P.
           XM540: from gains.json once xm-gains has saved one; until then 2449 (the simulation's 150).

USAGE (from flygym/, port found automatically if --port is left out):
    .venv/bin/python shirley-testing/part_c_real_robot/run_robot.py check
    .venv/bin/python shirley-testing/part_c_real_robot/run_robot.py xm-gains
    .venv/bin/python shirley-testing/part_c_real_robot/run_robot.py pose --gains default
    .venv/bin/python shirley-testing/part_c_real_robot/run_robot.py walk --gains stiff            # in the air
    .venv/bin/python shirley-testing/part_c_real_robot/run_robot.py walk --mx 2000                # any other MX-28 gain
    .venv/bin/python shirley-testing/part_c_real_robot/run_robot.py walk --gains stiff --floor    # later
    options: --plan plan_D48_slow30.csv (default: plan D re-solved with the hind knee >= -48 deg, the plan of
             the final runs; plan_D_slow30.csv is the plan before the re-solve) --port /dev/tty.usbserial-XXXX
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np
from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead, GroupSyncWrite, PacketHandler, PortHandler

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL, BAUD = 2.0, 1_000_000
IDS = list(range(22))
XM540_IDS = [0, 3, 6, 9, 14, 19]                      # the CTr servos
MODEL_NAME = {30: "MX-28(2.0)", 1120: "XM540-W270", 1130: "XM540-W150"}

ADDR_TORQUE, ADDR_HW_ERR = 64, 70
ADDR_D, ADDR_I, ADDR_P = 80, 82, 84
ADDR_GOAL_PWM, ADDR_PROFILE_VEL, ADDR_GOAL = 100, 112, 116
ADDR_LOAD, ADDR_POS, ADDR_TEMP = 126, 132, 146      # 126: MX-28 Present Load (0.1 %), XM540 Present Current (2.69 mA)
READ_LEN = 21                                        # 126 load(2), 128 velocity(4), 132 position(4) ... 146 temperature(1)
ADDR_SHUTDOWN = 63                                   # EEPROM: which errors switch the torque off (torque must be off to write)
SHUTDOWN_DEFAULT = 52                                # factory: overheating (bit 2) + electrical shock (4) + overload (5)
SHUTDOWN_NO_OVERLOAD = 20                           # overheating + electrical shock only: an overloaded servo keeps pushing
KEEP_ON_OVERLOAD = False                             # set by --keep-on-overload (pose / walk)
UNIT_DEG = 0.088

GAINS_FILE = os.path.join(HERE, "gains.json")
GAINS = {"default": {"mx": 850, "xm": 800},
         "stiff": {"mx": 2000, "xm": 2449}}
if os.path.exists(GAINS_FILE):                       # written by xm-gains
    GAINS["stiff"].update(json.load(open(GAINS_FILE)))

APPROACH_PWM = 310                                   # Goal PWM cap during the move to the first pose (35 % of 885)
FULL_PWM = 885
RAMP_DEG_S = 10.0                                    # how fast the goal ramps to the first pose
STALL_DEG, STALL_S = 10.0, 1.0                       # a joint this far behind the ramp for this long = stuck
FAR_DEG = 60.0                                       # joints farther than this are listed before moving
MAX_JUMP = 150                                       # refuse a plan that moves a joint more than 150 units (13 deg) per tick
TEMP_STOP_C = 60                                     # xm-gains stops a hold above this (the servos cut out at 80 C)


def signed(v, bits):
    return v - (1 << bits) if v >= 1 << (bits - 1) else v


def find_port():
    ports = sorted(glob.glob("/dev/tty.usbserial*") + glob.glob("/dev/ttyUSB*"))
    if not ports:
        sys.exit("no U2D2 found (/dev/tty.usbserial* or /dev/ttyUSB*): plug it in, or pass --port")
    return ports[0]


class Robot:
    def __init__(self, port):
        self.port, self.pk = PortHandler(port), PacketHandler(PROTOCOL)
        if not self.port.openPort() or not self.port.setBaudRate(BAUD):
            sys.exit(f"could not open {port} at {BAUD} baud")
        self.sw = GroupSyncWrite(self.port, self.pk, ADDR_GOAL, 4)
        self.sr = GroupSyncRead(self.port, self.pk, ADDR_LOAD, READ_LEN)
        for i in IDS:
            self.sr.addParam(i)
        self.torque_on = False
        self.alerted = set()

    def _ok(self, res, err, what, i):
        if res != COMM_SUCCESS:
            raise RuntimeError(f"ID {i} {what}: {self.pk.getTxRxResult(res)}")
        if err and (err & 0x7F or i not in self.alerted):           # 0x80 = hardware error still latched: say it once
            self.alerted.add(i)
            msg = ("error flag left from the last run, cleared by this reboot" if what == "reboot" else
                   "hardware error flag set (cleared by the reboot at the next pose/walk)") if err == 0x80 \
                else self.pk.getRxPacketError(err)
            print(f"  ID {i} {what}: {msg}")

    def write(self, i, addr, size, val, what):
        f = {1: self.pk.write1ByteTxRx, 2: self.pk.write2ByteTxRx, 4: self.pk.write4ByteTxRx}[size]
        self._ok(*f(self.port, i, addr, int(val) & 0xFFFFFFFF), what, i)

    def read(self, i, addr, size, what):
        f = {1: self.pk.read1ByteTxRx, 2: self.pk.read2ByteTxRx, 4: self.pk.read4ByteTxRx}[size]
        val, res, err = f(self.port, i, addr)
        self._ok(res, err, what, i)
        return val

    def ping(self, i):
        model, res, err = self.pk.ping(self.port, i)
        self._ok(res, err, "ping", i)
        return model

    def state(self):
        """(position, load) of every servo, raw units. A missed reply is retried."""
        for _ in range(5):
            res = self.sr.txRxPacket()
            if res == COMM_SUCCESS:
                break
            time.sleep(0.005)
        else:
            raise RuntimeError("sync read failed 5 times: " + self.pk.getTxRxResult(res))
        pos = np.array([signed(self.sr.getData(i, ADDR_POS, 4), 32) for i in IDS])
        load = np.array([signed(self.sr.getData(i, ADDR_LOAD, 2), 16) for i in IDS])
        self.last_temp = np.array([self.sr.getData(i, ADDR_TEMP, 1) for i in IDS])
        return pos, load

    def goal(self, pos):
        for i, p in zip(IDS, pos):
            v = int(p) & 0xFFFFFFFF
            self.sw.addParam(i, [v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF])
        res = self.sw.txPacket()
        self.sw.clearParam()
        time.sleep(0.001)          # a read sent right after a sync write always loses its reply (leg test: 50/50)
        if res != COMM_SUCCESS:
            raise RuntimeError("sync write: " + self.pk.getTxRxResult(res))

    def goal_checked(self, pos):
        """sync write gets no reply: send, read back, resend if a servo missed it."""
        for _ in range(5):
            self.goal(pos)
            time.sleep(0.02)
            got = [signed(self.read(i, ADDR_GOAL, 4, "goal"), 32) for i in IDS]
            if got == [int(p) for p in pos]:
                return
        raise RuntimeError("the servos did not take a goal after 5 tries; check the cables and power")

    def set_gains(self, gains):
        for i in IDS:
            self.write(i, ADDR_P, 2, gains["xm"] if i in XM540_IDS else gains["mx"], "P gain")
            self.write(i, ADDR_D, 2, 0, "D gain")
            self.write(i, ADDR_I, 2, 0, "I gain")

    def torque(self, on):
        for i in IDS:
            self.write(i, ADDR_TORQUE, 1, 1 if on else 0, "torque " + ("on" if on else "off"))
        self.torque_on = on

    def shutdown(self):
        """torque off and default gains, always, even after Ctrl+C or an error."""
        self.port.is_using = False                       # Ctrl+C in the middle of a read leaves the port marked busy
        for i in IDS:
            for addr, size, val in ((ADDR_TORQUE, 1, 0), (ADDR_SHUTDOWN, 1, SHUTDOWN_DEFAULT), (ADDR_GOAL_PWM, 2, FULL_PWM),
                                    (ADDR_P, 2, GAINS["default"]["xm"] if i in XM540_IDS else GAINS["default"]["mx"])):
                try:
                    self.write(i, addr, size, val, "shutdown")
                except RuntimeError as e:
                    print(f"  WARNING: {e}; switch the power off if that leg is still stiff")
        print("torque off")
        self.port.closePort()


# Real joint ranges narrower than the model's (measured on the robot). The plan is clamped to them.
# Hind knees (FTi, IDs 2 and 5): the model allows -61 deg; by hand both stop at about -50 (Dec 7: left -49.7,
# right -51.6; the left one tripped overload pushing against it at the first pose). Kept 2 deg inside.
REAL_LIMITS_DEG = {2: (-48.0, None), 5: (-48.0, None)}


def clamp_to_real(plan):
    plan = plan.copy()
    for i, (lo, hi) in REAL_LIMITS_DEG.items():
        lo_u = -np.inf if lo is None else lo / UNIT_DEG + 2048
        hi_u = np.inf if hi is None else hi / UNIT_DEG + 2048
        n = np.sum((plan[:, i] < lo_u) | (plan[:, i] > hi_u))
        if n:
            print(f"  ID {i}: plan clamped to the real range ({lo}, {hi}) deg in {n} of {len(plan)} ticks ({n / len(plan):.0%})")
        plan[:, i] = np.clip(plan[:, i], lo_u, hi_u).astype(int)
    return plan


def load_plan(path):
    with open(path) as f:
        names = next(csv.reader(f))[1:]
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    t, plan = data[:, 0], data[:, 1:].astype(int)
    assert plan.shape[1] == len(IDS), "plan must have 22 columns in servo-ID order"
    jumps = np.abs(np.diff(plan, axis=0)).max()
    assert jumps <= MAX_JUMP, f"plan moves a joint {jumps} units in one tick; check --slow / --hz"
    return t, clamp_to_real(plan), [n[len(f"id{i}_"):] for i, n in enumerate(names)]


def check(rb, plan0, names):
    pos, _ = rb.state()
    print("ID  joint         model         P     position   first pose   off by   temp  hw error")
    HW = {0: "voltage", 2: "overheating", 3: "encoder", 4: "electrical shock", 5: "overload"}
    for j, i in enumerate(IDS):
        m = rb.ping(i)
        kind_ok = (i in XM540_IDS) == (m in (1120, 1130))
        off = ((pos[j] - plan0[j] + 2048) % 4096 - 2048) * UNIT_DEG      # folded into one turn
        e = rb.read(i, ADDR_HW_ERR, 1, "hw error")
        err = ", ".join(v for b, v in HW.items() if e >> b & 1) or "-"
        print(f"{i:2d}  {names[j]:12s}  {MODEL_NAME.get(m, m)!s:12s}  {rb.read(i, ADDR_P, 2, 'P'):4d}  "
              f"{(pos[j] - 2048) * UNIT_DEG:+8.1f}   {(plan0[j] - 2048) * UNIT_DEG:+8.1f}   {off:+7.1f}   "
              f"{rb.read(i, ADDR_TEMP, 1, 'temp'):3d}C  {err}"
              + ("" if kind_ok else "   <-- unexpected model"))


def identify(rb, names):
    """Torque off. Move one joint at a time by hand; prints which servo ID moved (checks the numbering)."""
    rb.torque(False)
    print("torque OFF. Move ONE joint at a time by hand (about 20 deg); the ID that moved is printed. Ctrl+C to stop.")
    base, _ = rb.state()
    seen = set()
    try:
        while True:
            pos, _ = rb.state()
            d = ((pos - base + 2048) % 4096 - 2048) * UNIT_DEG
            j = int(np.argmax(np.abs(d)))
            if abs(d[j]) > 10:
                others = [f"ID {IDS[k]}" for k in np.flatnonzero(np.abs(d) > 5) if k != j]
                seen.add(IDS[j])
                print(f"  moved: ID {IDS[j]:2d} = {names[j]:12s} ({d[j]:+.0f} deg)"
                      + (f"   also moved: {', '.join(others)}" if others else "") + f"   [{len(seen)}/{len(IDS)} seen]")
                time.sleep(0.5)
                base, _ = rb.state()
            time.sleep(0.05)
    except KeyboardInterrupt:
        print(f"\nseen: {sorted(seen)}; not moved yet: {sorted(set(IDS) - seen) or 'none'}")


def go_to(rb, target, names, gains):
    """Safe move to `target` (raw units, all 22): reboot, confirm far joints, capped and ramped, stall stop."""
    for i in IDS:
        rb._ok(*rb.pk.reboot(rb.port, i), "reboot", i)
    time.sleep(1.5)
    rb.alerted.clear()                                   # the reboot cleared every latched error
    pos, _ = rb.state()
    dist = np.abs(pos - target) * UNIT_DEG
    far = [j for j in range(len(IDS)) if dist[j] > FAR_DEG]
    print(f"distance to the first pose: largest {dist.max():.0f} deg ({names[int(dist.argmax())]}, ID {IDS[int(dist.argmax())]})")
    if far:
        print("  far joints: " + ", ".join(f"ID {IDS[j]} {names[j]} {dist[j]:.0f} deg" for j in far))
        if input("  they will turn slowly, at most 10 deg/s, with the drive capped at 35 %. Path clear? [y/N] ").strip().lower() != "y":
            raise SystemExit("stopped before switching the torque on")

    rb.set_gains(gains)
    for i in IDS:                                        # torque is off here (after the reboot): EEPROM writable
        rb.write(i, ADDR_SHUTDOWN, 1, SHUTDOWN_NO_OVERLOAD if KEEP_ON_OVERLOAD else SHUTDOWN_DEFAULT, "shutdown setting")
    if KEEP_ON_OVERLOAD:
        print(f"overload shutdown OFF (Shutdown register {SHUTDOWN_NO_OVERLOAD}): an overloaded servo keeps pushing; "
              f"overheating protection stays on and the walk stops at {TEMP_STOP_C} C")
    for i in IDS:
        rb.write(i, ADDR_GOAL_PWM, 2, APPROACH_PWM, "goal PWM")
        rb.write(i, ADDR_PROFILE_VEL, 4, 0, "profile velocity")
    rb.torque(True)
    time.sleep(0.2)                                                  # let the motors settle after torque-on
    start = pos.copy()
    rb.goal_checked(start)                                           # hold where it is first
    done = False
    while not done:                                                  # ramp; after a stall, resume from where it is
        n_steps = max(1, int(np.ceil(np.abs(target - start).max() * UNIT_DEG / RAMP_DEG_S / 0.04)))
        behind_since = None
        done = True
        for k in range(1, n_steps + 1):
            cmd = np.round(start + (target - start) * k / n_steps).astype(int)
            rb.goal(cmd)
            p, _ = rb.state()
            lag = np.abs(p - cmd) * UNIT_DEG
            if lag.max() > STALL_DEG:
                behind_since = behind_since or time.time()
                if time.time() - behind_since > STALL_S:
                    j = int(lag.argmax())
                    rb.goal_checked(p)                               # freeze every joint where it is (torque stays on)
                    print(f"  STOPPED: ID {IDS[j]} ({names[j]}) is {lag[j]:.0f} deg behind; it may be stuck or hitting something")
                    if input("  look at the robot. Go on from here? [y/N] ").strip().lower() != "y":
                        raise SystemExit("stopped during the move to the first pose")
                    start, done = p.copy(), False
                    break
            else:
                behind_since = None
            time.sleep(0.03)
    rb.goal_checked(target)
    t0 = time.time()
    while time.time() - t0 < 5:
        p, _ = rb.state()
        if np.abs(p - target).max() * UNIT_DEG < 1.5:
            break
        time.sleep(0.1)
    for i in IDS:
        rb.write(i, ADDR_GOAL_PWM, 2, FULL_PWM, "goal PWM")          # full drive for holding and walking
    p, _ = rb.state()
    off = np.abs(p - target) * UNIT_DEG
    print(f"at the first pose: worst joint {off.max():.1f} deg off ({names[int(off.argmax())]})")


def xm_gains(rb, plan0, names, values, seconds):
    xm = [i for i in XM540_IDS if i in IDS]
    if not xm:
        raise SystemExit("no XM540 among the servos")
    col = {i: IDS.index(i) for i in xm}
    print(f"MX-28 at {GAINS['stiff']['mx']} (stiff); XM540 start at {values[0]}")
    go_to(rb, plan0, names, {"mx": GAINS["stiff"]["mx"], "xm": values[0]})
    quiet = []
    for g in values:
        for i in xm:
            rb.write(i, ADDR_P, 2, g, "P gain")
        print(f"\nXM540 P = {g}. Listen with the robot still, then push each leg where the CTr turns ({seconds:g} s).")
        worst = np.zeros(len(xm))
        t0 = time.time()
        while time.time() - t0 < seconds:
            p, load = rb.state()
            temp = [rb.read(i, ADDR_TEMP, 1, "temp") for i in xm]
            defl = np.array([(p[col[i]] - plan0[col[i]]) * UNIT_DEG for i in xm])
            worst = np.maximum(worst, np.abs(defl))
            print("  " + "  ".join(f"{i}:{d:+4.1f}deg {load[col[i]] * 2.69e-3:4.2f}A {c}C"
                                   for i, d, c in zip(xm, defl, temp)), end="\r")
            if max(temp) >= TEMP_STOP_C:
                print(f"\n  STOP: an XM540 reached {max(temp)} C; let it cool")
                break
            time.sleep(0.1)
        print("\n  largest deflection: " + ", ".join(f"ID {i} {w:.1f}" for i, w in zip(xm, worst)) + " deg")
        ans = input("  did it hum, buzz or vibrate at this gain? [y/n, s = stop testing] ").strip().lower()
        if ans == "n":
            quiet.append(g)
        if ans in ("y", "s"):
            break
    if not quiet:
        print("no quiet gain above the first; keep the XM540 at its default")
        return
    best = max(quiet)
    if input(f"\nhighest quiet XM540 gain: {best}. Save it as the XM540 stiff gain (gains.json)? [y/N] ").strip().lower() == "y":
        saved = json.load(open(GAINS_FILE)) if os.path.exists(GAINS_FILE) else {}
        saved.update({"xm": best, "xm_tested": values, "xm_date": time.strftime("%Y-%m-%d")})
        json.dump(saved, open(GAINS_FILE, "w"), indent=1)
        print(f"saved {GAINS_FILE}")


def walk(rb, t_plan, plan, names, gains_name, plan_path, floor):
    go_to(rb, plan[0], names, GAINS[gains_name])
    where = "floor" if floor else "air"
    ask = ("put the robot on the floor, then Enter to walk" if floor
           else "IN THE AIR: keep the robot on its stand (feet off the ground), then Enter to walk")
    if input(ask + " (or 'e' to stop) ").strip().lower() == "e":
        return
    dt = t_plan[1] - t_plan[0]
    log = np.zeros((len(plan), 1 + 2 * len(IDS)))
    t_start = time.perf_counter()
    tmax = np.zeros(len(IDS))
    for k in range(len(plan)):
        rb.goal(plan[k])
        pos, load = rb.state()
        log[k] = [time.perf_counter() - t_start, *pos, *load]
        tmax = np.maximum(tmax, rb.last_temp)
        if rb.last_temp.max() >= TEMP_STOP_C:                       # hot servo: stop (matters with --keep-on-overload)
            j = int(rb.last_temp.argmax())
            rb.goal(pos)
            print(f"\nSTOPPED at {log[k, 0]:.1f} s: ID {IDS[j]} {names[j]} at {rb.last_temp[j]} C (limit {TEMP_STOP_C} C)")
            plan, log = plan[:k + 1], log[:k + 1]
            break
        while time.perf_counter() - t_start < (k + 1) * dt:
            pass
    print(f"done: {len(plan)} ticks in {log[-1, 0]:.1f} s (plan {t_plan[-1]:.1f} s)")
    hot = np.argsort(-tmax)[:3]
    print("hottest servos: " + ", ".join(f"ID {IDS[j]} {names[j]} {tmax[j]:.0f} C" for j in hot))
    pos = log[:, 1:1 + len(IDS)]
    err = (pos[1:] - plan[:-1]) * UNIT_DEG                           # previous tick's goal: removes the 40 ms read delay
    rms = np.sqrt(np.mean(err ** 2, axis=0))
    worst = np.argsort(-rms)[:5]
    print(f"tracking: mean RMS {rms.mean():.1f} deg; worst joints " +
          ", ".join(f"{names[j]} (ID {IDS[j]}) {rms[j]:.1f}" for j in worst))
    err_flags = {i: rb.read(i, ADDR_HW_ERR, 1, "hardware error") for i in IDS}
    bad = {i: e for i, e in err_flags.items() if e}
    print("hardware errors (bit 2 overheating, 3 encoder, 4 electrical shock, 5 overload):", bad or "none")
    part = "all22" if len(IDS) == 22 else "ids" + "-".join(map(str, IDS))
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)                    # every log goes in logs/
    out = os.path.join(HERE, "logs", os.path.basename(os.path.splitext(plan_path)[0])) + f"_{where}_{part}_{gains_name}_{time.strftime('%Y-%m-%d_%H%M%S')}.csv"
    header = ["t_s"] + [f"pos{i}" for i in IDS] + [f"load{i}" for i in IDS] + [f"goal{i}" for i in IDS]
    np.savetxt(out, np.column_stack([log, plan]), delimiter=",", comments="", header=",".join(header), fmt="%.4f")
    print("log:", out, "\nanalyse it with analyze_robot_log.py")


def main():
    global KEEP_ON_OVERLOAD
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=os.path.join(HERE, "plan_D48_slow30.csv"))
    ap.add_argument("--port", default=None, help="U2D2 port; found automatically if left out")
    ap.add_argument("--ids", type=lambda v: [int(x) for x in v.split(",")], default=None,
                    help="only these servos, comma-separated (testing on a partial robot, e.g. --ids 10,11)")
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("check")
    sub.add_parser("identify")
    x = sub.add_parser("xm-gains")
    x.add_argument("--values", type=int, nargs="+", default=[800, 1500, 2449])
    x.add_argument("--seconds", type=float, default=20)
    for name in ("pose", "walk"):
        s = sub.add_parser(name)
        s.add_argument("--gains", choices=GAINS, default="stiff")
        s.add_argument("--mx", type=int, default=None, help="MX-28 P gain, overrides --gains for the MX-28s (e.g. --mx 2000)")
        s.add_argument("--xm", type=int, default=None, help="XM540 P gain, overrides --gains for the XM540s")
        if name == "walk":
            s.add_argument("--floor", action="store_true", help="walk on the floor (default: in the air, on the stand)")
        s.add_argument("--keep-on-overload", action="store_true",
                       help="servos keep their torque on overload (Shutdown register 20 instead of 52); restored at exit")
    a = ap.parse_args()

    if getattr(a, "mx", None) or getattr(a, "xm", None):        # custom gains: name the run after them
        g = dict(GAINS[a.gains])
        g.update({k: v for k, v in (("mx", a.mx), ("xm", a.xm)) if v})
        a.gains = f"mx{g['mx']}-xm{g['xm']}"
        GAINS[a.gains] = g
        print(f"custom gains: MX-28 {g['mx']}, XM540 {g['xm']}")
    KEEP_ON_OVERLOAD = getattr(a, "keep_on_overload", False)
    t_plan, plan, names = load_plan(a.plan)
    if a.ids:
        global IDS
        IDS = a.ids
        plan, names = plan[:, IDS], [names[i] for i in IDS]
        print(f"only servos {IDS} (partial robot)")
    rb = Robot(a.port or find_port())
    print(f"gains: default MX-28 {GAINS['default']['mx']} / XM540 {GAINS['default']['xm']}; "
          f"stiff MX-28 {GAINS['stiff']['mx']} / XM540 {GAINS['stiff']['xm']}")
    try:
        if a.mode == "check":
            check(rb, plan[0], names)
        elif a.mode == "identify":
            identify(rb, names)
        elif a.mode == "xm-gains":
            xm_gains(rb, plan[0], names, a.values, a.seconds)
        elif a.mode == "pose":
            go_to(rb, plan[0], names, GAINS[a.gains])
            print("holding the first pose; compare it with the simulation's first frame")
        else:
            walk(rb, t_plan, plan, names, a.gains, a.plan, a.floor)
    finally:
        if rb.torque_on:
            try:
                input("Enter to switch the torque off (support the robot first) ")
            except (KeyboardInterrupt, EOFError):
                print()
        rb.shutdown()


if __name__ == "__main__":
    main()
