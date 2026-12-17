"""
scan_servos.py: find every Dynamixel on the bus (ID, model, baud rate, protocol). Moves nothing.

USAGE:
    python scan_servos.py --port /dev/tty.usbserial-XXXX
"""
import argparse

from dynamixel_sdk import COMM_SUCCESS, PacketHandler, PortHandler

BAUDS = [57600, 1_000_000, 115200, 2_000_000, 3_000_000, 4_000_000, 9600]
MODELS = {30: "MX-28(2.0)", 29: "MX-28 (protocol 1.0)", 1120: "XM540-W270", 1130: "XM540-W150"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--max-id", type=int, default=30, help="highest ID to try with protocol 1.0")
    a = ap.parse_args()
    port = PortHandler(a.port)
    if not port.openPort():
        raise SystemExit(f"could not open {a.port}")
    found = False
    for baud in BAUDS:
        port.setBaudRate(baud)
        pk2 = PacketHandler(2.0)
        data, res = pk2.broadcastPing(port)
        if res == COMM_SUCCESS and data:
            for i, (model, fw) in data.items():
                print(f"FOUND  baud {baud}  protocol 2.0  ID {i}  model {MODELS.get(model, model)}  firmware {fw}")
                found = True
            continue
        pk1 = PacketHandler(1.0)
        for i in range(a.max_id + 1):
            model, res, err = pk1.ping(port, i)
            if res == COMM_SUCCESS:
                print(f"FOUND  baud {baud}  protocol 1.0  ID {i}  model {MODELS.get(model, model)}")
                found = True
        print(f"  scanned {baud} baud")
    port.closePort()
    if not found:
        print("nothing answered: check the 12 V power (LED blinks at power-up), that both cables are in TTL (3-pin) ports, "
              "and that the U2D2 cable is in its 3-pin port")


if __name__ == "__main__":
    main()
