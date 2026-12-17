import sys
import time

import serial


def monitor(port, seconds=15.0, reset=True):
    p = serial.Serial()
    p.port, p.baudrate, p.timeout = port, 115200, 0.2
    p.dtr = False          # set before open: IO0 high, EN not held low
    p.rts = False
    try:
        p.open()
    except serial.SerialException as e:
        raise SystemExit(f"Can't open {port}: {e}\n"
                         "Close the Arduino Serial Monitor (or anything else using the port) and retry.")
    if reset:
        p.rts = True
        time.sleep(0.1)
        p.rts = False
    end = time.time() + seconds
    try:
        while time.time() < end:
            data = p.read(4096)
            if data:
                sys.stdout.write(data.decode("utf-8", "replace"))
                sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        p.close()
