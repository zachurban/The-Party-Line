"""Print the Pico's hook states, dial digits, and diagnostics in real time."""

import argparse
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="Pico USB serial port, e.g. /dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=115200)
    args = parser.parse_args()

    try:
        import serial
    except ImportError:
        parser.exit(1, "Install pyserial with python -m pip install pyserial.\n")

    try:
        with serial.Serial(args.port, args.baud, timeout=0.5, exclusive=True) as pico:
            pico.write(b"STATE?\n")
            while True:
                line = pico.readline().decode("utf-8", errors="replace").strip()
                if line:
                    print(f"{datetime.now():%H:%M:%S.%f}  {line}", flush=True)
    except KeyboardInterrupt:
        return
    except serial.SerialException as exc:
        parser.exit(1, f"Serial error: {exc}\n")


if __name__ == "__main__":
    main()
