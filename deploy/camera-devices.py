"""Select only USB and V4L/media nodes that belong to the calibrated camera."""

import json
from pathlib import Path

serial = json.loads(
    (Path(__file__).resolve().parents[1] / "app/real_calibration.json").read_text()
)["serial"]
cameras = []
for device in Path("/sys/bus/usb/devices").glob("*"):
    try:
        if (device / "idVendor").read_text().strip() == "8086" and (
            device / "idProduct"
        ).read_text().strip() == "0b07":
            cameras.append(device)
    except OSError:
        continue

if len(cameras) > 1:
    cameras = [
        d
        for d in cameras
        if (d / "serial").is_file() and (d / "serial").read_text().strip() == serial
    ]
# Some D435 firmware reports a different USB serial and optical serial.
# The application always binds rs.config to the calibrated optical serial.
if len(cameras) == 1:
    device = cameras[0]
    bus = int((device / "busnum").read_text())
    number = int((device / "devnum").read_text())
    print(f"/dev/bus/usb/{bus:03}/{number:03}")
    for kind in ("video4linux", "media", "hidraw"):
        for leaf in (Path("/sys/class") / kind).glob("*"):
            node = Path("/dev") / leaf.name
            if device.resolve() in leaf.resolve().parents and node.is_char_device():
                print(node)
