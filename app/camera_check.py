"""Acquire a matched RGB-D frame using the production camera configuration."""

import json
from pathlib import Path

import cv2
import numpy as np
from real_vision import WristCamera

record = json.loads(Path("/assets/robot.json").read_text())
out = Path("/runs")
cam = WristCamera(record, out)
try:
    frame = cam.align.process(cam.pipe.wait_for_frames(2000))
    color = np.asanyarray(frame.get_color_frame().get_data())
    depth = np.asanyarray(frame.get_depth_frame().get_data())
    device = cam.pipe.get_active_profile().get_device()
    report = {
        "serial": device.get_info(cam.rs.camera_info.serial_number),
        "usb": device.get_info(cam.rs.camera_info.usb_type_descriptor),
        "firmware": device.get_info(cam.rs.camera_info.firmware_version),
        "color_shape": list(color.shape),
        "depth_shape": list(depth.shape),
        "depth_scale_m": cam.scale,
        "valid_depth_percent": round(100 * np.count_nonzero(depth) / depth.size, 2),
        "intrinsics": cam.k.tolist(),
    }
    if color.shape != (480, 640, 3) or depth.shape != (480, 640) or not np.any(depth):
        raise RuntimeError("彩色或深度帧无效")
    cv2.imwrite(str(out / "camera.jpg"), color)
    cv2.imwrite(str(out / "depth.png"), depth)
    (out / "camera.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))
finally:
    cam.close()
