"""Wrist RGB-D measurements in the RM75 base frame, using the teaching project's camera."""

import json
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def unproject(u, v, depth, k):
    fx, fy, cx, cy = k
    return np.stack(((u - cx) * depth / fx, (v - cy) * depth / fy, depth), axis=-1)


def on_table(xy, obs):
    """Base-frame point(s) on the work surface fitted in this observation."""
    xy = np.asarray(xy, dtype=float)
    p, n = np.array(obs["plane_point"]), np.array(obs["plane_normal"])
    z = p[2] - (xy - p[:2]) @ n[:2] / n[2]
    return np.concatenate((xy, np.expand_dims(z, -1)), axis=-1)


def find_block(image, depth, k, color):
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    hue = ((h < 12) | (h > 170)) if color == "red" else ((h > 96) & (h < 130))
    mask = cv2.morphologyEx(
        (hue & (s > 105) & (v > 44)).astype("uint8"),
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
    )
    candidates = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        x, y, w, b = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if (
            min(w, b) < 14
            or area < 220
            or area / (w * b) < 0.50
            or max(w, b) > 2 * min(w, b)
            or x < 3
            or y < 3
            or x + w >= image.shape[1] - 3
            or y + b >= image.shape[0] - 3
        ):
            continue
        m = cv2.moments(contour)
        u, v = m["m10"] / m["m00"], m["m01"] / m["m00"]
        i, j = round(u), round(v)
        patch = depth[j - 4 : j + 5, i - 4 : i + 5]
        patch = patch[patch > 0]
        if len(patch) < 24 or np.ptp(np.quantile(patch, [0.2, 0.8])) > 0.005:
            continue
        z = np.median(patch)
        width = w * z / k[0]
        height = b * z / k[1]
        if not (0.016 < min(width, height) and max(width, height) < 0.048):
            continue
        candidates.append((area, unproject(u, v, z, k), [u, v], [width, height]))
    if len(candidates) > 1:
        raise ValueError("画面内有多个同色方块，无法唯一定位 " + color)
    return candidates[0] if candidates else None


def table_plane(depth, k):
    v, u = np.mgrid[40 : depth.shape[0] - 20 : 12, 40 : depth.shape[1] - 30 : 12]
    z = depth[v, u]
    keep = (z > 0.12) & (z < 1.2)
    pts = unproject(u[keep], v[keep], z[keep], k)
    if len(pts) < 300:
        raise ValueError("桌面有效深度不足")
    rng = np.random.default_rng(87)
    ix = rng.integers(len(pts), size=(100, 3))
    a, b, c = pts[ix].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
    distances = abs(pts @ n.T - (a * n).sum(axis=1))
    fit = distances[:, np.argmax((distances < 0.003).sum(axis=0))] < 0.003
    if fit.mean() < 0.55:
        raise ValueError("未找到连续的工作台平面")
    center = pts[fit].mean(axis=0)
    normal = np.linalg.svd(pts[fit] - center, full_matrices=False)[2][-1]
    return center, normal if normal[2] < 0 else -normal


class WristCamera:
    def __init__(self, record, out):
        import pyrealsense2 as rs

        # Limit OpenCV workers while the controller and camera share the board.
        cv2.setNumThreads(1)
        self.rs = rs
        self.out = out
        self.seq = 0
        self.lock = threading.Lock()
        self.jpeg = None
        self.cal = json.loads(
            Path(__file__).with_name("real_calibration.json").read_text()
        )
        serial = record["camera"]["serial"]
        if (
            serial != self.cal["serial"]
            or record["current_tool_frame"][1]["name"] != self.cal["tool"]
        ):
            raise ValueError("示教相机或工具与标定文件不符")
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.pipe = rs.pipeline()
        profile = self.pipe.start(cfg)
        try:
            intr = (
                profile.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
            )
            self.k = np.array([intr.fx, intr.fy, intr.ppx, intr.ppy])
            self.color_sensor = profile.get_device().first_color_sensor()
            self.depth_sensor = profile.get_device().first_depth_sensor()
            self.scale = self.depth_sensor.get_depth_scale()
            if np.max(abs(self.k - np.array(self.cal["intrinsics"]))) > 1:
                raise ValueError("D435 内参与标定不符")
            self.align = rs.align(rs.stream.color)
            self.rot = Rotation.from_rotvec(self.cal["rotation_vector"])
            self.shift = np.array(self.cal["translation_m"])
            for _ in range(15):
                self.pipe.wait_for_frames(2000)
        except BaseException:
            self.pipe.stop()
            raise

    def capture(self, arm, label):
        with self.lock:
            return self._capture(arm, label)

    def preview(self):
        if self.lock.acquire(blocking=False):
            try:
                fs = self.pipe.poll_for_frames()
                if fs and fs.get_color_frame():
                    self.jpeg = cv2.imencode(
                        ".jpg", np.asanyarray(fs.get_color_frame().get_data())
                    )[1].tobytes()
            finally:
                self.lock.release()
        return self.jpeg

    def read_burst(self, discard):
        # Discard frames queued before settling or before an exposure change.
        frames = []
        for index in range(discard + 5):
            fs = self.align.process(self.pipe.wait_for_frames(1800))
            cf, df = fs.get_color_frame(), fs.get_depth_frame()
            if index >= discard and cf and df:
                frames.append(
                    (
                        np.asanyarray(cf.get_data()).copy(),
                        np.asanyarray(df.get_data()).copy(),
                    )
                )
        if len(frames) != 5:
            raise RuntimeError("D435 缺少同步彩色和深度帧")
        return frames

    def exposure_views(self):
        normal = self.read_burst(4)
        views = dict.fromkeys(("red", "blue"), normal)
        rgb, raw = normal[-1]
        _, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV))
        clipped = ((value >= 245) & (saturation >= 50)).astype("uint8")
        if not cv2.erode(clipped, np.ones((9, 9), np.uint8)).any():
            return normal, views, None, []
        # The RGB imager can lose hue while the stereo imager returns either
        # missing depth or the table behind a sunlit cube. Reacquire both.
        auto = self.rs.option.enable_auto_exposure
        exposure = self.rs.option.exposure
        with ExitStack() as restore:
            for sensor, short_value in (
                (self.color_sensor, 16),
                (self.depth_sensor, 150),
            ):
                auto_before = sensor.get_option(auto)
                exposure_before = sensor.get_option(exposure)
                restore.callback(sensor.set_option, auto, auto_before)
                restore.callback(sensor.set_option, exposure, exposure_before)
                sensor.set_option(auto, 0)
                sensor.set_option(exposure, short_value)
            short = self.read_burst(8)
        recovered = []
        short_rgb, short_raw = short[-1]
        for color in views:
            fresh = find_block(short_rgb, short_raw * self.scale, self.k, color)
            if fresh is None:
                continue
            u, v = map(round, fresh[2])
            if clipped[v - 4 : v + 5, u - 4 : u + 5].mean() < 0.40:
                continue
            original = find_block(rgb, raw * self.scale, self.k, color)
            if original is None or np.linalg.norm(fresh[1] - original[1]) > 0.005:
                views[color] = short
                recovered.append(color)
        if recovered:
            # Both full RGB-D exposures are kept. Each point uses synchronized
            # colour and depth from one exposure, measured at the same stationary pose.
            return short, views, normal[-1], recovered
        return normal, views, None, []

    def _capture(self, arm, label):
        pose = arm.read()["pose"]
        tcp = Rotation.from_euler("xyz", pose[3:])
        xyz = np.array(pose[:3])
        result = {c: [] for c in ("red", "blue")}
        plane_z = []
        normals = []
        frames, by_color, normal_pair, recovered = self.exposure_views()
        for index, (_, raw) in enumerate(frames):
            depth = raw.astype(float) * self.scale
            center, n = table_plane(depth, self.k)
            center = xyz + tcp.apply(self.rot.apply(center) + self.shift)
            normal = tcp.apply(self.rot.apply(n))
            if normal[2] < 0.96:
                raise ValueError("工作台方向与标定不符")
            plane_z.append(center)
            normals.append(normal)
            for color, rows in result.items():
                rgb, block_raw = by_color[color][index]
                block_depth = (
                    depth if block_raw is raw else block_raw.astype(float) * self.scale
                )
                found = find_block(rgb, block_depth, self.k, color)
                if found:
                    _, cam, uv, size = found
                    pt = xyz + tcp.apply(self.rot.apply(cam) + self.shift)
                    rows.append((pt, uv, size))
        finalpose = arm.read()["pose"]
        movement = np.linalg.norm(np.array(finalpose[:3]) - xyz)
        if (
            movement > 0.001
            or (tcp.inv() * Rotation.from_euler("xyz", finalpose[3:])).magnitude()
            > 0.008
        ):
            raise RuntimeError("获取 RGB-D 时机械臂仍在移动")
        center = np.median(plane_z, axis=0)
        normal = np.median(normals, axis=0)
        measured = {}
        for color, rows in result.items():
            if len(rows) < 4:
                continue
            pts = np.array([v[0] for v in rows])
            p = np.median(pts, axis=0)
            if np.max(np.linalg.norm(pts - p, axis=1)) > 0.004:
                raise ValueError("方块深度不稳定 " + color)
            uv = np.median([v[1] for v in rows], axis=0)
            measured[color] = {
                "top": p.tolist(),
                "uv": uv.tolist(),
                "width": np.median([v[2] for v in rows], axis=0).tolist(),
                "height": float(np.dot(p - center, normal)),
            }
        self.seq += 1
        name = f"{self.seq:03d}-{label}"
        cv2.imwrite(str(self.out / (name + ".jpg")), frames[-1][0])
        cv2.imwrite(str(self.out / (name + ".depth.png")), frames[-1][1])
        self.jpeg = cv2.imencode(".jpg", frames[-1][0])[1].tobytes()
        if normal_pair is not None:
            cv2.imwrite(str(self.out / (name + ".auto.jpg")), normal_pair[0])
            cv2.imwrite(str(self.out / (name + ".auto.depth.png")), normal_pair[1])
        obs = {
            "short_exposure_for": recovered,
            "blocks": measured,
            "plane_point": center.tolist(),
            "plane_normal": normal.tolist(),
            "tcp": pose,
            "image": name + ".jpg",
            "time": time.time(),
        }
        (self.out / (name + ".json")).write_text(
            json.dumps(obs, ensure_ascii=False, indent=2)
        )
        return obs

    def close(self):
        self.pipe.stop()

    def clear_table_patch(self, xy, obs):
        """Check the whole open-jaw footprint against the measured tabletop."""
        radius = 0.046
        corners = on_table(
            xy + radius * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]), obs
        )
        tcp = Rotation.from_euler("xyz", obs["tcp"][3:])
        origin = np.array(obs["tcp"][:3]) + tcp.apply(self.shift)
        rotation = tcp * self.rot
        cam = rotation.inv().apply(corners - origin)
        if (cam[:, 2] <= 0).any():
            return False
        pixels = np.rint(cam[:, :2] / cam[:, 2, None] * self.k[:2] + self.k[2:]).astype(
            np.int32
        )
        depth = cv2.imread(
            str(self.out / obs["image"].replace(".jpg", ".depth.png")),
            cv2.IMREAD_UNCHANGED,
        )
        if depth is None:
            raise ValueError("没有落点的深度图")
        if (pixels < 4).any() or (pixels >= np.array(depth.shape[::-1]) - 4).any():
            return False
        mask = np.zeros(depth.shape, np.uint8)
        cv2.fillConvexPoly(mask, pixels, 1)
        v, u = np.nonzero(mask)
        z = depth[v, u] * self.scale
        points = rotation.apply(unproject(u, v, z, self.k)) + origin
        height = (points - obs["plane_point"]) @ np.asarray(obs["plane_normal"])
        flat = (z > 0) & (abs(height) <= 0.006)
        if flat.mean() < 0.78:
            return False
        # The work surface has small mounting holes. Reject larger unseen regions
        # and small coherent protrusions, even at the edge of the gripper opening.
        for anomalies, max_area in (
            (~flat, 0.018 * len(z)),
            ((z > 0) & (height > 0.006), 16),
        ):
            mask[v, u] = anomalies
            solid = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            stats = cv2.connectedComponentsWithStats(solid)[2]
            if np.any(stats[1:, cv2.CC_STAT_AREA] > max_area):
                return False
        return True

    def height_at(self, base_point, obs):
        tcp = Rotation.from_euler("xyz", obs["tcp"][3:])
        origin = np.array(obs["tcp"][:3])
        q = self.rot.inv().apply(
            tcp.inv().apply(np.array(base_point) - origin) - self.shift
        )
        u = round(self.k[0] * q[0] / q[2] + self.k[2])
        v = round(self.k[1] * q[1] / q[2] + self.k[3])
        if not (10 <= u < 630 and 10 <= v < 470):
            raise ValueError("原抓取区域已离开相机视野")
        depth = (
            cv2.imread(
                str(self.out / obs["image"].replace(".jpg", ".depth.png")),
                cv2.IMREAD_UNCHANGED,
            )[v - 5 : v + 6, u - 5 : u + 6]
            * self.scale
        )
        z = depth[depth > 0]
        if len(z) < 45:
            raise ValueError("原抓取区域深度不足")
        pt = origin + tcp.apply(
            self.rot.apply(unproject(u, v, np.median(z), self.k)) + self.shift
        )
        return float(np.dot(pt - np.array(obs["plane_point"]), obs["plane_normal"]))
