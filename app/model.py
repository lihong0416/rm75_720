"""Construct the RM75 planning model from the calibrated workcell geometry."""

import itertools
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = tuple(f"joint{i}" for i in range(1, 8))
GROUP_NAME = "rm_group"
FINGERS = ("left_pad", "right_pad")
SIDE = 0.040
TCP = "rmg24_tcp"
TABLE_HALF = (0.16, 0.14, 0.015)
PAD_HALF = (0.004, 0.012, 0.0325)
PAD_CENTER = (0, 0, -0.0185)
PALM_HALF = (0.045, 0.023, 0.025)
PALM_DISTANCE = 0.059


def vector(values):
    return " ".join(f"{v:.9g}" for v in values)


def load_robot_xml(path):
    root = ET.parse(path).getroot()
    # The recorded CAD export calls these joint_1..7. The RM75 ROS driver uses joint1..7.
    for index, name in enumerate(JOINTS, start=1):
        joint = root.find(f".//joint[@name='joint_{index}']")
        if joint is None:
            raise ValueError(f"{path.name} 缺少第 {index} 轴")
        joint.set("name", name)
    return root


class Model:
    def __init__(self, root):
        self.assets = root
        self.urdf_path = root / "RM75-6FB-V.urdf"
        record = json.loads((root / "robot.json").read_text())
        if (
            record["robot"]["model"] != "RM75"
            or record["current_work_frame"][1]["name"] != "Base"
        ):
            raise ValueError("示教文件的机械臂或基坐标系与 RM75 工作站不匹配")
        self.tool = np.asarray(record["current_tool_frame"][1]["pose"], dtype=float)
        if not np.allclose(self.tool, [0, 0, 0.125, 0, 0, 0], atol=0.0001):
            raise ValueError(
                "此夹爪几何对应已记录的 RMG24D435 工具，TCP 为法兰 Z +125 mm"
            )
        points = {p["name"]: p for p in record["points"]}
        self.park = np.deg2rad(points["home"]["joint_deg"])
        self.red = np.array(points["grasp_close"]["tcp_pose_m_rad"][:3])
        self.blue = np.array(points["place_open"]["tcp_pose_m_rad"][:3])
        self.table_top = float(self.red[2] - SIDE / 2)
        center = (self.red[:2] + self.blue[:2]) / 2
        self.table_pos = [*center, self.table_top - TABLE_HALF[2]]
        self.orientation = Rotation.from_euler("xyz", [math.pi, 0, math.pi]).as_matrix()

    def urdf(self):
        robot = load_robot_xml(self.urdf_path)
        for mesh in robot.iter("mesh"):
            name = Path(mesh.get("filename")).name.lower()
            mesh.set("filename", (self.assets / "meshes" / name).resolve().as_uri())
        # The camera bracket stays at its zero angle in this workstation model.
        camera = robot.find("joint[@name='camera_rojoint']")
        camera.set("type", "fixed")
        for tag in ("limit", "axis"):
            el = camera.find(tag)
            if el is not None:
                camera.remove(el)

        def part(name, parent, xyz, half=None, side=None):
            link = ET.SubElement(robot, "link", name=name)
            if half:
                for tag in ("visual", "collision"):
                    shape = ET.SubElement(link, tag)
                    if side is not None:
                        ET.SubElement(shape, "origin", xyz=vector(PAD_CENTER))
                    ET.SubElement(
                        ET.SubElement(shape, "geometry"),
                        "box",
                        size=vector(2 * np.array(half)),
                    )
            joint = ET.SubElement(
                robot,
                "joint",
                name=name + "_joint",
                type="fixed" if side is None else "prismatic",
            )
            ET.SubElement(joint, "parent", link=parent)
            ET.SubElement(joint, "child", link=name)
            ET.SubElement(joint, "origin", xyz=vector(xyz), rpy="0 0 0")
            if side is not None:
                ET.SubElement(joint, "axis", xyz=vector([side, 0, 0]))
                ET.SubElement(
                    joint, "limit", lower="0", upper=".04", velocity=".12", effort="18"
                )

        part(TCP, "link_7", self.tool[:3])
        part("rmg24_palm", "link_7", [0, 0, PALM_DISTANCE], PALM_HALF)
        for name, sign in zip(FINGERS, [1, -1]):
            part(
                name,
                "rmg24_palm",
                [sign * PAD_HALF[0], 0, self.tool[2] - PALM_DISTANCE],
                PAD_HALF,
                sign,
            )
        return ET.tostring(robot, encoding="unicode")

    def srdf(self):
        robot = ET.Element("robot", name=ET.parse(self.urdf_path).getroot().get("name"))
        group = ET.SubElement(robot, "group", name=GROUP_NAME)
        ET.SubElement(group, "chain", base_link="base_link", tip_link=TCP)
        # Adjacent shells and the fixed, bolted camera/tool assembly overlap at their mounts.
        chain = ["base_link", *[f"link_{i}" for i in range(1, 8)]]
        adjacent = list(itertools.pairwise(chain))
        adjacent += [
            ("link_7", "camera_rolink"),
            ("camera_rolink", "camera_link"),
            ("link_7", "camera_link"),
            ("link_7", "rmg24_palm"),
            ("camera_rolink", "rmg24_palm"),
            ("camera_link", "rmg24_palm"),
            *(("rmg24_palm", f) for f in FINGERS),
        ]
        for a, b in adjacent:
            ET.SubElement(
                robot, "disable_collisions", link1=a, link2=b, reason="Adjacent"
            )
        return ET.tostring(robot, encoding="unicode")
