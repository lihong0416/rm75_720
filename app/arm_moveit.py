import json
import os
import subprocess
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan
from rclpy.executors import SingleThreadedExecutor
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState


def ompl_parameters(group_name):
    return {
        "planning_plugins": ["ompl_interface/OMPLPlanner"],
        "request_adapters": [
            "default_planning_request_adapters/ResolveConstraintFrames",
            "default_planning_request_adapters/CheckStartStateBounds",
            "default_planning_request_adapters/CheckStartStateCollision",
        ],
        "response_adapters": [
            "default_planning_response_adapters/AddTimeOptimalParameterization",
            "default_planning_response_adapters/ValidateSolution",
        ],
        "planner_configs": {
            "RRTConnect": {"type": "geometric::RRTConnect", "range": 0.0}
        },
        group_name: {
            "planner_configs": ["RRTConnect"],
            "longest_valid_segment_fraction": 0.007,
        },
    }


class ToolKinematics:
    def __init__(
        self,
        urdf,
        *,
        group,
        tcp,
        park,
        orientation=None,
    ):
        by_child = {
            j.find("child").get("link"): j for j in ET.fromstring(urdf).findall("joint")
        }
        self.park = np.asarray(park)
        link = tcp
        chain = []
        while link in by_child:
            j = by_child[link]
            chain.append(j)
            link = j.find("parent").get("link")
        self.steps = []
        self.bounds = []
        for j in reversed(chain):
            origin = j.find("origin")
            origin = {} if origin is None else origin.attrib
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            fixed = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            axis = None
            index = None
            if j.get("type") == "revolute":
                index = group.index(j.get("name"))
                axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
                self.bounds.append(
                    tuple(float(j.find("limit").get(k)) for k in ("lower", "upper"))
                )
            self.steps.append((xyz, fixed, axis, index))
        self.bounds = np.array(self.bounds).T
        self.orientation = (
            Rotation.from_euler("x", np.pi).as_matrix()
            if orientation is None
            else orientation
        )

    def pose(self, q):
        xyz = np.zeros(3)
        rot = np.eye(3)
        for off, fixed, axis, index in self.steps:
            xyz += rot @ off
            rot = rot @ fixed
            if axis is not None:
                rot = rot @ Rotation.from_rotvec(axis * q[index]).as_matrix()
        return xyz, rot


class Planner:
    publish_start_state = True

    def __init__(self, *, config, kinematics, logdir):
        self.proc = None
        self.node = None
        self.events = []
        self.held = None
        self.ik = kinematics
        self.log = (logdir / ("move-group-" + str(time.monotonic_ns()) + ".log")).open(
            "wb"
        )
        # Jazzy 2.12.4 can unload a capability before rclcpp destroys its callback group.
        plugins = [
            "moveit_move_group_default_capabilities",
            "moveit_ompl_planner_plugin",
            "moveit_kdl_kinematics_plugin",
            "moveit_default_planning_request_adapter_plugins",
            "moveit_default_planning_response_adapter_plugins",
            "collision_detector_fcl_plugin",
        ]
        env = {**os.environ, "LD_PRELOAD": ":".join("lib" + p + ".so" for p in plugins)}
        self.proc = subprocess.Popen(
            [
                "/opt/ros/jazzy/lib/moveit_ros_move_group/move_group",
                "--ros-args",
                "--params-file",
                str(config),
            ],
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        try:
            rclpy.init()
            self.node = rclpy.create_node(self.node_name)
            self.js = (
                self.node.create_publisher(JointState, "joint_states", 10)
                if self.publish_start_state
                else None
            )
            self.client = self.node.create_client(GetMotionPlan, "plan_kinematic_path")
            self.apply = self.node.create_client(
                ApplyPlanningScene, "apply_planning_scene"
            )
            self.executor = SingleThreadedExecutor()
            self.executor.add_node(self.node)
            self.spinning = threading.Thread(target=self.executor.spin, daemon=True)
            self.spinning.start()
            end = time.monotonic() + 35
            while not self.client.wait_for_service(timeout_sec=0.3):
                if self.proc.poll() is not None or time.monotonic() > end:
                    raise RuntimeError("MoveIt 初始化失败 " + self.log.name)
            if not self.apply.wait_for_service(timeout_sec=5):
                raise RuntimeError("MoveIt PlanningScene 启动失败")
            self.add_table()
        except BaseException:
            self.close()
            raise

    def call(self, client, req, timeout=15):
        future = client.call_async(req)
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        if not done.wait(timeout):
            raise TimeoutError("MoveIt 服务响应超时")
        return future.result()

    def event(self, action, **kwargs):
        row = dict(action=action, **kwargs)
        self.events.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if hasattr(self, "executor"):
            self.executor.shutdown(timeout_sec=2.0)
            self.spinning.join(timeout=3.0)
        if self.node:
            self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        self.log.close()
