"""Compare the physical controller's TCP with MoveIt's FK at the same measured joints."""

import math

import numpy as np
from arm_moveit import Planner
from model import JOINTS, TCP
from motion import move_group_config
from moveit_msgs.srv import GetPositionFK
from scipy.spatial.transform import Rotation


class KinematicsCheck(Planner):
    node_name = "rm75_720_controller_check"

    def add_table(self):
        # FK needs only measured joints and the robot model.
        pass


def inspect_controller(model, arm, out):
    config = move_group_config(model, model.urdf(), out)
    planner = KinematicsCheck(config=config, kinematics=None, logdir=out)
    try:
        client = planner.node.create_client(GetPositionFK, "compute_fk")
        if not client.wait_for_service(timeout_sec=8):
            raise RuntimeError("MoveIt 正运动学服务未就绪")
        measured = arm.read()
        request = GetPositionFK.Request()
        request.header.frame_id = "base_link"
        request.fk_link_names = [TCP]
        request.robot_state.joint_state.name = list(JOINTS)
        request.robot_state.joint_state.position = list(
            map(math.radians, measured["joint_deg"])
        )
        res = planner.call(client, request)
        if res.error_code.val != 1 or len(res.pose_stamped) != 1:
            raise RuntimeError(f"MoveIt FK 错误 {res.error_code.val}")
        pose = res.pose_stamped[0].pose
        predicted = [pose.position.x, pose.position.y, pose.position.z]
        quat = pose.orientation
        rotation = Rotation.from_quat([quat.x, quat.y, quat.z, quat.w])
        pos_err = np.linalg.norm(np.array(measured["pose"][:3]) - predicted)
        angle = (
            Rotation.from_euler("xyz", measured["pose"][3:]).inv() * rotation
        ).magnitude()
        if pos_err > 0.005 or angle > 0.035:
            raise RuntimeError(
                f"MoveIt 与控制器的工具位姿不一致 ({1000 * pos_err:.2f} mm, {angle:.4f} rad)"
            )
        return {
            "controller": arm.info,
            "measured": measured,
            "moveit_xyz_m": predicted,
            "fk_delta_mm": round(1000 * pos_err, 3),
            "fk_delta_rad": round(angle, 5),
            "gripper": arm.gripper(),
            "tool": arm.query("rm_get_current_tool_frame")["name"],
        }
    finally:
        planner.close()
