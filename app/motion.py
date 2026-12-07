import yaml
from arm_moveit import ompl_parameters
from geometry_msgs.msg import Pose
from model import GROUP_NAME, JOINTS
from moveit_msgs.msg import AllowedCollisionEntry, CollisionObject
from scipy.spatial.transform import Rotation
from shape_msgs.msg import SolidPrimitive


def seconds(t):
    return t.sec + t.nanosec * 1e-9


def box(name, frame, xyz, size, rotation=None):
    obj = CollisionObject()
    obj.id, obj.header.frame_id, obj.operation = name, frame, CollisionObject.ADD
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = map(float, xyz)
    quat = (
        [0.0, 0.0, 0.0, 1.0]
        if rotation is None
        else Rotation.from_matrix(rotation).as_quat()
    )
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (
        map(float, quat)
    )
    shape = SolidPrimitive()
    shape.type = SolidPrimitive.BOX
    shape.dimensions = list(map(float, size))
    obj.primitives, obj.primitive_poses = [shape], [pose]
    return obj


def allow(acm, first, second):
    for name in (first, second):
        if name not in acm.entry_names:
            for row in acm.entry_values:
                row.enabled.append(False)
            acm.entry_names.append(name)
            entry = AllowedCollisionEntry()
            entry.enabled = [False] * len(acm.entry_names)
            acm.entry_values.append(entry)
    a, b = (acm.entry_names.index(n) for n in (first, second))
    acm.entry_values[a].enabled[b] = True
    acm.entry_values[b].enabled[a] = True


def move_group_config(model, urdf, out):
    params = {
        "robot_description": urdf,
        "robot_description_semantic": model.srdf(),
        "robot_description_kinematics": {
            GROUP_NAME: {
                "kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
                "kinematics_solver_timeout": 0.08,
            }
        },
        "robot_description_planning": {
            "joint_limits": {
                n: {
                    "has_acceleration_limits": True,
                    "max_acceleration": 3.0,
                    "has_velocity_limits": True,
                    "max_velocity": 2.0,
                }
                for n in JOINTS
            }
        },
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": ompl_parameters(GROUP_NAME),
        "allow_trajectory_execution": False,
        "publish_robot_description": True,
        "publish_robot_description_semantic": True,
    }
    config = out / "move_group.yaml"
    config.write_text(yaml.safe_dump({"/**": {"ros__parameters": params}}))
    return config
