"""MoveIt Cartesian planning from measured RM75 joints, with SDK and RGB-D feedback."""

import copy
import json
import xml.etree.ElementTree as ET

import numpy as np
from arm_moveit import Planner, ToolKinematics
from geometry_msgs.msg import Pose
from model import FINGERS, GROUP_NAME, JOINTS, TCP
from motion import allow, box, move_group_config, seconds
from moveit_msgs.msg import (
    AttachedCollisionObject,
    CollisionObject,
    PlanningSceneComponents,
)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetPlanningScene
from real_timing import trajectory_times
from real_vision import on_table
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState


def other_block(block):
    return {"red": "blue", "blue": "red"}[block]


def table_block(b):
    return b is not None and 0.018 < b["height"] < 0.037


class PhysicalPlanner(Planner):
    node_name = "rm75_720_moveit"
    group = JOINTS
    group_name = GROUP_NAME

    def __init__(self, model, arm, camera, out):
        self.arm = arm
        self.speed = getattr(arm, "speed", "slow")
        self.cam = camera
        self.out = out
        self.latest = None
        self.last = {}
        # The two workcell cubes are nominally 25 mm. Prefer measured single-block heights.
        self.thickness = {"red": 0.025, "blue": 0.025}
        self.table_origins = {}
        self.load = None
        self.was_attached = None
        self.acm = None
        self.seq = 0
        self.observation_pose = np.array(arm.read()["pose"])
        self.home_view = self.observation_pose[:3].copy()
        # Include the real jaw reach below the user-defined TCP in collision checking.
        tree = ET.fromstring(model.urdf())
        for name in FINGERS:
            collision = ET.SubElement(tree.find(f"link[@name='{name}']"), "collision")
            ET.SubElement(collision, "origin", xyz="0 0 .029")
            ET.SubElement(
                ET.SubElement(collision, "geometry"), "box", size=".008 .024 .048"
            )
        urdf = ET.tostring(tree, encoding="unicode")
        ik = ToolKinematics(
            urdf, group=JOINTS, tcp=TCP, park=model.park, orientation=model.orientation
        )
        self.latest = camera.capture(arm, "initial")
        self.remember(self.latest, None)
        self.table = self.latest["plane_point"]
        self.normal = self.latest["plane_normal"]
        super().__init__(
            config=move_group_config(model, urdf, out), kinematics=ik, logdir=out
        )
        try:
            self.cart = self.node.create_client(
                GetCartesianPath, "compute_cartesian_path"
            )
            self.get_scene = self.node.create_client(
                GetPlanningScene, "get_planning_scene"
            )
            if not self.cart.wait_for_service(
                timeout_sec=8
            ) or not self.get_scene.wait_for_service(timeout_sec=8):
                raise RuntimeError("MoveIt 笛卡尔规划服务未就绪")
            q = GetPlanningScene.Request()
            q.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
            self.acm = self.call(self.get_scene, q).scene.allowed_collision_matrix
            self.check_fk()
            self.update_scene()
        except BaseException:
            self.close()
            raise

    def check_fk(self):
        s = self.arm.read()
        p, R = self.ik.pose(np.deg2rad(s["joint_deg"]))
        measured = Rotation.from_euler("xyz", s["pose"][3:])
        dx = np.linalg.norm(p - s["pose"][:3])
        da = (Rotation.from_matrix(R).inv() * measured).magnitude()
        if dx > 0.004 or da > 0.035:
            raise ValueError(
                f"MoveIt 与真机 TCP 不一致 {1000 * dx:.1f} mm / {np.degrees(da):.1f}°"
            )
        return float(dx)

    def add_table(self):
        p = np.array(self.table)
        n = np.array(self.normal)
        q = ApplyPlanningScene.Request()
        q.scene.is_diff = q.scene.robot_state.is_diff = True
        xy = np.array([0.35, 0.02])
        z = p[2] - np.dot(xy - p[:2], n[:2]) / n[2]
        n = n / np.linalg.norm(n)
        rot = Rotation.from_quat([-n[1], n[0], 0, 1 + n[2]])
        q.scene.world.collision_objects = [
            box(
                "bench",
                "base_link",
                np.r_[xy, z] - 0.025 * n,
                [0.43, 0.44, 0.05],
                rot.as_matrix(),
            )
        ]
        if not self.call(self.apply, q).success:
            raise RuntimeError("工作台碰撞几何加载失败")

    def remember(self, obs, held):
        for n, b in obs["blocks"].items():
            if n != held:
                self.last[n] = b
                if table_block(b):
                    self.thickness[n] = b["height"]

    def observe(self, label):
        obs = self.cam.capture(self.arm, label)
        self.latest = obs
        self.remember(obs, self.held)
        print(
            label,
            {
                n: (np.round(b["top"], 4).tolist(), round(b["height"], 4))
                for n, b in obs["blocks"].items()
            },
            flush=True,
        )
        return obs

    def state(self):
        a = self.arm.read()
        g = self.arm.gripper()
        xyz = {n: b["top"] for n, b in (self.latest or {}).get("blocks", {}).items()}
        if self.held and self.load and self.load.get("verified"):
            xyz[self.held] = (
                np.array(a["pose"][:3])
                + Rotation.from_euler("xyz", a["pose"][3:]).apply(self.load["offset"])
                + [0, 0, self.load["height"] / 2]
            ).tolist()
        return {
            "tcp": a["pose"][:3],
            "joints": dict(zip(JOINTS, np.deg2rad(a["joint_deg"]).tolist())),
            "blocks": xyz,
            "contacts": {},
            "gripper": g,
            "held": self.held,
            "image": self.latest["image"],
        }

    def update_scene(self, touch=None, surface=None):
        req = ApplyPlanningScene.Request()
        sc = req.scene
        sc.is_diff = sc.robot_state.is_diff = True
        sc.allowed_collision_matrix = copy.deepcopy(self.acm)
        if touch:
            for pad in FINGERS:
                allow(sc.allowed_collision_matrix, touch, pad)
        if self.held and surface:
            allow(sc.allowed_collision_matrix, self.held, surface)
        for name, b in self.last.items():
            height = self.load["height"] if name == self.held else self.thickness[name]
            size = [min(0.038, max(0.022, v)) for v in b["width"]] + [height]
            if name == self.held:
                att = AttachedCollisionObject()
                att.link_name = TCP
                att.touch_links = list(FINGERS)
                att.object = box(name, TCP, self.load["offset"], size)
                sc.robot_state.attached_collision_objects.append(att)
            else:
                if name == self.was_attached:
                    att = AttachedCollisionObject()
                    att.link_name = TCP
                    att.object.id = name
                    att.object.operation = CollisionObject.REMOVE
                    sc.robot_state.attached_collision_objects.append(att)
                sc.world.collision_objects.append(
                    box(
                        name, "base_link", np.array(b["top"]) - [0, 0, height / 2], size
                    )
                )
        if not self.call(self.apply, req).success:
            raise RuntimeError("MoveIt 未接受当前物体状态")
        self.was_attached = self.held

    def cartesian(
        self, label, goal, touch=None, surface=None, execute=True, orientation=None
    ):
        xyz = np.array(goal, float)
        a = self.arm.read()
        start = np.array(a["pose"][:3])
        joints = np.deg2rad(a["joint_deg"])
        current = Rotation.from_euler("xyz", a["pose"][3:])
        target_rot = current if orientation is None else orientation
        if np.any(np.minimum(start, xyz) < [0.225, -0.17, 0.03]) or np.any(
            np.maximum(start, xyz) > [0.49, 0.21, 0.35]
        ):
            raise ValueError(f"{label} 超出已示教的桌面工作范围 {xyz.round(3)}")
        if (current.inv() * target_rot).magnitude() > 0.13:
            raise ValueError("当前末端偏离俯抓姿态")
        self.update_scene(touch, surface)
        q = GetCartesianPath.Request()
        q.header.frame_id = "base_link"
        q.group_name = self.group_name
        q.link_name = TCP
        q.max_step = 0.003
        q.avoid_collisions = True
        q.revolute_jump_threshold = 0.11
        q.max_velocity_scaling_factor = 0.18 if self.speed == "demo" else 0.07
        q.max_acceleration_scaling_factor = 0.23 if self.speed == "demo" else 0.08
        js = JointState()
        js.header.stamp = self.node.get_clock().now().to_msg()
        js.name = [*JOINTS, *[f + "_joint" for f in FINGERS]]
        jaw = self.arm.gripper()["pos"] / 1000 * 0.04
        js.position = [*map(float, joints), jaw, jaw]
        self.js.publish(js)
        q.start_state.is_diff = True
        q.start_state.joint_state = js
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, xyz)
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ) = map(float, target_rot.as_quat())
        q.waypoints = [pose]
        reply = self.call(self.cart, q, 15)
        if reply.error_code.val != 1 or reply.fraction < 0.999:
            raise ValueError(
                f"{label} MoveIt 碰撞检查或逆解未通过 ({reply.error_code.val}, {reply.fraction:.0%})"
            )
        jt = reply.solution.joint_trajectory
        if set(jt.joint_names) != set(JOINTS) or len(jt.points) < 2:
            raise ValueError("无效的七轴规划结果")
        ids = [jt.joint_names.index(n) for n in JOINTS]
        qs = np.array([p.positions for p in jt.points])[:, ids]
        ts = np.array([seconds(p.time_from_start) for p in jt.points])
        path = np.array([self.ik.pose(row)[0] for row in qs])
        d = xyz - start
        closest = (
            start
            + np.clip((path - start) @ d / max(np.dot(d, d), 1e-12), 0, 1)[:, None] * d
        )
        if (
            np.max(np.linalg.norm(path - closest, axis=1)) > 0.005
            or np.linalg.norm(path[-1] - xyz) > 0.003
            or np.max(abs(np.diff(qs, axis=0))) > 0.11
            or not np.isfinite(qs).all()
        ):
            raise ValueError("轨迹偏离期望的直线或关节步长超限")
        # Preserve every MoveIt sample and its timing; only stretch time to the bench speed limits.
        if len(ts) < 2 or not np.isfinite(ts).all() or np.any(np.diff(ts) < 0):
            raise ValueError("轨迹时间戳无效")
        keep = np.r_[True, np.any(np.abs(np.diff(qs, axis=0)) > 1e-8, axis=1)]
        qs, ts, path = qs[keep], ts[keep], path[keep]
        if len(qs) < 2:
            raise ValueError("轨迹没有位移")
        ts = trajectory_times(self.speed, label, qs, path, ts)
        self.seq += 1
        (self.out / f"{self.seq:03d}-{label}-trajectory.json").write_text(
            json.dumps(
                {
                    "names": JOINTS,
                    "q_rad": qs.tolist(),
                    "t_s": ts.tolist(),
                    "goal": xyz.tolist(),
                    "fraction": reply.fraction,
                    "execute": execute,
                    "speed": self.speed,
                }
            )
        )
        facts = {"points": len(qs), "seconds": round(ts[-1], 3), "goal": xyz.tolist()}
        if execute:
            facts.update(self.arm.play(qs, ts))
            s = self.arm.read()
            delta = float(np.linalg.norm(xyz - s["pose"][:3]))
            facts["actual_tcp"] = s["pose"][:3]
            facts["tcp_error_mm"] = round(1000 * delta, 2)
            if delta > 0.004:
                raise RuntimeError(f"{label} 真机末端位置误差 {1000 * delta:.1f} mm")
        self.event(label, **facts)
        return facts

    def single_on_table(self, obs, n):
        if n not in obs["blocks"]:
            raise ValueError("相机未完整看到方块 " + n)
        b = obs["blocks"][n]
        if not table_block(b):
            raise ValueError(
                f"{n} 当前实测高度 {b['height'] * 1000:.1f} mm，不是桌面单块"
            )
        return b

    def grasp_source(self, obs, block):
        """Resolve exposed top, its thickness, and the surface to uncover on lift."""
        b = obs["blocks"].get(block)
        other = other_block(block)
        below = obs["blocks"].get(other)
        if b is None:
            if below and below["height"] > 0.037:
                raise ValueError("所选方块可能在下层，请先拿走上面的方块")
            raise ValueError("相机未完整看到所选方块")
        p = np.array(b["top"])
        if table_block(b):
            if (
                below
                and below["height"] > 0.037
                and np.linalg.norm(p[:2] - below["top"][:2]) < 0.045
            ):
                raise ValueError("所选方块上面还有方块")
            return b, "bench", b["height"], on_table(p[:2], obs)
        height = self.thickness[block]
        base_height = self.thickness[other]
        if (
            not 0.042 <= b["height"] <= 0.059
            or abs(b["height"] - height - base_height) > 0.007
            or not all(0.020 <= w <= 0.038 for w in b["width"])
        ):
            raise ValueError("物块高度或轮廓与两个示教方块的双层尺寸不符")
        if below:
            if (
                not table_block(below)
                or np.linalg.norm(p[:2] - below["top"][:2]) > 0.012
            ):
                raise ValueError("另一颜色方块与垛顶不对齐，无法确认下层")
        else:
            # The overhead view can occlude the lower cube completely. Include its
            # full collision volume now; confirm its color and pose before traversing.
            top = on_table(p[:2], obs) + [0, 0, base_height]
            below = {
                "top": top.tolist(),
                "width": [max(0.030, w) for w in b["width"]],
                "height": base_height,
            }
        self.last[other] = below
        return b, other, height, np.array(below["top"])

    def stack_top(self, obs, requested):
        candidates = [n for n, b in obs["blocks"].items() if b["height"] > 0.037]
        if not candidates and all(
            table_block(obs["blocks"].get(n)) for n in ("red", "blue")
        ):
            raise ValueError("两个方块已经分开放在桌面上")
        if len(candidates) != 1:
            raise ValueError("当前画面未识别到唯一的双层垛顶")
        top = candidates[0]
        if requested not in ("top", top):
            raise ValueError("指定颜色不在垛顶，请先拿走上面的方块")
        self.grasp_source(obs, top)
        return top

    def target(self, b):
        p = np.array(b["top"])
        p[2] -= self.cam.cal["grasp_top_minus_tcp_m"]
        return p

    def pick(self, block, require_stack=False, initial=None):
        if self.held == block:
            if self.load and self.load.get("verified"):
                return
            raise ValueError("上次抬升尚未核实，请现场检查夹爪")
        if self.held or self.arm.gripper()["pos"] < 950:
            raise ValueError("夹爪已闭合或持物，禁止开始新的抓取")
        self.arm.check_ready()
        if initial is None:
            initial = self.observe("before-grasp")
        b0, surface, _, _ = self.grasp_source(initial, block)
        if require_stack and surface == "bench":
            raise ValueError("目标已经离开垛顶")
        target = self.target(b0)
        hover = target + [0, 0, 0.115]
        self.cartesian(
            "pregrasp", hover, orientation=Rotation.from_matrix(self.ik.orientation)
        )
        obs = self.observe("pregrasp")
        b, fresh_surface, height, support = self.grasp_source(obs, block)
        if (
            fresh_surface != surface
            or np.linalg.norm(np.array(b["top"]) - b0["top"]) > 0.009
        ):
            raise ValueError("两次实测位置差异过大，停止下降")
        if surface == "bench":
            self.table_origins[block] = b["top"][:2]
        target = self.target(b)
        self.cartesian("approach", target, touch=block)
        g = self.arm.set_gripper(330)
        self.event("close", feedback=g)
        a = self.arm.read()
        center = np.array(b["top"]) - [0, 0, height / 2]
        offset = (
            Rotation.from_euler("xyz", a["pose"][3:])
            .inv()
            .apply(center - a["pose"][:3])
        )
        self.load = {
            "source": b,
            "height": height,
            "support": surface,
            "support_top": support.tolist(),
            "offset": offset.tolist(),
            "hover": hover.tolist(),
        }
        self.held = block
        if g["speed"] != 0 or g["pos"] < 338:
            raise RuntimeError("夹爪未在物块上停止，停止抬升")
        self.cartesian("lift", hover, touch=block, surface=surface)
        obs = self.observe("lift")
        g = self.arm.gripper()
        recovered = self.cam.height_at(support, obs)
        expected = 0.0
        if surface != "bench":
            base = self.single_on_table(obs, surface)
            if np.linalg.norm(np.array(base["top"]) - support) > 0.012:
                raise ValueError("抬升后底块位置与抓取前不一致，已停在上方")
            self.load["support_top"] = base["top"]
            expected = base["height"]
        if (
            abs(recovered - expected) > 0.012
            or not 338 <= g["pos"] <= 760
            or g["speed"] != 0
        ):
            raise RuntimeError(
                f"抬升未核实，原位深度距桌面 {1000 * recovered:.1f} mm，夹爪反馈 {g['pos']}"
            )
        self.load["verified"] = True
        self.event(
            "lift_verified", support=surface, source_height_m=recovered, gripper=g
        )
        return self.state()["tcp"]

    def stack(self, top, bottom):
        if top == bottom:
            raise ValueError("需要两个不同颜色")
        before = None
        if not self.held:
            before = self.observe("before-stack")
            upper = before["blocks"].get(top)
            if (
                bottom not in before["blocks"]
                and upper
                and 0.038 < upper["height"] < 0.067
            ):
                raise ValueError(
                    "上层方块已处于双层高度。可输入“把上面的方块拿下来放回桌面”。"
                )
            self.single_on_table(before, bottom)
            self.single_on_table(before, top)
        if bottom not in self.last:
            raise ValueError("缺少实测底块位置")
        base = self.last[bottom].copy()
        self.pick(top, initial=before)
        goal = np.array(base["top"])
        goal[2] -= self.cam.cal["place_top_minus_tcp_m"]
        hover = goal + [0, 0, 0.108]
        self.cartesian("transfer", hover, touch=top)
        obs = self.observe("preplace")
        fresh = self.single_on_table(obs, bottom)
        if np.linalg.norm(np.array(fresh["top"]) - base["top"]) > 0.009:
            raise ValueError("底块位置已变化，停止下降")
        goal = np.array(fresh["top"])
        goal[2] -= self.cam.cal["place_top_minus_tcp_m"]
        goal[2] += 0.002
        self.cartesian("lower", goal, touch=top, surface=bottom)
        g = self.arm.set_gripper(1000)
        self.event("open", feedback=g)
        h = self.load["height"]
        released = np.array(fresh["top"]) + [0, 0, h]
        self.last[top] = {
            **self.load["source"],
            "top": released.tolist(),
            "height": fresh["height"] + h,
        }
        self.held = None
        self.load = None
        self.cartesian("retreat", hover, touch=top)
        self.cartesian(
            "observe",
            self.home_view,
            orientation=Rotation.from_euler("xyz", self.observation_pose[3:]),
        )
        obs = self.confirm_visible(self.observe("released"), (top,))
        measured = obs["blocks"][top]
        delta = np.array(measured["top"]) - fresh["top"]
        visible_bottom = obs["blocks"].get(bottom)
        if (
            visible_bottom
            and np.linalg.norm(np.array(visible_bottom["top"][:2]) - fresh["top"][:2])
            > 0.012
        ):
            raise ValueError("释放后检测到底块偏离了放置位置")
        lateral = float(np.linalg.norm(delta[:2]))
        err = abs(delta[2] - h)
        if (
            lateral > 0.012
            or err > 0.010
            or abs(measured["height"] - fresh["height"] - h) > 0.010
            or self.arm.gripper()["pos"] < 960
        ):
            raise ValueError(
                f"松爪后未核实堆叠，水平中心偏差 {1000 * lateral:.1f} mm，高差 {1000 * delta[2]:.1f} mm"
            )
        self.event(
            "stack_verified",
            xy_error_mm=round(lateral * 1000, 2),
            height_delta_mm=round(delta[2] * 1000, 2),
            image=obs["image"],
        )
        return {top: measured["top"], bottom: fresh["top"]}

    def landing(self, obs, block, base_xy):
        base_xy = np.asarray(base_xy)
        toward_center = 1 if base_xy[1] < 0.02 else -1
        candidates = []
        if block in self.table_origins:
            candidates.append(self.table_origins[block])
        for dx, dy in ((0, toward_center), (0, -toward_center), (1, 0), (-1, 0)):
            candidates.append(base_xy + 0.090 * np.array([dx, dy]))
        for xy in map(np.asarray, candidates):
            if (
                np.all(xy >= [0.245, -0.145])
                and np.all(xy <= [0.47, 0.185])
                and np.linalg.norm(xy - base_xy) >= 0.070
                and self.cam.clear_table_patch(xy, obs)
            ):
                return on_table(xy, obs)
        raise ValueError("当前视野中没有能核实的空桌面落点")

    def overview(self, label):
        pose = self.arm.read()["pose"]
        orientation = Rotation.from_euler("xyz", self.observation_pose[3:])
        if (
            np.linalg.norm(self.home_view - pose[:3]) > 0.002
            or (Rotation.from_euler("xyz", pose[3:]).inv() * orientation).magnitude()
            > 0.01
        ):
            self.cartesian("observe", self.home_view, orientation=orientation)
        return self.observe(label)

    def confirm_visible(self, obs, expected):
        if not all(n in obs["blocks"] for n in expected):
            # The arm and open gripper are stationary. Retry only the observation.
            obs = self.observe("release-recheck")
            if not all(n in obs["blocks"] for n in expected):
                raise ValueError(
                    "已松爪并回到观察位，最终复拍仍有遮挡或方块未入镜，无法确认放置"
                )
        return obs

    def unstack(self, requested, hold=False, initial=None):
        if self.held:
            if (
                requested not in ("top", self.held)
                or not self.load
                or not self.load.get("verified")
                or self.load["support"] == "bench"
            ):
                raise ValueError("夹爪已持物，请先将手中方块放回桌面")
            top = self.held
            if not hold:
                self.place(top)
        else:
            obs = initial if initial is not None else self.observe("before-unstack")
            top = self.stack_top(obs, requested)
            if not hold:
                # Find a visible free destination before closing the jaws.
                destination = self.landing(obs, top, obs["blocks"][top]["top"][:2])
            self.pick(top, require_stack=True, initial=obs)
            if not hold:
                self.release_to_table(top, destination)
        return {"top": top, "bottom": other_block(top)}

    def place(self, block, reference=None, side=None):
        if reference is not None or side is not None:
            raise ValueError("真机暂未标定指定的左右落点，可说“放回桌面”")
        if self.held is None:
            obs = self.observe("before-table-place")
            b, surface, _, _ = self.grasp_source(obs, block)
            if surface == "bench":
                if self.arm.gripper()["pos"] < 960:
                    raise ValueError("夹爪未张开，无法核实放置状态")
                return b["top"]
            self.unstack(block, initial=obs)
            return self.latest["blocks"][block]["top"]
        if self.held != block or not self.load or not self.load.get("verified"):
            raise ValueError("尚未核实夹爪持有所选方块")
        obs = self.overview("table-survey")
        base = self.single_on_table(obs, other_block(block))
        destination = self.landing(obs, block, base["top"][:2])
        return self.release_to_table(block, destination)

    def release_to_table(self, block, destination):
        if self.held != block or not self.load or not self.load.get("verified"):
            raise ValueError("尚未核实夹爪持有所选方块")
        other = other_block(block)
        base = self.last.get(other)
        if not table_block(base):
            raise ValueError("无法核实另一方块在桌面的位置")
        base_xy = np.array(base["top"][:2])
        if self.load["support"] == other:
            original = np.array(self.load["support_top"][:2])
            if np.linalg.norm(base_xy - original) > 0.012:
                raise ValueError("底块已偏离抬升时的位置，请在现场核对")
            base_xy = original
        if np.linalg.norm(destination[:2] - base_xy) < 0.070:
            raise ValueError("桌面落点距离底块不足")
        # Look slightly ahead of the TCP: directly overhead the near edge of the
        # footprint is hidden by the wrist at a reachable transfer height.
        hover = destination + [0, 0, 0.200]
        survey = hover.copy()
        survey[0] = max(0.225, survey[0] - 0.030)
        self.cartesian("transfer", survey, touch=block)
        obs = self.observe("table-preplace")
        if (
            not self.cam.clear_table_patch(destination[:2], obs)
            or abs(on_table(destination[:2], obs)[2] - destination[2]) > 0.006
        ):
            raise ValueError("放置前未能再次核实空桌面，夹爪保持抓取")
        surface = on_table(destination[:2], obs)
        goal = surface.copy()
        goal[2] += 0.002 - self.cam.cal["place_top_minus_tcp_m"]
        g = self.arm.gripper()
        if not 338 <= g["pos"] <= 760 or g["speed"] != 0:
            raise ValueError("放置前夹爪持物反馈异常")
        self.cartesian("align-place", hover, touch=block)
        self.cartesian("lower", goal, touch=block, surface="bench")
        g = self.arm.set_gripper(1000)
        self.event("open", feedback=g)
        h = self.load["height"]
        self.last[block] = {
            **self.load["source"],
            "top": (surface + [0, 0, h]).tolist(),
            "height": h,
        }
        self.held = self.load = None
        self.cartesian("retreat", hover, touch=block)
        obs = self.confirm_visible(self.overview("table-released"), (block, other))
        released = self.single_on_table(obs, block)
        lower = self.single_on_table(obs, other)
        release_xy = np.array(released["top"][:2])
        release_err = float(np.linalg.norm(release_xy - surface[:2]))
        base_err = float(np.linalg.norm(np.array(lower["top"][:2]) - base_xy))
        separation = float(np.linalg.norm(release_xy - lower["top"][:2]))
        if (
            release_err > 0.012
            or base_err > 0.012
            or separation < 0.055
            or abs(released["height"] - h) > 0.008
            or self.arm.gripper()["pos"] < 960
        ):
            raise ValueError("松爪后未能同时确认两个方块分开落在桌面上，请查看现场")
        self.event(
            "table_place_verified",
            block=block,
            destination=surface.tolist(),
            release_error_mm=round(1000 * release_err, 1),
            base_shift_mm=round(1000 * base_err, 1),
            separation_mm=round(1000 * separation, 1),
            heights_mm={
                n: round(v["height"] * 1000, 1) for n, v in obs["blocks"].items()
            },
            image=obs["image"],
        )
        return released["top"]
