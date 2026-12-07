"""RealMan SDK access and monitored playback of collision-checked MoveIt samples."""

import threading
import time

import numpy as np
from real_servo import DemoServo
from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e


class PhysicalArm:
    def __init__(self, record, stopped, speed="slow"):
        if speed not in ("demo", "slow"):
            raise ValueError("未知真机速度档")
        self.speed = speed
        self.servo = None
        self.stopped = stopped
        self.lock = threading.RLock()
        self.moving = False
        self.closed = False
        self.robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
        info = record["robot"]
        handle = self.robot.rm_create_robot_arm(info["ip"], info["port"], level=3)
        if handle.id < 0:
            raise RuntimeError("连接 RM75 控制器失败")
        try:
            actual = self.query("rm_get_robot_info")
            tool = self.query("rm_get_current_tool_frame")
            frame = self.query("rm_get_current_work_frame")
            if (
                actual["arm_model"] != "RM_75"
                or actual["arm_dof"] != 7
                or actual["robot_controller_version"] != 3
            ):
                raise ValueError("此轨迹适配器需要三代 RM75")
            taught = record["current_tool_frame"][1]
            if (
                tool["name"] != taught["name"]
                or not np.allclose(tool["pose"], taught["pose"], atol=0.0005)
                or abs(tool["payload"] - taught["payload"]) > 0.02
            ):
                raise ValueError("实际工具与示教的 TCP 或负载不符")
            if frame["name"] != "Base" or not np.allclose(
                frame["pose"], np.zeros(6), atol=0.0005
            ):
                raise ValueError("实际工作坐标系不是 Base")
            self.info = actual
            self.check_ready()
            if speed == "demo":
                self.servo = DemoServo(info)
        except BaseException:
            self.close()
            raise

    def query(self, name):
        with self.lock:
            ret, data = getattr(self.robot, name)()
        if ret != 0:
            raise RuntimeError(f"控制器 {name} 返回 {ret}")
        return data

    def check_ready(self):
        if self.stopped.is_set():
            raise RuntimeError("已停止本轮执行")
        if self.query("rm_get_collision_stage") < 1 or not all(
            self.query("rm_get_joint_en_state")
        ):
            raise RuntimeError("碰撞保护或关节使能状态异常")
        with self.lock:
            trajectory = self.robot.rm_get_arm_current_trajectory()
        if trajectory["return_code"] != 0 or trajectory["trajectory_type"] != 0:
            raise RuntimeError("控制器已有活动轨迹")
        return self.read()

    def read(self):
        state = self.query("rm_get_current_arm_state")
        errors = state["err"]["err"]
        if errors not in ([], [0], ["0"]):
            raise RuntimeError(f"机械臂反馈错误 {errors}")
        if (
            len(state["joint"]) != 7
            or len(state["pose"]) != 6
            or not np.isfinite([*state["joint"], *state["pose"]]).all()
        ):
            raise RuntimeError("无效的实机关节或 TCP 反馈")
        return {"joint_deg": state["joint"], "pose": state["pose"]}

    def gripper(self):
        g = self.query("rm_get_rm_plus_state_info")
        if g["sys_state"] or any(g["dof_err"]):
            raise RuntimeError("RMG24 反馈故障")
        return {
            k: int(g[k][0]) for k in ("pos", "speed", "current", "force", "dof_state")
        }

    def set_gripper(self, target):
        from gripper import set_gripper

        if self.stopped.is_set():
            raise RuntimeError("已停止本轮执行")
        try:
            with self.lock:
                set_gripper(self.robot, target, 6, lambda *_: None, self.stopped.is_set)
        except BaseException:
            # Stop an in-flight finger operation at the latest measured opening.
            with self.lock:
                ret, g = self.robot.rm_get_rm_plus_state_info()
                if ret == 0 and g.get("pos"):
                    self.robot.rm_set_hand_follow_pos(g["pos"], False)
            raise
        g = self.gripper()
        if target == 1000 and g["pos"] < 960:
            raise RuntimeError("夹爪张开反馈未到位")
        if target == 330 and g["pos"] > 760:
            raise RuntimeError("夹爪闭合反馈异常")
        return g

    def request_stop(self):
        self.stopped.set()
        if self.servo is not None:
            self.servo.cancel.set()

    def slow_stop(self):
        if self.moving:
            if self.servo is not None:
                self.servo.cancel.set()
            with self.lock:
                code = self.robot.rm_set_arm_slow_stop()
            if code:
                raise RuntimeError(f"控制器减速停止返回 {code}，请现场核查")
            self.moving = False

    def play(self, qs, times):
        actual = np.array(self.read()["joint_deg"])
        qs = np.rad2deg(qs)
        if np.max(np.abs(actual - qs[0])) > 0.75:
            raise RuntimeError("真机起点已变化，轨迹已作废")
        if self.speed == "demo":
            self.moving = True
            try:
                result = self.servo.play(qs, times, actual, self.read, self.stopped)
            except BaseException:
                self.stopped.set()
                self.slow_stop()
                raise
            self.moving = False
            return result
        start = previous = time.monotonic()
        stamp = 0.0
        peak = 0.0
        samples = 0
        target = qs[0]
        stable = 0
        self.moving = True
        try:
            while True:
                now = time.monotonic()
                elapsed = now - start
                if self.stopped.is_set() or now - previous > 0.22:
                    raise RuntimeError("控制已取消或轨迹发送间隔超限")
                previous = now
                target = np.array([np.interp(elapsed, times, col) for col in qs.T])
                if samples % 5 == 0 or elapsed >= times[-1]:
                    actual = np.array(self.read()["joint_deg"])
                    err = float(np.max(abs(actual - target)))
                    peak = max(peak, err)
                    if err > 3.0:
                        raise RuntimeError(f"实机关节跟随误差 {err:.2f} 度")
                    if elapsed >= times[-1]:
                        stable = stable + 1 if err < 0.24 else 0
                        if stable >= 8:
                            break
                        if elapsed > times[-1] + 3:
                            raise RuntimeError("真机未到达轨迹终点")
                with self.lock:
                    code = self.robot.rm_movej_canfd(target.tolist(), False)
                if code:
                    raise RuntimeError(f"RM75 轨迹发送失败 {code}")
                samples += 1
                stamp = max(stamp + 0.020, time.monotonic() - start)
                self.stopped.wait(max(0, start + stamp - time.monotonic()))
        except BaseException:
            self.slow_stop()
            raise
        self.moving = False
        return {
            "samples_sent": samples,
            "elapsed_s": round(time.monotonic() - start, 3),
            "peak_error_deg": round(peak, 3),
            "end_error_deg": round(err, 3),
        }

    def close(self):
        if not self.closed:
            try:
                self.slow_stop()
            finally:
                if self.servo is not None:
                    self.servo.close()
                self.robot.rm_delete_robot_arm()
                self.closed = True
