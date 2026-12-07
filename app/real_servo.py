"""Isolated high-follow sender; the web/vision process supplies measured joint feedback."""

import multiprocessing
import time

import numpy as np
from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e


def stream(servo, qs, times, read_feedback, cancel):
    # Gen3 allows up to 200 Hz and requires intervals no greater than 10 ms.
    # Schedule from the last actual send, never send a burst after a missed slot.
    period = 0.006
    start = time.monotonic()
    last_send = None
    stable_since = None
    at_end = None
    phase = limited = 0.0
    command = qs[0]
    peak = gap_max = 0.0
    count = 0
    try:
        while True:
            now = time.monotonic()
            elapsed = now - start
            stamp, actual = read_feedback()
            if cancel.is_set():
                raise RuntimeError("已停止本轮执行")
            if now - stamp > 0.090:
                raise RuntimeError("实机关节反馈超时")
            err = float(np.max(abs(actual - command)))
            peak = max(peak, err)
            if err > 3.0:
                raise RuntimeError(f"实机关节跟随误差 {err:.2f} 度")
            if phase < times[-1]:
                # A delayed feedback sample can only slow progress along the
                # checked path. Never extrapolate the robot to mask tracking error.
                dt = 0.0 if last_send is None else max(0.0, now - last_send)
                rate = min(1.0, max(0.0, (2.6 - err) / 0.7))
                limited += (1.0 - rate) * dt
                phase = min(times[-1], phase + rate * dt)
                command = np.array([np.interp(phase, times, col) for col in qs.T])
                if elapsed > 2.5 * times[-1] + 1:
                    raise RuntimeError("实机跟随进度异常")
            else:
                if at_end is None:
                    at_end = now
                if err < 0.20:
                    if stable_since is None:
                        stable_since = stamp
                    if stamp - stable_since >= 0.12:
                        break
                else:
                    stable_since = None
                if now - at_end > 2:
                    raise RuntimeError("真机未到达轨迹终点")
            sent = time.monotonic()
            if last_send is not None:
                gap = sent - last_send
                gap_max = max(gap_max, gap)
                if gap > 0.010:
                    raise RuntimeError(
                        f"高跟随发送间隔 {gap * 1000:.1f} ms，已中止轨迹"
                    )
            # The MoveIt samples have already been time-scaled and tapered.
            # Send that trajectory directly, without a second curve-fitting buffer.
            code = servo.rm_movej_canfd(command.tolist(), True, 0, 0, 0)
            if code:
                raise RuntimeError(f"RM75 轨迹发送失败 {code}")
            last_send = sent
            count += 1
            cancel.wait(max(0, sent + period - time.monotonic()))
    except BaseException:
        cancel.set()
        if servo.rm_set_arm_slow_stop():
            raise RuntimeError("控制器未确认减速停止，请现场核查")
        raise
    return {
        "samples_sent": count,
        "elapsed_s": round(time.monotonic() - start, 3),
        "peak_error_deg": round(peak, 3),
        "end_error_deg": round(err, 3),
        "max_send_interval_ms": round(gap_max * 1000, 3),
        "feedback_slowdown_s": round(limited, 3),
    }


def serve(pipe, cancel, info):
    robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    handle = robot.rm_create_robot_arm(info["ip"], info["port"], level=3)
    try:
        if handle.id < 0:
            raise RuntimeError("无法建立独立的真机轨迹连接")
        pipe.send(("ready", None))
        while True:
            kind, payload = pipe.recv()
            if kind == "close":
                break
            if kind == "feedback":
                continue  # Last sample from a segment that just finished.
            if kind != "play" or cancel.is_set():
                raise RuntimeError("真机轨迹发送已中止")
            qs, times, sample = payload

            def read_feedback():
                nonlocal sample
                while pipe.poll():
                    tag, measurement = pipe.recv()
                    if tag != "feedback":
                        raise RuntimeError("轨迹发送期间收到停止或意外指令")
                    sample = measurement
                return sample

            result = stream(robot, qs, times, read_feedback, cancel)
            pipe.send(("result", result))
    except (EOFError, BrokenPipeError):
        pass  # stream() stops the arm if the owner disappears while moving.
    except Exception as exc:
        try:
            pipe.send(("error", str(exc)))
        except (EOFError, OSError):
            pass
    finally:
        if handle.id >= 0:
            robot.rm_delete_robot_arm()
        pipe.close()


class DemoServo:
    def __init__(self, info):
        # Do not fork a running vendor SDK or share its socket with the UI.
        context = multiprocessing.get_context("spawn")
        self.cancel = context.Event()
        self.pipe, child = context.Pipe()
        self.process = context.Process(
            target=serve, args=(child, self.cancel, info), name="rm75-servo"
        )
        self.process.start()
        child.close()
        try:
            if not self.pipe.poll(15):
                raise RuntimeError("真机轨迹进程启动超时")
            self.receive("ready")
        except BaseException:
            self.close()
            raise

    def receive(self, expected):
        try:
            kind, data = self.pipe.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError("真机轨迹进程已断开") from exc
        if kind != expected:
            raise RuntimeError(data if kind == "error" else "意外的轨迹进程应答")
        return data

    def play(self, qs, times, initial, read, stopped):
        if stopped.is_set() or self.cancel.is_set():
            raise RuntimeError("已停止本轮执行")
        start = time.monotonic()
        self.pipe.send(("play", (qs, times, (start, initial))))
        while not self.pipe.poll():
            if stopped.is_set() or time.monotonic() - start > 2.5 * times[-1] + 4:
                self.cancel.set()
                raise RuntimeError("轨迹执行已取消或超时")
            stamp = time.monotonic()
            sample = read()
            try:
                self.pipe.send(("feedback", (stamp, np.array(sample["joint_deg"]))))
            except (BrokenPipeError, ConnectionResetError):
                return self.receive("result")
            self.pipe.poll(max(0, stamp + 0.020 - time.monotonic()))
        return self.receive("result")

    def close(self):
        self.cancel.set()
        try:
            if self.process.is_alive():
                self.pipe.send(("close", None))
        except (BrokenPipeError, OSError):
            pass
        self.pipe.close()
        self.process.join(3)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.process.close()
