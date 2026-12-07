import time

from Robotic_Arm.rm_robot_interface import RoboticArm


def set_gripper(
    robot: RoboticArm,
    target: int,
    timeout: float,
    log_command,
    should_abort=lambda: False,
) -> None:
    if should_abort():
        raise RuntimeError("operator requested stop")
    ret, state = robot.rm_get_rm_plus_state_info()
    if ret != 0:
        raise RuntimeError(f"gripper state ret={ret}")
    hand = [int(v) for v in state.get("pos", [0] * 6)[:6]]
    hand += [0] * (6 - len(hand))
    start = hand[0]
    hand[0] = int(target)
    log_command("gripper", {"target": target, "start": start})
    ret = robot.rm_set_hand_follow_pos(hand, False)
    if ret != 0:
        raise RuntimeError(f"rm_set_hand_follow_pos({target}) ret={ret}")
    if abs(start - target) <= 2:
        return
    deadline = time.monotonic() + timeout
    moved = False
    stable = 0
    previous = start
    while time.monotonic() < deadline:
        if should_abort():
            raise RuntimeError("operator requested stop")
        ret, state = robot.rm_get_rm_plus_state_info()
        if ret != 0:
            raise RuntimeError(f"gripper state while waiting ret={ret}")
        pos = int(state.get("pos", [previous])[0])
        speed = int(state.get("speed", [0])[0])
        moved = moved or speed != 0 or abs(pos - start) >= 2 or abs(pos - previous) >= 2
        stable = stable + 1 if moved and speed == 0 else 0
        if stable >= 3:
            return
        previous = pos
        time.sleep(0.1)
    raise RuntimeError(f"gripper did not finish within {timeout:.1f}s")
