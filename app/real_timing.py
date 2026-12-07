"""Time parameterization of MoveIt samples for the two physical RM75 speed settings."""

import numpy as np


def sample_accelerations(points, dt):
    velocity = np.diff(points, axis=0) / dt[:, None]
    with_stops = np.pad(velocity, ((1, 1), (0, 0)))
    spacing = (np.r_[0, dt] + np.r_[dt, 0]) / 2
    return np.diff(with_stops, axis=0) / spacing[:, None]


def trajectory_times(speed, label, joints, path, planned):
    joint_step = np.max(np.abs(np.diff(joints, axis=0)), axis=1)
    tcp_step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    descending = label in ("approach", "lower")
    if speed == "slow":
        joint_limit = 6.0
        tcp_limit = 0.018 if descending else 0.040
    elif speed == "demo":
        if descending:
            # Taper both limits over the last 35 mm. The final 10 mm are precise.
            remaining = np.linalg.norm(path[1:] - path[-1], axis=1)
            fraction = np.clip((remaining - 0.010) / 0.025, 0.0, 1.0)
            joint_limit = 8.0 + 6.0 * fraction
            tcp_limit = 0.020 + 0.025 * fraction
        else:
            joint_limit, tcp_limit = 16.0, 0.090
    else:
        raise ValueError("未知真机速度档")
    dt = np.maximum.reduce(
        [
            np.diff(planned),
            joint_step / np.deg2rad(joint_limit),
            tcp_step / tcp_limit,
            np.full(len(planned) - 1, 0.015),
        ]
    )
    if speed == "demo":
        # Limit acceleration also where speed bounds change, including starts and stops.
        joint_acc = np.abs(sample_accelerations(joints, dt)).max()
        tcp_acc = np.linalg.norm(sample_accelerations(path, dt), axis=1).max()
        dt *= np.sqrt(max(1.0, joint_acc / np.deg2rad(55), tcp_acc / 0.32))
    return np.r_[0.0, np.cumsum(dt)]
