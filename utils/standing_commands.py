"""Reproducible command coverage around the locomotion policy's standing mode."""

import numpy as np


STANDING_PROFILES = (
    "stand_hold", "stand_small", "abrupt_stop", "brake_to_stand",
    "stop_restart", "threshold_crossing",
)


def standing_initial_bounds(robot_config, joint_jitter=.02):
    """Small valid stance/velocity variations, including recovery into standing."""
    if not np.isfinite(joint_jitter) or joint_jitter < 0:
        raise ValueError("initial joint jitter must be finite and nonnegative")
    pose = np.r_[robot_config.default_base_pos, robot_config.default_joint_pos].astype(np.float32)
    lower, upper = pose.copy(), pose.copy()
    lower[7:] -= joint_jitter
    upper[7:] += joint_jitter
    lower[2] -= .5 * joint_jitter
    upper[2] += .5 * joint_jitter
    # Quaternion is kept valid and upright. Angular-velocity perturbations
    # produce small measured tilt transients after initialization.
    velocity = np.full(29, 2. * joint_jitter, dtype=np.float32)
    return dict(q_lb=lower, q_ub=upper, v_lb=-velocity, v_ub=velocity)


def make_standing_schedule(batch_size, queries, control_dt, lower, upper, rng):
    """Return exact stops, near-threshold commands, braking and repeated restarts.

    The policy switches mode at norm(command) == 0.05, including yaw command.
    Dwell times are independent of gait phase. All commands respect the supplied
    policy box; state dynamics and the locomotion policy are untouched.
    """
    lower, upper = np.asarray(lower), np.asarray(upper)
    if (batch_size < 1 or queries < 1 or control_dt <= 0
            or lower.shape != (3,) or upper.shape != (3,)
            or not np.isfinite([lower, upper]).all()
            or np.any(lower >= 0) or np.any(upper <= 0)):
        raise ValueError("standing collection needs positive sizes and bounds straddling zero")
    labels = np.asarray(STANDING_PROFILES)[np.arange(batch_size) % len(STANDING_PROFILES)].copy()
    rng.shuffle(labels)
    directions = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                           [0, 0, 1], [0, 0, -1], [1, 1, .5], [-1, 1, -.5]], dtype=float)
    names = np.array(["forward", "backward", "left", "right", "turn_left",
                      "turn_right", "combined_left", "combined_right"])
    modes = np.arange(batch_size) % len(directions)
    rng.shuffle(modes)
    command = np.zeros((batch_size, queries, 3), dtype=np.float32)

    for row, label in enumerate(labels):
        direction = directions[modes[row]]
        direction = direction / np.linalg.norm(direction)
        active_axes = np.abs(direction) > 0
        axis_limits = np.where(direction >= 0, upper, -lower)
        maximum = np.min(axis_limits[active_axes] / np.abs(direction[active_axes]))

        def moving():
            return direction * rng.uniform(.25, .95) * maximum

        def dwell(low, high):
            return max(1, int(round(rng.uniform(low, high) / control_dt)))

        if label == "stand_hold":
            continue
        cursor = 0
        while cursor < queries:
            if label == "stand_small":
                length = dwell(.5, 4.)
                magnitude = rng.choice([0., .01, .025, .04, .049])
                command[row, cursor:cursor + length] = direction * min(magnitude, maximum)
                cursor += length
            elif label == "threshold_crossing":
                for magnitude in rng.permutation([0., .04, .049, .051, .06, .10]):
                    length = dwell(.3, 2.)
                    command[row, cursor:cursor + length] = direction * min(magnitude, maximum)
                    cursor += length
            else:
                if label == "stop_restart":
                    cursor += dwell(2., 6.)
                target = moving()
                length = dwell(2., 6.)
                command[row, cursor:cursor + length] = target
                cursor += length
                if label == "brake_to_stand":
                    length = dwell(.3, 2.)
                    stop = min(queries, cursor + length)
                    fraction = np.arange(stop - cursor) / length
                    gain = 1. - fraction * fraction * (3. - 2. * fraction)
                    command[row, cursor:stop] = gain[:, None] * target
                    cursor += length
                cursor += dwell(3., 9.)
    return np.clip(command, lower, upper).astype(np.float32), labels, names[modes]
