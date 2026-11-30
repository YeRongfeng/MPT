"""ROS-free settling checks in simulation time, using legacy setup limits."""
import math

MIN_SETTLE_S = 2.0
STABLE_WINDOW_S = 1.0
MAX_LINEAR_SPEED = 0.05
MAX_ANGULAR_SPEED = 0.1
MAX_ODOM_AGE_S = 0.25


def settled_window(history, reset_stamp_s, now_s):
    """Return window measurements, or None until a fresh stable window exists.

    The velocity limits are those of the original placement validation. Pose
    excursion limits integrate the same limits over the one-second window.
    """
    samples = [s for s in history if s['stamp_s'] >= reset_stamp_s]
    if not samples or now_s - reset_stamp_s < MIN_SETTLE_S:
        return None
    latest = samples[-1]
    if not 0 <= now_s - latest['stamp_s'] <= MAX_ODOM_AGE_S:
        return None
    begin = latest['stamp_s'] - STABLE_WINDOW_S
    index = 0
    while index + 1 < len(samples) and samples[index + 1]['stamp_s'] <= begin:
        index += 1
    samples = samples[index:]
    span = latest['stamp_s'] - samples[0]['stamp_s']
    if span + 1e-6 < STABLE_WINDOW_S:
        return None
    first = samples[0]
    linear = []; angular = []; position = []; orientation = []
    for s in samples:
        values = [s[k] for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw',
                  'linear_x', 'linear_y', 'linear_z', 'angular_x', 'angular_y', 'angular_z')]
        if not all(math.isfinite(v) for v in values):
            return None
        linear.append(math.sqrt(sum(s[k]**2 for k in ('linear_x','linear_y','linear_z'))))
        angular.append(math.sqrt(sum(s[k]**2 for k in ('angular_x','angular_y','angular_z'))))
        position.append(math.sqrt(sum((s[k]-first[k])**2 for k in ('x','y','z'))))
        orientation.append(math.sqrt(sum(math.atan2(math.sin(s[k]-first[k]),
            math.cos(s[k]-first[k]))**2 for k in ('roll','pitch','yaw'))))
    measurements = dict(window_s=span, linear_speed_max=max(linear),
        angular_speed_max=max(angular), position_excursion_m=max(position),
        orientation_excursion_rad=max(orientation), odom_age_s=now_s-latest['stamp_s'])
    if (max(linear) > MAX_LINEAR_SPEED or max(angular) > MAX_ANGULAR_SPEED
            or max(position) > MAX_LINEAR_SPEED*STABLE_WINDOW_S
            or max(orientation) > MAX_ANGULAR_SPEED*STABLE_WINDOW_S):
        return None
    return measurements
