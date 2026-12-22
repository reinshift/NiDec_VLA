"""Forward kinematics and smooth synchronized joint-space grasp planning."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def pose_matrix(position, quaternion):
    """Build a homogeneous transform from metres and an XYZW quaternion."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    transform[:3, 3] = position
    return transform


class ArmKinematics:
    """Compute IK against the actual USD joint frames and limits."""

    def __init__(self, world, side):
        """Read the seven arm joints and the fixed tool attachment.

        Args:
            world: Initialized Isaac workcell.
            side: Left (0) or right (1) arm index.
        """
        spec = world.config["robot"]["arms"][["left", "right"][side]]
        suffix = "LR"[side]
        names = [*spec["joints"], f"grasper_{suffix}_Joint"]
        self.links = []
        self.lower, self.upper = world.limits[world.arm_indices[side]].T.astype(float)
        for name in names:
            prim = world.stage.GetPrimAtPath(f"{world.robot_path}/joints/{name}")
            frames = []
            for i in (0, 1):
                position = prim.GetAttribute(f"physics:localPos{i}").Get()
                rotation = prim.GetAttribute(f"physics:localRot{i}").Get()
                frames.append(pose_matrix(position, [*rotation.GetImaginary(), rotation.GetReal()]))
            axis = prim.GetAttribute("physics:axis").Get() or "X"
            self.links.append((frames[0], np.linalg.inv(frames[1]), np.eye(3)["XYZ".index(axis)]))

    def forward(self, joints):
        """Return the base-relative tool transform for seven arm angles."""
        transform = np.eye(4)
        for i, (parent, child, axis) in enumerate(self.links):
            rotation = np.eye(4)
            if i < len(joints):
                rotation[:3, :3] = Rotation.from_rotvec(axis * joints[i]).as_matrix()
            transform = transform @ parent @ rotation @ child
        return transform

    def solve(self, target, seed):
        """Solve a bounded 6-DoF pose, preferring the nearby joint branch.

        Args:
            target: Desired base-relative homogeneous transform.
            seed: Current or previous seven joint positions.

        Returns:
            Seven joint positions in radians.
        """
        goal = Rotation.from_matrix(target[:3, :3])

        def residual(joints):
            current = self.forward(joints)
            rotation_error = (goal * Rotation.from_matrix(current[:3, :3]).inv()).as_rotvec()
            return np.r_[current[:3, 3] - target[:3, 3], 0.25 * rotation_error,
                         0.001 * (joints - seed)]

        result = least_squares(residual, np.clip(seed, self.lower + 1e-7, self.upper - 1e-7),
                               bounds=(self.lower, self.upper), max_nfev=220,
                               ftol=1e-9, xtol=1e-9, gtol=1e-9)
        error = residual(result.x)
        if np.linalg.norm(error[:3]) > 0.002 or np.linalg.norm(error[3:6]) > 0.003:
            raise ValueError(f"Unreachable IK pose: {error[:6]}")
        return result.x


def joint_segment(start, goal, duration, hz, velocity, acceleration):
    """Sample a rest-to-rest quintic trajectory with joint speed/acceleration bounds.

    Both arms share the same clock and reach the endpoint simultaneously.
    """
    distance = float(np.max(np.abs(goal - start)))
    duration = max(duration, 1.875 * distance / velocity,
                   np.sqrt(5.774 * distance / acceleration))
    ticks = max(1, int(np.ceil(duration * hz)))
    for i in range(1, ticks + 1):
        t = i / ticks
        blend = t**3 * (10 + t * (-15 + 6 * t))
        yield start + blend * (goal - start)


def joint_path(waypoints, durations, hz, velocity, acceleration, local_timing=False):
    """Interpolate multiple joint waypoints with continuous velocity.

    Args:
        waypoints: Ordered equally shaped joint position arrays.
        durations: Minimum time in seconds for each segment.
        hz: Control samples per second.
        velocity: Maximum absolute joint speed in rad/s.
        acceleration: Maximum absolute joint acceleration in rad/s².
        local_timing: Stretch individual constrained segments before applying
            any remaining global time scaling.

    Yields:
        Segment index and joint position at each control tick. Interior
        waypoints have continuous, shape-preserving velocity. The first
        and last endpoints are at rest.
    """
    if len(waypoints) == 2:
        for q in joint_segment(waypoints[0], waypoints[1], durations[0], hz, velocity, acceleration):
            yield 0, q
        return
    durations = np.asarray(durations, dtype=float).copy()
    angles = np.asarray(waypoints, dtype=float)
    passes = 8 if local_timing else 1
    for iteration in range(passes):
        times = np.r_[0.0, np.cumsum(durations)]
        slopes = PchipInterpolator(times, angles, axis=0).derivative()(times)
        slopes[[0, -1]] = 0.0
        spline = CubicHermiteSpline(times, angles, slopes, axis=0)
        # Find exact velocity and acceleration extrema for each cubic segment.
        a, b, c, _ = spline.c
        widths = np.diff(times)[:, None]
        critical = np.divide(-b, 3 * a, out=np.zeros_like(b), where=np.abs(a) > 1e-12)
        critical = np.clip(critical, 0, widths)
        peak_speed = np.max(np.abs(np.stack((c, 3 * a * widths**2 + 2 * b * widths + c,
                                              3 * a * critical**2 + 2 * b * critical + c))), axis=(0, 2))
        peak_acceleration = np.max(np.abs(np.stack((2 * b, 6 * a * widths + 2 * b))), axis=(0, 2))
        segment_scale = np.maximum(1., np.maximum(peak_speed / velocity, np.sqrt(peak_acceleration / acceleration)))
        scale = float(segment_scale.max())
        if scale <= 1.0001 or iteration == passes - 1:
            break
        # Preserve the rest of the path's speed when a short joint transition
        # needs more time. Recompute the continuous knot velocities each pass.
        durations *= segment_scale
    ticks = max(1, int(np.ceil(times[-1] * scale * hz)))
    for i in range(1, ticks + 1):
        t = times[-1] * i / ticks
        segment = min(len(durations) - 1, int(np.searchsorted(times, t, side="left") - 1))
        yield segment, spline(t)


def approach_waypoints(plan, targets):
    """Build the open-jaw waypoints for demonstration and expert resets."""
    spread, height = plan["open_half_span_m"], plan["tool_height_m"]
    depth = plan["grasp_depth_m"]
    distance = plan.get("horizontal_pregrasp_distance_m")
    if distance is None:
        return [targets(spread, y, height) for y in (plan["pregrasp_depth_m"], -.15, depth)]
    # Keep the tools tilted while moving horizontally under the upper shelf.
    final = np.array(targets(spread, depth, height))
    goals = []
    for offset in (distance, distance / 2, 0.):
        poses = final.copy()
        poses[:, 1, 3] -= offset
        goals.append(poses)
    return goals


def solve_arms(world, kinematics, goals, seed):
    """Solve the paired world-frame goals in the current robot base frame."""
    base = world.body.get_link_transforms()[0, world.base]
    inverse = np.linalg.inv(pose_matrix(base[:3], base[3:]))
    return np.concatenate([kin.solve(inverse @ goal, q) for kin, goal, q in
                           zip(kinematics, goals, np.reshape(seed, (2, 7)), strict=True)])


def tracked_tools(kinematics, joints):
    """Convert a joint waypoint to tool targets for closed-loop tracking."""
    tools = []
    for kin, angles in zip(kinematics, np.reshape(joints, (2, 7)), strict=True):
        pose = kin.forward(angles)
        tools.append(np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()])
    return tools
