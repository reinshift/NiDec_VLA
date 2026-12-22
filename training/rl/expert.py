"""Partial physical demonstrations used only to initialize training episodes."""

import numpy as np
from scipy.spatial.transform import Rotation

from teleop.grasp_planning import ArmKinematics, approach_waypoints, joint_path, pose_matrix, solve_arms, tracked_tools


def reset_schedule(options, updates, num_envs):
    """Plan training starts using absolute update numbers, including on resume.

    Args:
        options: Expert reset curriculum or a fixed repeating schedule.
        updates: Total number of PPO updates, including completed updates.
        num_envs: Number of parallel episodes per update.

    Returns:
        Reset stages in update order, then environment order.
    """
    phases = options.get("curriculum", [options.get("schedule")])
    if not phases or any(not phase or not set(phase) <= {"normal", "approach", "aligned"}
                         for phase in phases):
        raise ValueError("Expert reset needs nonempty lists of normal, approach or aligned starts")
    low, high = options["approach_fraction"]
    if not 0 < low <= high < 1:
        raise ValueError("approach_fraction must be inside (0, 1)")
    schedule = []
    for index, phase in enumerate(phases):
        start = index * updates // len(phases)
        end = (index + 1) * updates // len(phases)
        schedule.extend(phase[i % len(phase)] for i in range((end - start) * num_envs))
    return schedule


def approach_rim(tracker, fraction, open_margin):
    """Follow the collector's trajectory up to a fraction of final alignment.

    Args:
        tracker: Evaluation created immediately after the chassis parked.
        fraction: Fraction of the alignment trajectory, with 1 at the rim.
        open_margin: Maximum measured jaw travel from fully open in metres.

    Raises:
        ValueError: IK, chassis, tracking or rack clearance check failed.
    """
    w, p = tracker.world, tracker.plan
    box = tracker.box_start
    tilt = Rotation.from_quat(box[3:])
    orientation = (tilt * Rotation.from_euler("z", 90, degrees=True)).as_quat()
    arms = [ArmKinematics(w, side) for side in range(2)]
    hz = w.config["simulation"]["control_hz"]
    stride = w.config["simulation"]["physics_hz"] // hz

    def targets(spread, depth, height):
        return [pose_matrix(box[:3] + tilt.apply([s * spread, depth, height]), orientation) for s in (-1, 1)]

    def path(goals, durations):
        points = [w.body.get_dof_positions()[0, w.arm_dofs].astype(float)]
        for goal in goals:
            points.append(solve_arms(w, arms, goal, points[-1]))
        return joint_path(points, durations, hz, p["max_joint_speed_rad_s"], p["max_joint_acceleration_rad_s2"])

    def advance():
        for _ in range(stride):
            w.step()
        if not tracker.check_chassis():
            raise ValueError("Chassis moved during expert reset")
        pairs = tracker.contacts.rack.get("expert", {})
        if any(-depth > tracker.limits["maximum_rack_penetration_m"] for depth, _ in pairs.values()):
            raise ValueError("Rack penetration during expert reset")

    tracker.contacts.phase = "expert"
    duration = p["approach_s"]
    for _, q in path(approach_waypoints(p, targets), [duration, duration/2, duration/2]):
        w.command_joints(q)
        advance()
    goals = targets(p["grasp_half_span_m"], p["grasp_depth_m"], p["tool_height_m"])
    alignment = list(path([goals], [p["align_s"]]))
    for _, q in alignment[:max(1, round(len(alignment) * fraction))]:
        w.command(tracked_tools(arms, q), (0., 0., 0.))
        advance()
    tracker.contacts.phase = "policy"
    travel = w.body.get_dof_positions()[0, w.clamps] - w.limits[w.clamps, 0]
    if not w.chassis_parked or not np.all(np.abs(travel) <= open_margin):
        raise ValueError("Expected a parked chassis with both clamps open")
