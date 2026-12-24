"""Partial physical demonstrations used only to initialize training episodes."""

import numpy as np
from scipy.spatial.transform import Rotation

from teleop.grasp_planning import ArmKinematics, approach_waypoints, joint_path, pose_matrix, solve_arms, tracked_tools


def approach_rim(tracker, fraction, open_margin):
    """Yield one physics tick at a time along the open-jaw alignment trajectory.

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
            yield
        if not tracker.check_chassis():
            raise ValueError("Chassis moved during expert reset")
        pairs = tracker.contacts.rack.get("expert", {})
        if any(-depth > tracker.limits["maximum_rack_penetration_m"] for depth, _ in pairs.values()):
            raise ValueError("Rack penetration during expert reset")

    tracker.contacts.phase = "expert"
    duration = p["approach_s"]
    for _, q in path(approach_waypoints(p, targets), [duration, duration/2, duration/2]):
        w.command_joints(q)
        yield from advance()
    goals = targets(p["grasp_half_span_m"], p["grasp_depth_m"], p["tool_height_m"])
    alignment = list(path([goals], [p["align_s"]]))
    for _, q in alignment[:max(1, round(len(alignment) * fraction))]:
        w.command(tracked_tools(arms, q), (0., 0., 0.))
        yield from advance()
    tracker.contacts.phase = "policy"
    travel = w.body.get_dof_positions()[0, w.clamps] - w.limits[w.clamps, 0]
    if not w.chassis_parked or not np.all(np.abs(travel) <= open_margin):
        raise ValueError("Expected a parked chassis with both clamps open")
