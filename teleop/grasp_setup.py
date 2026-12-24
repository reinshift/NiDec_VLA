"""Shared randomized shelf setup and docking for grasp tasks."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .__main__ import load_config


class DockingError(RuntimeError):
    """The chassis could not reach the configured pickup waypoint."""


@dataclass
class GraspStart:
    """Geometry and docking distance for the sampled pickup task."""

    shelf_origin: np.ndarray
    shelf_rotation: Rotation
    front: float
    docking_standoff: float


def load_grasp_setup(path, rack_design, headless):
    """Resolve the same rack variant and initial lift used during collection.

    Args:
        path: Auto-grasp configuration file.
        rack_design: Optional override of the configured rack variant.
        headless: Whether to launch Isaac Sim without the GUI.

    Returns:
        Grasp settings and workcell configuration.
    """
    path = Path(path).resolve()
    settings = yaml.safe_load(path.read_text())
    if rack_design is not None:
        settings["rack_design"] = rack_design
    rack = settings["rack_design"]
    settings["randomization"].update(settings.get("rack_randomization_overrides", {}).get(rack, {}))
    settings["planning"].update(settings.get("rack_planning_overrides", {}).get(rack, {}))
    settings["shelf"] = settings.get("rack_shelf_overrides", {}).get(rack, settings["shelf"])
    config = load_config(path.parent / settings["teleop_config"])
    config["simulation"].update(headless=headless, settle_steps=120, contact_reports=True)
    config["scene"]["rack_design"] = rack
    config["robot"]["ready_positions_rad"]["lift_Joint"] = settings["randomization"]["ready_lift_m"]
    return settings, config


def sample_grasp_start(world, settings, rng, root_pose, payload_pose):
    """Randomize the payload and nearby chassis start, then settle physics.

    Args:
        world: Running workcell.
        settings: Resolved auto-grasp configuration.
        rng: NumPy random generator.
        root_pose: Original robot root pose.
        payload_pose: Original payload pose.

    Returns:
        Geometry and docking distance of the sampled task.
    """
    from pxr import UsdGeom

    sample = settings["randomization"]
    shelf = world.stage.GetPrimAtPath(settings["shelf"])
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(shelf)
    quat = transform.ExtractRotationQuat()
    rotation = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()])
    origin = np.array(transform.ExtractTranslation())
    slot = float(rng.choice(sample["slot_centers_m"]))
    local = [slot + rng.uniform(-sample["box_x_jitter_m"], sample["box_x_jitter_m"]),
             rng.uniform(*sample["box_depth_range_m"]), sample["box_clearance_m"]]
    pose = payload_pose.copy()
    pose[0] = np.r_[origin + rotation.apply(local), rotation.as_quat()]
    world.props[world.payload_path] = (world.payload, pose)

    front = origin[1] - .025
    docking_range = sample.get("docking_standoff_range_m")
    standoff = float(rng.uniform(*docking_range)) if docking_range is not None else float(sample["docking_standoff_m"])
    root = root_pose.copy()
    root[0, :3] = [pose[0, 0] + rng.uniform(-sample["base_x_jitter_m"], sample["base_x_jitter_m"]),
                   front - rng.uniform(*sample["base_standoff_range_m"]), root_pose[0, 2] - sample["ready_lift_m"]]
    yaw = 90 + rng.uniform(-sample["base_yaw_jitter_deg"], sample["base_yaw_jitter_deg"])
    root[0, 3:] = Rotation.from_euler("z", yaw, degrees=True).as_quat()
    world.initial_pose = root
    world.reset()
    return GraspStart(origin, rotation, front, standoff)


def dock_grasp(world, settings, start, advance):
    """Drive to the pickup waypoint and park the chassis before manipulation.

    Args:
        world: Running workcell.
        settings: Resolved auto-grasp configuration.
        start: Geometry returned by sample_grasp_start.
        advance: Callable that advances one control tick with normalized chassis commands.
    """
    for mobile in docking_commands(world, settings, start):
        advance(mobile)


def docking_commands(world, settings, start):
    """Yield one control command per tick so parallel workcells can dock together."""
    plan = settings["planning"]
    hz = world.config["simulation"]["control_hz"]
    max_speed = world.config["control"]["max_base_speed_m_s"]
    target_y = start.front - start.docking_standoff
    for _ in range(12 * hz):
        error = target_y - world.body.get_root_transforms()[0, 1]
        if abs(error) < .008:
            break
        speed = np.clip(2.0 * error, -plan["base_speed_m_s"], plan["base_speed_m_s"])
        yield (float(speed / max_speed), 0., 0.)
    else:
        raise DockingError("Chassis did not reach the docking waypoint")
    for _ in range(round(.4 * hz)):
        yield (0., 0., 0.)
    world.park_chassis(plan["parking_wheel_stiffness_nm_rad"], plan["parking_wheel_damping_nm_s_rad"])
    for _ in range(round(plan["parking_settle_s"] * hz)):
        yield (0., 0., 0.)


class Contacts:
    """Collect PhysX contacts relevant to shelf clearance and payload support."""

    def __init__(self, world):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools

        self.world = world
        self.convert_path = PhysicsSchemaTools.intToSdfPath
        self.phase = "reset"
        self.rack = {}
        self.external = {}
        self.grips = {}
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self.callback)

    def callback(self, headers, data):
        """Track maximum penetration and number of points by phase and collider."""
        for header in headers:
            paths = [str(self.convert_path(getattr(header, key))) for key in
                     ("actor0", "actor1", "collider0", "collider1")]
            robot = any(p.startswith(self.world.robot_path + "/") for p in paths)
            payload = any(p == self.world.payload_path or p.startswith(self.world.payload_path + "/") for p in paths)
            if robot and any("/Rack/" in p for p in paths):
                table = self.rack
            elif robot and payload:
                table = self.grips
            elif payload and not robot:
                table = self.external
            else:
                continue
            key = " <> ".join(sorted(paths[2:]))
            pair = table.setdefault(self.phase, {}).setdefault(key, [0., 0])
            for i in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                pair[0] = min(pair[0], float(data[i].separation))
                pair[1] += 1
