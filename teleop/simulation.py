"""Drive the workcell articulation and sample three Isaac Sim cameras."""

from contextlib import ExitStack
import gc
import logging
from math import atan, atan2, copysign, hypot, tan
import signal
import sys

import numpy as np
from scipy.spatial.transform import Rotation


_INDEX = np.array([0], dtype=np.int32)
_CORNERS = ("L_F", "R_F", "L_B", "R_B")


def _target(prim, name):
    targets = prim.GetRelationship(name).GetTargets()
    if len(targets) != 1:
        raise ValueError(f"{prim.GetPath()} must have one target for {name}")
    return targets[0]


def _relative_pose(pose, reference):
    inverse = Rotation.from_quat(reference[3:]).inv()
    rotation = inverse * Rotation.from_quat(pose[3:])
    return np.r_[inverse.apply(pose[:3] - reference[:3]), rotation.as_quat()]


def _wheel_targets(forward, yaw, config):
    """Calculate steering angles and rolling rates for the DAM chassis.

    Args:
        forward: Forward speed at the rear axle in m/s.
        yaw: Requested yaw rate in rad/s, positive left.
        config: Chassis geometry and steering limits.

    Returns:
        Front-left, front-right, rear-left, rear-right target angle and rate
        pairs, in rad and rad/s.
    """
    length = config["wheelbase_m"]
    half_track = config["track_m"] / 2
    radius = config["wheel_radius_m"]
    if not forward:
        if not yaw:
            return np.zeros((4, 2))
        angle = atan2(length / 2, half_track)
        speed = yaw * hypot(length / 2, half_track) / radius
        return np.array([[-angle, -speed], [angle, speed], [angle, -speed], [-angle, speed]])

    turn_limit = tan(config["steering_limit_rad"])
    yaw_limit = abs(forward) * turn_limit / (length + half_track * turn_limit)
    yaw = float(np.clip(yaw, -yaw_limit, yaw_limit))
    left, right = forward - yaw * half_track, forward + yaw * half_track
    lateral = yaw * length
    return np.array([
        [atan(lateral / left), copysign(hypot(left, lateral), left) / radius],
        [atan(lateral / right), copysign(hypot(right, lateral), right) / radius],
        [0, left / radius],
        [0, right / radius],
    ])


class Workcell:
    """Own the running Isaac workcell, physical drives and camera buffers."""

    def __init__(self, config):
        """Open the stage and initialize the robot and configured camera products.

        Args:
            config: Validated YAML settings with absolute asset paths.

        Raises:
            RuntimeError: If the stage or a simulation resource cannot start.
        """
        from isaacsim import SimulationApp

        self.config = config
        settings = config["simulation"]
        self.dt = 1.0 / settings["physics_hz"]
        self.control_dt = 1.0 / settings["control_hz"]
        self.resources = ExitStack()
        interrupt = signal.getsignal(signal.SIGINT)
        try:
            self.app = SimulationApp({
                "headless": settings["headless"],
                "disable_viewport_updates": settings["headless"],
                "active_gpu": settings["active_gpu"],
                "physics_gpu": settings["active_gpu"],
                "multi_gpu": False,
                "fast_shutdown": True,
                "extra_args": ["--/app/settings/persistent=false"],
            })
            signal.signal(signal.SIGINT, interrupt)
            self.resources.push(self._close_app)
            self._load_scene()
            self._bind_robot()
            self._bind_cameras()
            self.generation = 0
            self.reset()
        except BaseException:
            self.resources.__exit__(*sys.exc_info())
            raise

    def __enter__(self):
        """Return the initialized workcell."""
        return self

    def __exit__(self, *exception):
        """Release the application and cameras when leaving the workcell."""
        return self.resources.__exit__(*exception)

    def _close_app(self, exc_type, exc, traceback):
        if exc_type is not None and not issubclass(exc_type, KeyboardInterrupt):
            from omni.kit.app import get_app

            logging.getLogger(__name__).error("Isaac workcell failed: %s", exc,
                                              exc_info=(exc_type, exc, traceback))
            get_app().post_quit(1)
        self.app.close()

    def _load_scene(self):
        from carb.settings import get_settings
        from isaacsim.core.api import SimulationContext
        from omni.usd import get_context
        from pxr import UsdGeom

        usd = get_context()
        if not usd.open_stage(self.config["scene"]["usd"]):
            raise RuntimeError(f"Cannot open {self.config['scene']['usd']}")
        self.stage = usd.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        world = self.stage.GetDefaultPrim()
        rack_design = self.config["scene"].get("rack_design")
        if rack_design is not None:
            variants = world.GetVariantSets().GetVariantSet("rackDesign")
            if rack_design not in variants.GetVariantNames():
                raise ValueError(f"Unknown rack design {rack_design!r}; choices: {variants.GetVariantNames()}")
            variants.SetVariantSelection(rack_design)
        self.robot_path = str(_target(world, "task:robot"))
        self.payload_path = str(_target(world, "task:payload"))
        self.drop_path = str(_target(world, "task:dropSlot"))
        drop_prim = self.stage.GetPrimAtPath(self.drop_path)
        if not drop_prim:
            raise ValueError(f"Missing task drop slot {self.drop_path}")
        drop_transform = UsdGeom.XformCache().GetLocalToWorldTransform(drop_prim)
        drop_quaternion = drop_transform.ExtractRotationQuat()
        self.drop_pose = [
            *map(float, drop_transform.ExtractTranslation()),
            *map(float, drop_quaternion.GetImaginary()),
            float(drop_quaternion.GetReal()),
        ]
        self.settings = get_settings()
        for name, value in self.stage.GetRootLayer().customLayerData.get("renderSettings", {}).items():
            name = name.removeprefix("rtx:").replace(":", "/")
            self.settings.set(f"/rtx/{name}", value)
        if self.config["simulation"].get("contact_reports", False):
            from pxr import PhysxSchema, UsdPhysics

            for prim in self.stage.Traverse():
                path = str(prim.GetPath())
                if (path.startswith(self.robot_path + "/") or path == self.payload_path) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
        self.context = SimulationContext(
            physics_dt=self.dt,
            rendering_dt=self.dt,
            physics_prim_path=self.config["scene"]["physics_prim"],
            set_defaults=False,
        )
        self.resources.callback(self._release_physics)
        self.context.initialize_physics()

    def _release_physics(self):
        if self.context.is_playing():
            self.context.stop()
        if hasattr(self, "view"):
            if self.view.is_valid:
                self.view.invalidate()
            self.props = {}
            self.payload = self.body = self.view = None
        type(self.context).clear_instance()
        self.context = None
        self.stage = None
        if hasattr(self, "cameras"):
            self.cameras.clear()
            self.preview = {}
        # Release native Python objects before Kit unloads their plugins.
        gc.collect()

    def _bind_robot(self, root=None):
        from omni.physics.tensors import create_simulation_view
        from pxr import Usd, UsdPhysics

        robot = self.config["robot"]
        arm_specs = [robot["arms"][side] for side in ("left", "right")]
        self.view = create_simulation_view("numpy")
        self.view.set_subspace_roots("/")
        self.body = self.view.create_articulation_view(f"{self.robot_path}/{robot['articulation_root_link']}")
        if self.body.count != 1:
            raise RuntimeError(f"Could not resolve DAM articulation under {self.robot_path}")

        self.names = list(self.body.shared_metatype.dof_names)
        links = list(self.body.shared_metatype.link_names)
        self.arm_indices = [np.array([self.names.index(n) for n in spec["joints"]]) for spec in arm_specs]
        self.arm_dofs = np.concatenate(self.arm_indices)
        self.tool_indices = [links.index(spec["tool_link"]) for spec in arm_specs]
        self.base = links.index(robot["articulation_root_link"])
        self.chassis = links.index(robot["chassis_link"])
        robot_prim = self.stage.GetPrimAtPath(self.robot_path)
        self.clamps = [
            self.names.index(_target(robot_prim, spec["clamp_relation"]).name) for spec in arm_specs
        ]
        self.lift = self.names.index(robot["lift_joint"])
        self.steer = [self.names.index(f"steering_{corner}_Joint") for corner in _CORNERS]
        self.wheels = [self.names.index(f"wheel_{corner}_Joint") for corner in _CORNERS]
        self.joint_indices = [*self.arm_indices[0], *self.arm_indices[1]]
        self.joint_indices.extend(self.names.index(name) for name in robot["head_joints"])
        self.limits = self.body.get_dof_limits()[0].copy()
        if not np.isfinite(self.limits[[*self.clamps, self.lift]]).all():
            raise RuntimeError("Clamp and lift joints require finite travel limits")
        self.initial_pose = self.body.get_root_transforms().copy()
        self.initial_positions = self.body.get_dof_positions().copy()
        for name, angle in robot["ready_positions_rad"].items():
            index = self.names.index(name)
            lower, upper = self.limits[index]
            if not lower <= angle <= upper:
                raise ValueError(f"Ready angle {angle} is outside {name} limits [{lower}, {upper}]")
            self.initial_positions[0, index] = angle

        self.props = {}
        for prim in (self.stage.Traverse() if root is None else Usd.PrimRange(root)):
            if str(prim.GetPath()).startswith(self.robot_path + "/"):
                continue
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            body = UsdPhysics.RigidBodyAPI(prim)
            if body.GetKinematicEnabledAttr().Get() or not body.GetRigidBodyEnabledAttr().Get():
                continue
            path = str(prim.GetPath())
            view = self.view.create_rigid_body_view(path)
            if view.count != 1:
                raise RuntimeError(f"Cannot resolve dynamic prop {path}")
            self.props[path] = (view, view.get_transforms().copy())
        self.payload = self.props[self.payload_path][0]

        stiffness = self.body.get_dof_stiffnesses().copy()
        damping = self.body.get_dof_dampings().copy()
        stiffness[0, self.wheels] = 0.0
        damping[0, self.wheels] = robot["chassis"]["wheel_damping"]
        for indices in self.arm_indices:
            damping[0, indices] = robot["arm_damping_nm_s_rad"]
        self.body.set_dof_stiffnesses(stiffness, _INDEX)
        self.body.set_dof_dampings(damping, _INDEX)
        self.unparked_stiffness = stiffness.copy()
        self.unparked_damping = damping.copy()
        self.chassis_parked = False
        self.arm_force_limits = self.body.get_dof_max_forces().copy()
        self.drive_force_limits = self.arm_force_limits.copy()
        self.effort = self.body.get_dof_actuation_forces().copy()
        self.velocity_targets = self.body.get_dof_velocity_targets().copy()

    @staticmethod
    def camera_paths(stage, robot_path, cameras):
        """Author the head camera and resolve both fixture cameras in one cell."""
        from pxr import Gf, UsdGeom

        paths = {}
        robot = stage.GetPrimAtPath(robot_path)
        for key, spec in cameras.items():
            width, height = spec["resolution"]
            if "relation" in spec:
                path = _target(robot, spec["relation"])
            else:
                parent = robot.GetPath().AppendChild(spec["parent_link"])
                if not stage.GetPrimAtPath(parent):
                    raise ValueError(f"Missing head camera parent {parent}")
                path = parent.AppendChild(spec["name"])
                camera = UsdGeom.Camera.Define(stage, path)
                camera.AddTranslateOp().Set(Gf.Vec3d(*spec["translation_m"]))
                camera.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
                    Gf.Quatd(*spec["quaternion_wxyz"]) * Gf.Rotation(
                        Gf.Vec3d(1, 0, 0), spec["pitch_offset_deg"]
                    ).GetQuat()
                )
                camera.CreateClippingRangeAttr(Gf.Vec2f(*spec["clipping_m"]))
                camera.CreateHorizontalApertureAttr(spec["horizontal_aperture"])
                camera.CreateVerticalApertureAttr(spec["horizontal_aperture"] * height / width)
                camera.CreateFocalLengthAttr(spec["focal_length"])
            if not UsdGeom.Camera.Get(stage, path):
                raise ValueError(f"Missing camera USD prim {path}")
            paths[key] = str(path)
        return paths

    def _bind_cameras(self):
        import omni.replicator.core as rep

        self.replicator = rep
        rep.orchestrator.set_capture_on_play(False)
        self.cameras = {}
        for key, path in self.camera_paths(self.stage, self.robot_path, self.config["cameras"]).items():
            width, height = self.config["cameras"][key]["resolution"]
            product = rep.create.render_product(str(path), (width, height))
            self.resources.callback(product.destroy)
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach(product)
            self.resources.callback(annotator.detach, product)
            self.cameras[key] = (annotator, (height, width))

        self.preview = {}
        self._pending_preview_dock = None
        settings = self.config["simulation"]
        if settings["show_cameras"] and not settings["headless"]:
            self._create_preview()

    def _create_preview(self):
        import omni.ui as ui

        window = ui.Window(
            "Robot Cameras", width=1000, height=300, flags=ui.WINDOW_FLAGS_NO_FOCUS_ON_APPEARING,
        )
        self.resources.callback(window.destroy)
        labels = {"cam_high": "头部", "cam_left_wrist": "左腕", "cam_right_wrist": "右腕"}
        with window.frame, ui.HStack(spacing=6):
            for camera in self.cameras:
                provider = ui.ByteImageProvider()
                self.preview[camera] = provider
                with ui.VStack(spacing=4):
                    ui.Label(labels[camera], height=22)
                    ui.ImageWithProvider(provider, fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)
        self._pending_preview_dock = window

    def reset(self):
        """Restore robot, prop poses and velocities, then settle at a new generation."""
        self.generation += 1
        self.frame_step = 0
        self.command_sequence = 0
        self.mobile = (0.0, 0.0, 0.0)
        if self.chassis_parked:
            self.body.set_dof_stiffnesses(self.unparked_stiffness, _INDEX)
            self.body.set_dof_dampings(self.unparked_damping, _INDEX)
            self.chassis_parked = False
        self.targets = self.initial_positions.copy()
        self.velocity_targets[0, self.wheels] = 0.0
        self.body.set_root_transforms(self.initial_pose, _INDEX)
        self.body.set_root_velocities(np.zeros((1, 6), dtype=np.float32), _INDEX)
        self.body.set_dof_positions(self.targets, _INDEX)
        self.body.set_dof_velocities(np.zeros_like(self.targets), _INDEX)
        self.body.set_dof_position_targets(self.targets, _INDEX)
        self.body.set_dof_velocity_targets(self.velocity_targets, _INDEX)
        for view, pose in self.props.values():
            view.set_transforms(pose, _INDEX)
            view.set_velocities(np.zeros((1, 6), dtype=np.float32), _INDEX)
        self.view.update_articulations_kinematic()
        for _ in range(self.config["simulation"]["settle_steps"]):
            self.step()

    def park_chassis(self, stiffness, damping):
        """Apply a mechanical parking brake at the measured wheel angles.

        Args:
            stiffness: Wheel position-drive stiffness in Nm/rad.
            damping: Wheel drive damping in Nm s/rad.
        """
        self.mobile = (0.0, 0.0, 0.0)
        self.targets[0, self.wheels] = self.body.get_dof_positions()[0, self.wheels]
        self.velocity_targets[0, self.wheels] = 0.0
        self.body.set_dof_position_targets(self.targets, _INDEX)
        self.body.set_dof_velocity_targets(self.velocity_targets, _INDEX)
        parked_stiffness = self.unparked_stiffness.copy()
        parked_damping = self.unparked_damping.copy()
        parked_stiffness[0, self.wheels] = stiffness
        parked_damping[0, self.wheels] = damping
        self.body.set_dof_stiffnesses(parked_stiffness, _INDEX)
        self.body.set_dof_dampings(parked_damping, _INDEX)
        self.chassis_parked = True

    def tools(self):
        """Return both tool-frame poses relative to DAM base as metres and XYZW."""
        poses = self.body.get_link_transforms()[0]
        return [_relative_pose(poses[index], poses[self.base]) for index in self.tool_indices]

    def toggle_clamp(self, side):
        """Toggle one linear clamp between the USD open and closed limits.

        Args:
            side: 0 for left or 1 for right.
        """
        index = self.clamps[side]
        opened, closed = self.limits[index]
        closing = self.targets[0, index] < (opened + closed) / 2
        self.targets[0, index] = closed if closing else opened

    def command_clamp_opening(self, openings):
        """Set continuous clamp targets in the same normalized units as LeRobot.

        Args:
            openings: Left and right gripper opening fractions in [0, 1].
        """
        openings = np.asarray(openings, dtype=float)
        if openings.shape != (2,) or not np.isfinite(openings).all():
            raise ValueError("Expected two finite gripper opening fractions")
        opened, closed = self.limits[self.clamps].T
        self.targets[0, self.clamps] = closed - (closed - opened) * np.clip(openings, 0., 1.)

    def hold(self, side=None):
        """Hold measured arm positions and stop chassis and lift on tracking loss.

        Args:
            side: A single arm index to hold, or None to hold the robot.
        """
        measured = self.body.get_dof_positions()[0]
        if side is not None:
            indices = self.arm_indices[side]
            self.targets[0, indices] = measured[indices]
        else:
            indices = [*self.joint_indices, self.lift, *self.steer]
            self.targets[0, indices] = measured[indices]
            self.velocity_targets[0, self.wheels] = 0.0
            self.mobile = (0.0, 0.0, 0.0)
            self.body.set_dof_velocity_targets(self.velocity_targets, _INDEX)
        self.body.set_dof_position_targets(self.targets, _INDEX)

    def command(self, tools, mobile):
        """Apply tool targets, chassis twist and lift rate for one control tick.

        Args:
            tools: Two base-relative tool poses in metres and XYZW. None for
                one arm leaves its position target in place.
            mobile: Normalized forward, yaw and lift commands in [-1, 1].
        """
        config = self.config["control"]
        self.command_sequence += 1
        self.mobile = tuple(value * config[key] for value, key in zip(mobile, (
            "max_base_speed_m_s", "max_yaw_rad_s", "max_lift_speed_m_s"
        ), strict=True))
        self._drive_arms(tools)

    def command_joints(self, positions, mobile=(0.0, 0.0, 0.0)):
        """Command both arms with a planned joint-space target in radians.

        Args:
            positions: Joint positions in left-arm, right-arm order.
            mobile: Normalized forward, yaw and lift commands.

        Raises:
            ValueError: If a target is invalid or outside the joint limits.
        """
        positions = np.asarray(positions, dtype=float).reshape(-1)
        lower, upper = self.limits[self.arm_dofs].T
        if positions.shape != lower.shape or not np.isfinite(positions).all():
            raise ValueError("Expected finite targets for all arm joints")
        if np.any(positions < lower - 1e-6) or np.any(positions > upper + 1e-6):
            raise ValueError("Planned arm target exceeds joint limits")
        self.command([None, None], mobile)
        self.targets[0, self.arm_dofs] = np.clip(positions, lower, upper)

    def _drive_arms(self, tools):
        config = self.config["control"]
        measured = self.body.get_dof_positions()[0]
        poses = self.body.get_link_transforms()[0]
        base_pose = poses[self.base]
        base_rotation = Rotation.from_quat(base_pose[3:])
        jacobians = self.body.get_jacobians()[0]
        row_offset = len(poses) - jacobians.shape[0]
        col_offset = jacobians.shape[-1] - len(measured)
        damping = config["ik_damping"] ** 2 * np.eye(6)
        speed = config["max_joint_speed_rad_s"]
        lead = config["max_joint_target_lead_rad"]
        for target, index, joints in zip(tools, self.tool_indices, self.arm_indices, strict=True):
            if target is None:
                continue
            current = poses[index]
            position_error = base_pose[:3] + base_rotation.apply(target[:3]) - current[:3]
            rotation_error = (
                base_rotation * Rotation.from_quat(target[3:]) * Rotation.from_quat(current[3:]).inv()
            ).as_rotvec()
            correction = np.r_[
                config["ik_position_gain"] * position_error,
                config["ik_rotation_gain"] * rotation_error,
            ]
            jacobian = jacobians[index - row_offset][:, joints + col_offset]
            rates = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping, correction)
            delta = np.clip(rates, -speed, speed) * self.control_dt
            lower, upper = self.limits[joints].T
            target = np.clip(self.targets[0, joints] + delta, measured[joints] - lead, measured[joints] + lead)
            self.targets[0, joints] = np.clip(target, lower, upper)

    def _support_arms(self):
        gravity = self.body.get_gravity_compensation_forces()[0]
        offset = gravity.size - len(self.names)
        limits = self.arm_force_limits[0, self.arm_dofs]
        effort = np.clip(gravity[self.arm_dofs + offset], -limits, limits)
        self.effort[0, self.arm_dofs] = effort
        # Keep gravity feedforward and the drive within the USD force limit.
        self.drive_force_limits[0, self.arm_dofs] = limits - np.abs(effort)
        self.body.set_dof_actuation_forces(self.effort, _INDEX)
        self.body.set_dof_max_forces(self.drive_force_limits, _INDEX)

    def _drive_mobile(self):
        chassis = self.config["robot"]["chassis"]
        vx, yaw, lift = self.mobile
        goal = _wheel_targets(vx, yaw, chassis)
        steer = self.body.get_dof_positions()[0, self.steer]
        lead = chassis["steering_lead_rad"]
        steer_step = chassis["steering_rate_rad_s"] * self.dt
        targets = self.targets[0, self.steer]
        targets += np.clip(goal[:, 0] - targets, -steer_step, steer_step)
        self.targets[0, self.steer] = np.clip(targets, steer - lead, steer + lead)
        error = np.max(np.abs(goal[:, 0] - steer))
        slow, stop = chassis["steering_slow_rad"], chassis["steering_stop_rad"]
        speed_scale = np.clip((stop - error) / (stop - slow), 0, 1)
        wheel_step = chassis["wheel_acceleration_m_s2"] / chassis["wheel_radius_m"] * self.dt
        rates = self.velocity_targets[0, self.wheels]
        if vx or yaw:
            rates += np.clip(speed_scale * goal[:, 1] - rates, -wheel_step, wheel_step)
        else:
            rates.fill(0)
        self.velocity_targets[0, self.wheels] = rates
        minimum, maximum = self.limits[self.lift]
        lift_delta = lift * self.dt * self.config["robot"]["lift_direction"]
        old_lift = float(self.targets[0, self.lift])
        self.targets[0, self.lift] = np.clip(old_lift + lift_delta, minimum, maximum)
        self.lift_velocity = float(self.targets[0, self.lift] - old_lift) / self.dt
        self.body.set_dof_position_targets(self.targets, _INDEX)
        self.body.set_dof_velocity_targets(self.velocity_targets, _INDEX)

    def step(self):
        """Advance exactly one configured physics tick."""
        self._drive_mobile()
        self._support_arms()
        before = self.context.current_time_step_index
        self.context.step(render=False, update_fabric=True)
        if self.context.current_time_step_index != before + 1:
            raise RuntimeError("Isaac did not advance one physics step. Keep the timeline playing.")
        self.frame_step += 1

    def capture(self):
        """Render the enabled RGB cameras with physics held at the same step.

        Returns:
            Camera keys mapped to contiguous H×W×3 uint8 RGB arrays.

        Raises:
            RuntimeError: If a camera fails or rendering advances physics.
        """
        setting = "/app/player/playSimulations"
        playing = self.settings.get_as_bool(setting)
        self.settings.set_bool(setting, False)
        before = self.context.current_time_step_index
        try:
            self.replicator.orchestrator.step(
                rt_subframes=self.config["simulation"]["render_subframes"],
                pause_timeline=False, delta_time=0.0,
            )
        finally:
            self.settings.set_bool(setting, playing)
        if self.context.current_time_step_index != before:
            raise RuntimeError("Camera render advanced physics during a synchronized capture")

        window = self._pending_preview_dock
        if window is not None and window.visible and window.frame.computed_height > 0:
            import omni.ui as ui

            # Wait for the first UI layout, then let the operator move the panel freely.
            viewport = ui.Workspace.get_window("Viewport")
            if viewport is not None and viewport.docked:
                if not window.docked:
                    window.dock_in(viewport, ui.DockPosition.BOTTOM, 0.34)
                self._pending_preview_dock = None

        images = {}
        for key, (annotator, shape) in self.cameras.items():
            pixels = np.asarray(annotator.get_data())
            if pixels.dtype != np.uint8 or pixels.shape not in ((*shape, 3), (*shape, 4)):
                raise RuntimeError(f"{key} did not produce RGB at {shape}: got {pixels.shape}")
            images[key] = np.ascontiguousarray(pixels[:, :, :3])
            if key in self.preview:
                rgba = np.full((*shape, 4), 255, dtype=np.uint8)
                rgba[:, :, :3] = images[key]
                self.preview[key].set_data_array(rgba.ravel(), [shape[1], shape[0]])
        return images

    def snapshot(self):
        """Read measured state and applied targets at the current physics step.

        Returns:
            Joint and clamp positions, chassis motion, lift and payload data.
            Rotations use XYZW, joint angles radians, and distances metres.
        """
        poses = self.body.get_link_transforms()[0]
        velocities = self.body.get_link_velocities()[0]
        chassis_pose = poses[self.chassis].copy()
        chassis_velocity = velocities[self.chassis]
        forward = Rotation.from_quat(chassis_pose[3:]).inv().apply(chassis_velocity[:3])[0]
        state = self.body.get_dof_positions()[0]
        return {
            "generation": self.generation,
            "step": self.frame_step,
            "simulation_ns": round(self.frame_step * self.dt * 1e9),
            "command_sequence": self.command_sequence,
            "joint_names": [self.names[index] for index in self.joint_indices],
            "joints": state[self.joint_indices].astype(float),
            "joint_targets": self.targets[0, self.joint_indices].astype(float),
            "clamp_names": [self.names[i] for i in self.clamps],
            "clamps": state[self.clamps].astype(float),
            "clamp_targets": self.targets[0, self.clamps].astype(float),
            "clamp_limits": self.limits[self.clamps].astype(float),
            "chassis_pose": chassis_pose,
            "chassis_twist": (forward, chassis_velocity[5]),
            "chassis_command": self.mobile[:2],
            "lift": float(state[self.lift]),
            "lift_target": float(self.targets[0, self.lift]),
            "lift_velocity_command": self.lift_velocity,
            "tools": [_relative_pose(poses[index], poses[self.base]) for index in self.tool_indices],
            "payload_path": self.payload_path,
            "payload_pose": self.payload.get_transforms()[0].copy(),
            "drop_path": self.drop_path,
            "drop_pose": self.drop_pose,
        }

    def close(self):
        """Destroy camera products and close Isaac Sim."""
        self.resources.close()
