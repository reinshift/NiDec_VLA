"""Isaac Lab task for synchronized, camera-based DAM grasp rollouts.

Import this module only after AppLauncher has started Kit in leisaac.
"""

from contextlib import contextmanager, ExitStack
from itertools import zip_longest

import carb
import numpy as np
import torch
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sim import PhysxCfg, RenderCfg, SimulationCfg

from deployment.config import ACTION_DIM, CAMERA_NAMES
from deployment.simulation import policy_state
from teleop.grasp_setup import load_grasp_setup
from teleop.simulation import Workcell, _target

from .isaac import Task


def recording_render_cfg():
    """Match the headless Workcell's RTX lighting without changing Lab's Fabric transforms."""
    # The USD already contains a dome and rack lights. Lab's balanced preset
    # otherwise adds a second ambient term and removes wrist contact shadows.
    return RenderCfg(
        rendering_mode="balanced",
        enable_translucency=True,
        enable_reflections=True,
        enable_global_illumination=True,
        enable_ambient_occlusion=True,
        dlss_mode=0,
        samples_per_pixel=2,
        carb_settings={"/rtx/sceneDb/ambientLightIntensity": 0.0},
    )


class LabCell(Workcell):
    """Bind the existing DAM controller to one clone of the shared Lab scene."""

    def __init__(self, config, sim, root):
        self.config = config
        self.stage = root.GetStage()
        self.context = sim
        self.robot_path = str(_target(root, "task:robot"))
        self.payload_path = str(_target(root, "task:payload"))
        self.drop_path = str(_target(root, "task:dropSlot"))
        self.drop_pose = None
        self.dt = sim.get_physics_dt()
        self.control_dt = 1. / config["simulation"]["control_hz"]
        self.generation = 0
        self._bind_robot(root)

    def drive(self):
        """Submit local controls before the shared physics step."""
        self._drive_mobile()
        self._support_arms()
        self.frame_step += 1

    def step(self):
        """Advance the terminal hold, with other active cells isolated by GraspEnv."""
        self.drive()
        self.context.step(render=False)

    @contextmanager
    def preserve_state(self):
        """Keep a neighbor's verification ticks out of this cell's policy trajectory."""
        restore = self.snapshot_restore()
        try:
            yield
        finally:
            restore()

    def snapshot_restore(self):
        """Return a reusable copy of the cell's dynamic state before contact."""
        idx = np.array([0], dtype=np.int32)
        body = self.body
        pose, velocity = body.get_root_transforms().copy(), body.get_root_velocities().copy()
        q, qd = body.get_dof_positions().copy(), body.get_dof_velocities().copy()
        props = [(v, v.get_transforms().copy(), v.get_velocities().copy()) for v, _ in self.props.values()]
        targets = self.targets.copy(), self.velocity_targets.copy()
        control = self.frame_step, self.command_sequence, self.mobile, self.lift_velocity
        def restore():
            self.targets[:], self.velocity_targets[:] = targets
            self.frame_step, self.command_sequence, self.mobile, self.lift_velocity = control
            body.set_dof_position_targets(self.targets, idx)
            body.set_dof_velocity_targets(self.velocity_targets, idx)
            body.set_root_transforms(pose, idx)
            body.set_root_velocities(velocity, idx)
            body.set_dof_positions(q, idx)
            body.set_dof_velocities(qd, idx)
            for v, transform, speed in props:
                v.set_transforms(transform, idx)
                v.set_velocities(speed, idx)
            self.view.update_articulations_kinematic()

        return restore


class GraspEnv(DirectRLEnv):
    """One PhysX stage with independent robots and three tiled camera streams."""

    def __init__(self, config, params):
        """Build the headless batch and bind per-slot reset and reward state.

        Args:
            config: Resolved deployment settings for the action and camera contract.
            params: Worker settings including the branch layout and seed offsets.
        """
        sim, client = config["simulation"], config["client"]
        self.grasp, self.workcell = load_grasp_setup(sim["grasp_config"], sim["rack_design"], headless=True)
        self.params = params
        settings = self.workcell["simulation"]
        settle = settings["settle_steps"]
        settings.update(realtime=False, settle_steps=0)
        hz = settings["physics_hz"]
        stride = hz // client["action_hz"]
        self.chunk = client["execute_steps"]
        # Match the workcell USD: CPU PhysX with CCD, RTX on the selected GPU.
        cfg = DirectRLEnvCfg(
            seed=params["seed"], decimation=stride, episode_length_s=client["max_steps"] / client["action_hz"],
            action_space=ACTION_DIM, observation_space=ACTION_DIM, num_rerenders_on_reset=0,
            scene=InteractiveSceneCfg(num_envs=params["num_envs"], env_spacing=params["isaaclab"]["spacing_m"],
                                      replicate_physics=False),
            sim=SimulationCfg(device="cpu", dt=1. / hz, render_interval=stride * self.chunk,
                              physx=PhysxCfg(enable_ccd=True), render=recording_render_cfg()),
        )
        super().__init__(cfg)
        self.tasks = []
        for i, path in enumerate(self.scene.env_prim_paths):
            root = self.scene.stage.GetPrimAtPath(path + "/Cell")
            world = LabCell(self.workcell, self.sim, root)
            world.settle_steps = settle
            grasp = dict(self.grasp, shelf=self.grasp["shelf"].replace("/World", path + "/Cell", 1))
            index = params["start_index"] + i // params["isaaclab"]["branches_per_start"]
            self.tasks.append(Task(world, grasp, dict(params, index=index, origin=self.scene.env_origins[i].cpu().numpy()), client))
        self.starts = None

    def _setup_scene(self):
        """Reference the existing USD in every cell and register tiled RGB sensors."""
        stage = self.scene.stage
        scene = self.workcell["scene"]
        # Lab disables PhysX contact events by default. This task needs the
        # collider names and separation of each contact, not only net forces.
        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
        renders = Sdf.Layer.FindOrOpen(scene["usd"]).customLayerData["renderSettings"]
        for name, value in renders.items():
            key = name.removeprefix("rtx:").replace(":", "/")
            carb.settings.get_settings().set("/rtx/" + key, value)
        # With replicate_physics=False Lab has already spaced the environment roots.
        for i, path in enumerate(self.scene.env_prim_paths):
            root = stage.DefinePrim(path + "/Cell", "Xform")
            root.GetReferences().AddReference(scene["usd"])
            root.GetChild("PhysicsScene").SetActive(False)
            variants = root.GetVariantSet("rackDesign")
            if scene["rack_design"] not in variants.GetVariantNames():
                raise ValueError(f"Unknown rack {scene['rack_design']}")
            variants.SetVariantSelection(scene["rack_design"])
            if i:
                stage.GetPrimAtPath(path + "/Cell/Lights/Ambient").SetActive(False)
            robot = str(_target(root, "task:robot"))
            payload = stage.GetPrimAtPath(_target(root, "task:payload"))
            PhysxSchema.PhysxContactReportAPI.Apply(payload).CreateThresholdAttr(0.)
            for prim in Usd.PrimRange(stage.GetPrimAtPath(robot)):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            cameras = Workcell.camera_paths(stage, robot, self.workcell["cameras"])
            for camera in cameras.values():
                # Author Lab's canonical transform ops in the session, including
                # for wrist cameras that inherit their pose from CameraFrame.
                xf = UsdGeom.Xformable(stage.GetPrimAtPath(camera))
                if not xf.GetOrderedXformOps():
                    xf.AddTranslateOp().Set(Gf.Vec3d(0.))
                    xf.AddOrientOp().Set(Gf.Quatf(1.))
                xf.AddScaleOp().Set(Gf.Vec3f(1.))
        self.scene.filter_collisions()
        for name, camera in cameras.items():
            width, height = self.workcell["cameras"][name]["resolution"]
            self.scene.sensors[name] = TiledCamera(TiledCameraCfg(
                prim_path=camera.replace(path + "/", self.scene.env_regex_ns + "/", 1),
                spawn=None, data_types=["rgb"], width=width, height=height, update_latest_camera_pose=False))

    def _reset_idx(self, env_ids):
        """RLinf explicitly resets complete batches and masks early terminations."""
        if self.starts is None:
            return
        super()._reset_idx(env_ids)
        motions = [task.reset(stage) for task, stage in zip(self.tasks, self.starts, strict=True)]
        for _ in zip_longest(*motions):
            for task in self.tasks:
                task.w.drive()
            self.sim.step(render=False)
        for task in self.tasks:
            task.begin()
        self._sim_step_counter = 0
        self.sim.forward()
        for _ in range(2):
            self.sim.render()
        self.scene.update(dt=self.physics_dt)

    def _pre_physics_step(self, actions):
        self.tick = 0
        for task, action in zip(self.tasks, actions.cpu().numpy(), strict=True):
            task.command(action)

    def _apply_action(self):
        # Score each preceding substep before clearing its PhysX contact reports.
        for task in self.tasks:
            if self.tick:
                task.physics_tick()
            task.clear_contacts()
            task.w.drive()
        self.tick += 1

    def _get_dones(self):
        for task in self.tasks:
            task.physics_tick()
        for task in self.tasks:
            if task.executing and not task.hold and task.reward.ready and not task.reward.done:
                with ExitStack() as stack:
                    for other in self.tasks:
                        if other is not task and other.reward.done is None:
                            stack.callback(other.clear_contacts)
                            stack.enter_context(other.w.preserve_state())
                    task.tracker.observe(on_hold_step=task.hold_contact)
                    task.reward.finish(task.tracker.reason == "success")
        for index, task in enumerate(self.tasks):
            if task.executing and not task.active:
                if task.hold:
                    task.final = task.metrics()
                print("EPISODE", index, task.stage, task.steps, task.reward.done or "timeout",
                      "contact_ticks", task.contact_frames, "scores", task.reward.scores, flush=True)
        return (torch.tensor([t.reward.done is not None for t in self.tasks]),
                torch.tensor([not t.active and t.reward.done is None for t in self.tasks]))

    def _get_rewards(self):
        return torch.tensor([t.reward.total - t.before for t in self.tasks], dtype=torch.float32)

    def _get_observations(self):
        return {"policy": torch.from_numpy(np.stack([policy_state(t.w.snapshot()) for t in self.tasks]))}

    def _preview_frame(self):
        """Record synchronized RGB and measured errors without advancing physics."""
        import cv2

        rgb = torch.cat([self.scene.sensors[key].data.output["rgb"] for key in CAMERA_NAMES], dim=2)
        frames = []
        for image, task in zip(rgb.cpu().numpy(), self.tasks, strict=True):
            ok, jpg = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
            if not ok:
                raise RuntimeError("Could not encode Lab preview")
            frames.append((task.steps, task.hand_errors.tolist(), jpg.tobytes()))
        return frames

    def collect(self, command):
        """Reset the batch or apply one action chunk with optional preview frames."""
        preview = command.get("preview_stride") if isinstance(command, dict) else None
        if preview and (preview < 1 or self.chunk % preview):
            raise ValueError("Preview stride must divide the executed action chunk")
        if isinstance(command, list):
            self.starts = command
            obs, _ = self.reset()
            self.starts = None
            results = {}
        else:
            if isinstance(command, dict):
                command = command["actions"]
            if command.shape != (self.num_envs, self.chunk, ACTION_DIM):
                raise ValueError(f"Invalid Lab action chunk {command.shape}")
            frames, targets, video = [], [], []
            for action in torch.from_numpy(command).unbind(1):
                obs, rewards, done, timeout, _ = self.step(action)
                targets.append(np.stack([task.targets() for task in self.tasks]))
                frames.append((rewards, done.clone(), timeout.clone()))
                if preview and len(frames) % preview == 0:
                    if len(frames) < self.chunk:
                        self.sim.render()
                    video.append(self._preview_frame())
            results = {key: torch.stack(list(values), dim=1).numpy() for key, values in
                       zip(("rewards", "terminated", "truncated"), zip(*frames, strict=True), strict=True)}
            results["targets"] = np.stack(targets, axis=1)
            if preview:
                results["preview"] = video
        head, left, right = (self.scene.sensors[key].data.output["rgb"] for key in CAMERA_NAMES)
        return dict(evidence=np.stack([t.evidence() for t in self.tasks]), states=obs["policy"].numpy(),
                    hand_errors=np.stack([t.hand_errors for t in self.tasks]), main_images=head.cpu().numpy(),
                    wrist_images=torch.stack([left, right], dim=1).cpu().numpy(),
                    rows=[task.metrics() for task in self.tasks], **results)

    def close(self):
        """Release callbacks and tensor views before shutting down the Kit process."""
        for task in getattr(self, "tasks", []):
            if task.tracker:
                task.tracker.contacts.subscription = None
            task.w.props.clear()
            task.w.body = task.w.payload = task.w.view = None
        super().close()
