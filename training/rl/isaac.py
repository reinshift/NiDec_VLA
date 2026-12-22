"""Headless Isaac Sim task subprocess, run by the leisaac interpreter."""

from multiprocessing.connection import Connection
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from deployment.config import CAMERA_NAMES, load_config
from deployment.evaluate import GraspEvaluation
from deployment.simulation import apply_action, policy_state
from teleop.grasp_setup import dock_grasp, load_grasp_setup, sample_grasp_start
from teleop.simulation import Workcell

from .expert import approach_rim
from .reward import GraspReward


def rim_contact(contacts):
    """Require a rim collision on the fixed and moving fingers of each hand."""
    pairs = [pair for pair, (_, count) in contacts.grips.get(contacts.phase, {}).items()
             if count and "/Rim_" in pair]
    return all(any(f"/{key}_{side}_Link/" in pair for pair in pairs)
               for key in ("dispatch_slide", "grasper") for side in "LR")


def rim_in_tools(box, tools, anchors):
    """Express each box rim point in its own gripper frame.

    Args:
        box: World pose of the tote as XYZ and XYZW.
        tools: Left and right gripper poses in the same convention.
        anchors: Two fixed rim locations in the tote frame, in metres.

    Returns:
        Two local points unchanged by rigid motion of the grasped assembly.
    """
    points = Rotation.from_quat(box[3:]).apply(anchors) + box[:3]
    return Rotation.from_quat(tools[:, 3:]).inv().apply(points - tools[:, :3])


class Task:
    """Apply physical actions and compute synchronized rewards at 120 Hz."""

    def __init__(self, world, grasp, params, client):
        self.w, self.grasp, self.params, self.client = world, grasp, params, client
        self.seed = params["seed"] + params["index"]
        self.episode = params.get("episode_offset", 0) + params["index"]
        self.root = world.initial_pose.copy()
        self.box = world.props[world.payload_path][1].copy()
        self.hz = world.config["simulation"]["physics_hz"]
        if self.hz % client["action_hz"]:
            raise ValueError("Physics frequency must be a multiple of policy frequency")
        plan = grasp["planning"]
        self.offset = np.array([[s * plan["grasp_half_span_m"], plan["grasp_depth_m"], plan["tool_height_m"]]
                                for s in (-1, 1)])
        length, _, height = grasp["verification"]["box_size_m"]
        self.rim_anchors = np.array([[side * length / 2, plan["grasp_depth_m"], height] for side in (-1, 1)])
        self.yaw = Rotation.from_euler("z", 90, degrees=True)
        self.tracker = None

    def _dock(self):
        """Recreate the sampled placement, including on an IK fallback."""
        if self.tracker:
            self.tracker.contacts.subscription = None
        w = self.w
        start = sample_grasp_start(w, self.grasp, np.random.default_rng(self.seed), self.root, self.box)

        def advance(mobile):
            w.command([None, None], mobile)
            for _ in range(self.hz // w.config["simulation"]["control_hz"]):
                w.step()

        dock_grasp(w, self.grasp, start, advance)
        self.tracker = GraspEvaluation(w, start, self.grasp)

    def reset(self):
        """Start with open jaws and no expert actions in the policy trajectory."""
        self._dock()
        w = self.w
        settings = self.params.get("expert_reset")
        self.stage = "normal"
        if settings:
            schedule = settings["schedule"]
            self.stage = schedule[self.episode % len(schedule)]
        if self.stage != "normal":
            fraction = 1. if self.stage == "aligned" else np.random.default_rng(
                [self.seed, 1]).uniform(*settings["approach_fraction"])
            try:
                approach_rim(self.tracker, fraction, self.params["reward"]["clamp_open_margin_m"])
            except ValueError as error:
                print("EXPERT_RESET_FALLBACK", self.seed, error, flush=True)
                self._dock()
                self.stage = "normal"
        tilt = self.tracker.geometry(self.tracker.box_start)[2]
        self.reward = GraspReward(self.params["reward"], self.grasp, self.hz, w.limits[w.clamps], tilt)
        self.steps = 0
        self.closest, angle = self.tool_errors(w.payload.get_transforms()[0])
        self.contact_frames = 0
        self.ticks = 0
        self.close_ticks = np.full(2, -1)
        self.half_travel = w.limits[w.clamps].mean(axis=1)
        if self.stage != "normal":
            self.reward.initial_alignment = self.reward.alignment(self.closest, angle)
        print("DOCKED", self.seed, "tilt", tilt, "brake", w.chassis_parked, "stage", self.stage,
              "error_mm", self.closest*1000, "angle_deg", angle, flush=True)
        self.seed += self.params["count"]
        self.episode += self.params["count"]
        return dict(self.observe(), stage=self.stage, distance=self.closest, angle=angle)

    def tool_errors(self, pose, tools=None):
        """Return the worse of the two pose errors in the current tote frame."""
        rotation = Rotation.from_quat(pose[3:])
        if tools is None:
            tools = self.w.body.get_link_transforms()[0, self.w.tool_indices]
        errors = rotation.inv().apply(tools[:, :3] - pose[:3]) - self.offset
        angles = ((rotation * self.yaw).inv() * Rotation.from_quat(tools[:, 3:])).magnitude()
        return float(np.linalg.norm(errors, axis=1).max()), float(np.rad2deg(angles.max()))

    def observe(self):
        """Return raw images and joint state only, withholding all reward geometry."""
        images = self.w.capture()
        main, left, right = (images[k] for k in CAMERA_NAMES)
        return dict(states=policy_state(self.w.snapshot()), main_images=main, wrist_images=np.stack([left, right]))

    def physics_tick(self):
        """Isolate the contact report for this frame and evaluate actual tool poses."""
        w, tracker, reward = self.w, self.tracker, self.reward
        c = tracker.contacts
        c.grips.clear()
        c.external.clear()
        c.rack.clear()
        w.step()
        if not tracker.check_chassis():
            return reward.fail("chassis_drift")
        pose = w.payload.get_transforms()[0]
        tools = w.body.get_link_transforms()[0, w.tool_indices]
        distance, angle = self.tool_errors(pose, tools)
        self.closest = min(self.closest, distance)
        bilateral = rim_contact(c)
        self.contact_frames += int(bilateral)
        h, clearance, tilt = tracker.geometry(pose)
        tracker.peak_lift = max(tracker.peak_lift, h)
        penetration = max((-pair[0] for pair in c.rack.get(c.phase, {}).values()), default=0.)
        external = any(pair[1] for pair in c.external.get(c.phase, {}).values())
        jaws = w.body.get_dof_positions()[0, w.clamps]
        self.ticks += 1
        self.close_ticks[(self.close_ticks < 0) & (jaws >= self.half_travel)] = self.ticks
        reward.update(distance, angle, bilateral, jaws, h, clearance, tilt, penetration, external,
                      rim_in_tools(pose, tools, self.rim_anchors))

    def jaw_metrics(self):
        """Report jaw travel, contact failures and peak drift since initial grip."""
        both = bool(np.all(self.close_ticks >= 0))
        gap = abs(int(self.close_ticks[0] - self.close_ticks[1])) / self.hz if both else 0.
        return dict(both_closed_rate=float(both), close_gap_ms=1000 * gap,
                    four_finger_rate=float(self.contact_frames > 0),
                    contact_seconds=self.contact_frames / self.hz,
                    lost_contact_rate=float(self.reward.done == "lost_contact"),
                    peak_rim_drift_mm=1000 * self.reward.peak_drift,
                    stable_grip_rate=float(self.reward.scores["grip"] > 0),
                    lift_rate=float(self.reward.scores["lift"] >= self.reward.cfg["weights"]["lift"]),
                    empty_close_rate=float("empty_close" in self.reward.scores))

    def step(self, actions):
        """Execute a chunk and zero-pad the remainder after an episode ends."""
        rewards = np.zeros(len(actions), dtype=np.float32)
        terminated = np.zeros(len(actions), dtype=bool)
        truncated = np.zeros_like(terminated)
        for i, action in enumerate(actions):
            if not self.reward.done and self.steps < self.client["max_steps"]:
                before = self.reward.total
                hz = self.client["action_hz"]
                apply_action(self.w, action, hz)
                self.steps += 1
                for _ in range(self.hz // hz):
                    self.physics_tick()
                    if self.reward.done:
                        break
                if self.reward.ready and not self.reward.done:
                    self.tracker.observe(on_hold_step=self.hold_contact)
                    self.reward.finish(self.tracker.reason == "success")
                rewards[i] = self.reward.total - before
            terminated[i] = self.reward.done is not None
            truncated[i] = not terminated[i] and self.steps >= self.client["max_steps"]
        print("STEP", self.steps, "reward", self.reward.total, self.reward.scores, self.reward.done, flush=True)
        return {**self.observe(), "rewards": rewards, "terminated": terminated, "truncated": truncated,
                "scores": self.reward.scores.copy(),
                "stage": self.stage, "closest": self.closest, "contact_frames": self.contact_frames,
                "jaws": self.jaw_metrics(),
                "peak_lift": self.tracker.peak_lift, "base_drift": self.tracker.max_base_drift,
                "reason": self.reward.done or ("timeout" if truncated[-1] else None),
                "return": self.reward.total, "steps": self.steps, "success": self.reward.done == "success"}

    def hold_contact(self):
        """Check frame-local contact even during the evaluator's five-second hold."""
        if self.reward.done:
            return
        c = self.tracker.contacts
        pose = self.w.payload.get_transforms()[0]
        tools = self.w.body.get_link_transforms()[0, self.w.tool_indices]
        self.reward.contact(rim_contact(c), rim_in_tools(pose, tools, self.rim_anchors))


def main():
    """Serve only the inherited private pipe to the parent environment worker."""
    with Connection(int(sys.argv[1])) as pipe:
        params = pipe.recv()
        config = load_config(params["deployment"])
        sim = config["simulation"]
        grasp, workcell = load_grasp_setup(sim["grasp_config"], sim["rack_design"], headless=True)
        workcell["simulation"].update(active_gpu=params["gpus"][params["index"]], realtime=False)
        with Workcell(workcell) as world:
            task = Task(world, grasp, params, config["client"])
            try:
                while True:
                    actions = pipe.recv()
                    pipe.send(task.reset() if actions is None else task.step(actions))
            except (EOFError, BrokenPipeError):
                pass


if __name__ == "__main__":
    main()
