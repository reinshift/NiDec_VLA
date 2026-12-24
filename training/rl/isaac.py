"""Per-cell grasp reward and reset logic for the Isaac Lab vector environment."""

from multiprocessing.connection import Connection
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from deployment.config import load_config
from deployment.evaluate import GraspEvaluation
from deployment.simulation import apply_action
from teleop.grasp_setup import GraspStart, docking_commands, sample_grasp_start

from .expert import approach_rim
from .reward import GraspReward, PolicyHold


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

    def _recorded_start(self):
        """Reconstruct a settled recording in this clone's world coordinates."""
        from pxr import UsdGeom

        w = self.w
        shelf = w.stage.GetPrimAtPath(self.grasp["shelf"])
        xf = UsdGeom.XformCache().GetLocalToWorldTransform(shelf)
        quat = xf.ExtractRotationQuat()
        rotation = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()])
        origin = np.asarray(xf.ExtractTranslation())
        start = GraspStart(origin, rotation, origin[1] - .025, self.record["docking_standoff_m"])
        pose, root = self.box.copy(), self.root.copy()
        for dest, name in ((pose, "initial_box_xyzw"), (root, "initial_base_xyzw")):
            dest[0] = self.record[name]
            dest[0, :3] += self.params["origin"]
        w.props[w.payload_path] = (w.payload, pose)
        w.initial_pose = root
        w.reset()
        return start

    def _dock(self):
        """Recreate the sampled placement, including on an IK fallback."""
        if self.tracker:
            self.tracker.contacts.subscription = None
        w = self.w
        settings = self.grasp
        if self.placement:
            settings = dict(settings, randomization=dict(settings["randomization"], **self.placement))
        start = (self._recorded_start() if self.record else
                 sample_grasp_start(w, settings, np.random.default_rng(self.seed), self.root, self.box))

        for _ in range(w.settle_steps):
            yield
        for mobile in docking_commands(w, self.grasp, start):
            w.command([None, None], mobile)
            for _ in range(self.hz // w.config["simulation"]["control_hz"]):
                yield
        self.tracker = GraspEvaluation(w, start, self.grasp)

    def reset(self, stage):
        """Start with open jaws and no expert actions in the policy trajectory."""
        spec = stage if isinstance(stage, dict) else {"stage": stage}
        self.record = spec.get("record")
        self.placement = spec.get("placement")
        stage = spec["stage"]
        self.seed = spec.get("seed", self.seed)
        if stage not in ("normal", "approach", "aligned"):
            raise ValueError(f"Unknown reset stage {stage}")
        yield from self._dock()
        settings = self.params.get("expert_reset")
        self.stage = stage
        if self.stage != "normal":
            fraction = 1. if self.stage == "aligned" else np.random.default_rng(
                [self.seed, 1]).uniform(*spec.get("fraction", settings["approach_fraction"]))
            try:
                yield from approach_rim(self.tracker, fraction, self.params["reward"]["clamp_open_margin_m"])
            except ValueError as error:
                print("EXPERT_RESET_FALLBACK", self.seed, error, flush=True)
                yield from self._dock()
                self.stage = "normal"

    def begin(self):
        """Measure the start after all environments have finished docking."""
        w = self.w
        self.tracker.box_start = w.payload.get_transforms()[0].copy()
        self.tracker.base_start = w.body.get_link_transforms()[0, w.chassis].copy()
        tilt = self.tracker.geometry(self.tracker.box_start)[2]
        self.reward = GraspReward(self.params["reward"], self.grasp, self.hz, w.limits[w.clamps], tilt)
        self.hold = PolicyHold(self.grasp, self.hz) if self.params["reward"].get("policy_hold") else None
        self.final = None
        if self.hold and (self.stage != "normal" or self.record):
            raise ValueError("Policy hold requires a complete, autonomous episode from normal docking")
        self.steps = 0
        self.scene_seed = self.seed
        self.first_close = None
        self.aligned = False
        self.dock_error = None
        if self.record:
            def relative(base, box):
                rot = Rotation.from_quat(base[3:]).inv()
                return rot.apply(box[:3] - base[:3]), rot * Rotation.from_quat(box[3:])
            pos, rot = relative(w.body.get_root_transforms()[0], self.tracker.box_start)
            ref, target = relative(np.array(self.record["docked_base_xyzw"]),
                                   np.array(self.record["initial_box_xyzw"]))
            self.dock_error = [float(np.linalg.norm(pos - ref) * 1000),
                               float(np.rad2deg((rot.inv() * target).magnitude()))]
        self.closest, angle = self.tool_errors(w.payload.get_transforms()[0])
        self.closest_hands_mm = self.hand_errors.tolist()
        self.contact_frames = 0
        self.blocked = False
        self.approach_contacts = set()
        self.peak_box_shift = 0.
        self.finger_contact = False
        self.deep_contact = False
        self.ticks = 0
        self.close_ticks = np.full(2, -1)
        self.half_travel = w.limits[w.clamps].mean(axis=1)
        if self.stage != "normal":
            self.reward.initial_alignment = self.reward.alignment(self.closest, angle)
        print("DOCKED", self.seed, "tilt", tilt, "brake", w.chassis_parked, "stage", self.stage,
              "error_mm", self.closest*1000, "angle_deg", angle, flush=True)
        self.seed += self.params["count"]

    def tool_errors(self, pose, tools=None):
        """Return the worse of the two pose errors in the current tote frame."""
        rotation = Rotation.from_quat(pose[3:])
        if tools is None:
            tools = self.w.body.get_link_transforms()[0, self.w.tool_indices]
        errors = rotation.inv().apply(tools[:, :3] - pose[:3]) - self.offset
        relative = (rotation * self.yaw).inv() * Rotation.from_quat(tools[:, 3:])
        angles = relative.magnitude()
        self.tool_delta_mm = errors*1000
        self.hand_errors = np.linalg.norm(errors, axis=1) * 1000.
        return float(self.hand_errors.max()/1000.), float(np.rad2deg(angles.max()))

    @property
    def active(self):
        """Only live slots may accept actions, accumulate reward or report contacts."""
        return self.reward.done is None and self.steps < self.client["max_steps"]

    def command(self, action):
        """Apply a target once at the start of the policy step."""
        self.before = self.reward.total
        self.executing = self.active
        if self.executing:
            if self.first_close is None and np.all(action[[7, 15]] < .5):
                pos, angle = self.tool_errors(self.w.payload.get_transforms()[0])
                self.first_close = [self.steps, pos * 1000, angle]
            apply_action(self.w, action, self.client["action_hz"])
            self.steps += 1

    def clear_contacts(self):
        """Start a fresh contact report for one PhysX tick."""
        c = self.tracker.contacts
        c.grips.clear()
        c.external.clear()
        c.rack.clear()

    def physics_tick(self):
        """Score one completed physics tick without advancing the common clock."""
        if not self.executing or self.reward.done:
            return
        w, tracker, reward = self.w, self.tracker, self.reward
        c = tracker.contacts
        if not tracker.check_chassis():
            return reward.fail("chassis_drift")
        pose = w.payload.get_transforms()[0]
        tools = w.body.get_link_transforms()[0, w.tool_indices]
        distance, angle = self.tool_errors(pose, tools)
        if self.first_close is None:
            self.deep_contact = False
            self.peak_box_shift = max(self.peak_box_shift, float(np.linalg.norm(pose[:3]-tracker.box_start[:3])))
            for pair, (depth, count) in c.grips.get(c.phase, {}).items():
                if count:
                    self.approach_contacts.add(pair)
                    self.finger_contact |= "/grasper_" in pair or "/dispatch_slide_" in pair
                    self.deep_contact |= depth < -.0005
            # Intended rim contact is allowed on the final approach.
            self.blocked |= bool(distance > .020 and any(
                count and depth < -.0005 for depth, count in c.grips.get(c.phase, {}).values()))
        self.aligned |= distance <= reward.cfg["align_m"] and angle <= reward.cfg["align_deg"]
        if distance < self.closest:
            self.closest = distance
            self.closest_hands_mm = self.hand_errors.tolist()
        bilateral = rim_contact(c)
        self.contact_frames += int(bilateral)
        h, clearance, tilt = tracker.geometry(pose)
        tracker.peak_lift = max(tracker.peak_lift, h)
        penetration = max((-pair[0] for pair in c.rack.get(c.phase, {}).values()), default=0.)
        external = any(pair[1] for pair in c.external.get(c.phase, {}).values())
        jaws = w.body.get_dof_positions()[0, w.clamps]
        self.ticks += 1
        self.close_ticks[(self.close_ticks < 0) & (jaws >= self.half_travel)] = self.ticks
        rim = rim_in_tools(pose, tools, self.rim_anchors)
        reward.update(distance, angle, bilateral, jaws, h, clearance, tilt, penetration, external, rim)
        if self.hold and not reward.done:
            if self.hold.tick(reward.ready, pose, rim, clearance, tilt):
                reward.finish(True)

    def targets(self):
        w = self.w
        q = w.targets[0, w.arm_dofs]
        low, high = w.limits[w.clamps].T
        jaws = (high - w.targets[0, w.clamps]) / (high - low)
        return np.r_[q[:7], jaws[0], q[7:], jaws[1]].astype(np.float32)

    def evidence(self):
        """Simulator observations for the risk detector and privileged value model."""
        distance, angle = self.tool_errors(self.w.payload.get_transforms()[0])
        scores = self.reward.scores
        return np.array([distance*1000, angle, scores["grip"] > 0, "empty_close" in scores,
                         self.tracker.peak_lift*1000, self.reward.done not in (None, "success", "grip")],
                        dtype=np.float32)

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

    def metrics(self):
        """Return compact terminal information for RLinf's episode aggregator."""
        if self.final is not None:
            return self.final
        box = self.w.payload.get_transforms()[0]
        velocity = self.w.payload.get_velocities()[0]
        hold = {}
        if self.hold:
            _, clearance, tilt = self.tracker.geometry(box)
            hold = dict(clearance_m=clearance, tilt_deg=tilt, hold_s=self.hold.duration/self.hz,
                        longest_s=self.hold.longest/self.hz, window=self.hold.stats.copy())
        return {"scores": self.reward.scores.copy(), "first_close": self.first_close,
                **({"policy_hold": hold} if self.hold else {}),
                "box_pose": box.tolist(), "box_velocity": velocity.tolist(),
                "base_pose": self.w.body.get_root_transforms()[0].tolist(),
                "displacement_mm": float(np.linalg.norm(box[:3]-self.tracker.box_start[:3])*1000),
                "finger_contact": bool(self.finger_contact), "deep_contact": bool(self.deep_contact),
                "tool_delta_mm": self.tool_delta_mm.tolist(), "approach_contacts": sorted(self.approach_contacts),
                "closest_hands_mm": self.closest_hands_mm,
                "blocked": self.blocked, "box_shift_mm": self.peak_box_shift*1000,
                "aligned": self.aligned, "dock_error": self.dock_error, "seed": self.scene_seed,
                "stage": self.stage, "closest": self.closest, "contact_frames": self.contact_frames,
                "jaws": self.jaw_metrics(),
                "peak_lift": self.tracker.peak_lift, "base_drift": self.tracker.max_base_drift,
                "reason": self.reward.done or ("timeout" if not self.active else None),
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
    """Serve one Isaac Lab scene for all slots on the private RLinf connection."""
    # Load Conda's ICU runtime before Kit selects its bundled C++ libraries.
    import sqlite3  # noqa: F401
    from isaaclab.app import AppLauncher

    with Connection(int(sys.argv[1])) as pipe:
        params = pipe.recv()
        config = load_config(params["deployment"])
        device = params["isaaclab"]["gpu"]
        launcher = AppLauncher(headless=True, enable_cameras=True, device=f"cuda:{device}", multi_gpu=False)
        try:
            from .lab import GraspEnv

            lab = GraspEnv(config, params)
            try:
                while True:
                    command = pipe.recv()
                    pipe.send(lab.collect(command))
            except (EOFError, BrokenPipeError):
                pass
            finally:
                lab.close()
        except BaseException:
            import traceback
            traceback.print_exc()
            raise
        finally:
            launcher.app.close()


if __name__ == "__main__":
    main()
