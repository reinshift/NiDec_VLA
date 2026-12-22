"""Measure closed-loop grasp success on randomized Isaac Sim placements."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from teleop.grasp_setup import Contacts, DockingError, dock_grasp, load_grasp_setup, sample_grasp_start
from teleop.simulation import Workcell

from .client import PolicyClient
from .config import DEFAULT_CONFIG, load_config
from .simulation import execute_policy


class GraspEvaluation:
    """Measure lift, rack clearance, and pose stability using simulated physics."""

    def __init__(self, world, start, settings):
        self.world = world
        self.start = start
        self.plan = settings["planning"]
        self.limits = settings["verification"]
        self.contacts = Contacts(world)
        self.contacts.phase = "policy"
        self.box_start = world.payload.get_transforms()[0].copy()
        self.base_start = world.body.get_link_transforms()[0, world.chassis].copy()
        half_length, half_depth, height = np.asarray(self.limits["box_size_m"]) * [0.5, 0.5, 1.0]
        self.corners = np.array(list(product((-half_length, half_length), (-half_depth, half_depth), (0., height))))
        self.peak_lift = 0.0
        self.max_base_drift = 0.0
        self.max_base_yaw = 0.0
        self.reason = "action budget exhausted"
        self.hold_s = 0.0

    def geometry(self, pose):
        """Return normal lift, rack-front clearance, and tilt in degrees."""
        rotation = Rotation.from_quat(pose[3:])
        points = rotation.apply(self.corners) + pose[:3]
        lift = self.start.shelf_rotation.inv().apply(pose[:3] - self.box_start[:3])[2]
        tilt = np.degrees(np.arccos(np.clip(rotation.apply([0., 0., 1.])[2], -1., 1.)))
        return float(lift), float(self.start.front - points[:, 1].max()), float(tilt)

    def relative_payload(self, pose):
        """Express the payload position in the moving gripper reference."""
        tools = self.world.body.get_link_transforms()[0, self.world.tool_indices]
        return Rotation.from_quat(tools[0, 3:]).inv().apply(pose[:3] - tools[:, :3].mean(axis=0))

    def check_chassis(self):
        """Track base motion and whether it remains within collection limits."""
        pose = self.world.body.get_link_transforms()[0, self.world.chassis]
        yaw = (Rotation.from_quat(self.base_start[3:]).inv() * Rotation.from_quat(pose[3:])).as_euler("xyz")[2]
        self.max_base_drift = max(self.max_base_drift, float(np.linalg.norm(pose[:2] - self.base_start[:2])))
        self.max_base_yaw = max(self.max_base_yaw, float(abs(np.degrees(yaw))))
        return (self.max_base_drift <= self.limits["maximum_base_drift_m"]
                and self.max_base_yaw <= self.limits["maximum_base_yaw_drift_deg"])

    def observe(self, on_hold_step=None):
        """Stop after extraction and verify five seconds on the last policy target."""
        if not self.check_chassis():
            self.reason = "chassis drift"
            return True
        pose = self.world.payload.get_transforms()[0].copy()
        lift, clearance, tilt = self.geometry(pose)
        self.peak_lift = max(lift, self.peak_lift)
        if (self.peak_lift < self.limits["minimum_lift_m"]
                or clearance < self.limits["minimum_withdrawn_clearance_m"]
                or tilt > self.limits["maximum_carry_tilt_deg"]):
            return False

        self.contacts.phase = "hold"
        relative = self.relative_payload(pose)
        rotation_inv = Rotation.from_quat(pose[3:]).inv()
        for _ in range(round(self.plan["hold_s"] / self.world.dt)):
            if on_hold_step is not None:
                self.contacts.grips.pop("hold", None)
            self.world.step()
            if on_hold_step is not None:
                on_hold_step()
            current = self.world.payload.get_transforms()[0]
            _, clearance, tilt = self.geometry(current)
            drift = np.linalg.norm(current[:3] - pose[:3])
            relative_drift = np.linalg.norm(self.relative_payload(current) - relative)
            angle = np.degrees((rotation_inv * Rotation.from_quat(current[3:])).magnitude())
            if (not self.check_chassis()
                    or clearance < self.limits["minimum_withdrawn_clearance_m"]
                    or tilt > self.limits["maximum_carry_tilt_deg"]
                    or drift > self.limits["maximum_hold_drift_m"]
                    or relative_drift > self.limits["maximum_relative_drift_m"]
                    or angle > self.limits["maximum_hold_rotation_deg"]
                    or self.contacts.external.get("hold")):
                self.reason = "unstable or obstructed hold"
                return True
            self.hold_s += self.world.dt

        grip = self.contacts.grips.get("hold", {})
        if not all(any(f"dispatch_slide_{side}_Link/" in pair for pair in grip) for side in "LR"):
            self.reason = "missing bilateral jaw contact"
        elif any(pair[0] < -self.limits["maximum_rack_penetration_m"]
                 for phase in self.contacts.rack.values() for pair in phase.values()):
            self.reason = "rack penetration"
        else:
            self.reason = "success"
        return True

    def result(self):
        """Summarize task outcome and the geometry at the end of the attempt."""
        _, clearance, tilt = self.geometry(self.world.payload.get_transforms()[0])
        return dict(success=self.reason == "success", outcome=self.reason,
                    peak_lift_normal_m=self.peak_lift, rack_clearance_m=clearance,
                    final_tilt_deg=tilt, hold_s=round(self.hold_s, 3),
                    max_base_drift_m=self.max_base_drift, max_base_yaw_deg=self.max_base_yaw)


def main():
    """Run the selected number of deterministic, randomized policy rollouts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    config = load_config(args.config)
    sim, settings = config["simulation"], config["client"]
    seed = args.seed if args.seed is not None else sim["seed"]
    grasp, workcell = load_grasp_setup(sim["grasp_config"], sim["rack_design"], headless=True)
    workcell["simulation"].update(active_gpu=sim["active_gpu"], realtime=False)
    control_stride = workcell["simulation"]["physics_hz"] // workcell["simulation"]["control_hz"]
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    with PolicyClient(settings["host"], config["server"]["port"],
                      settings["timeout_s"], settings["compress"]) as client:
        client.endpoint("ping")
        with Workcell(workcell) as world:
            root, payload = world.initial_pose.copy(), world.props[world.payload_path][1].copy()

            def advance(mobile):
                world.command([None, None], mobile)
                for _ in range(control_stride):
                    world.step()

            for episode in range(args.episodes):
                if not world.app.is_running():
                    raise RuntimeError("Isaac Sim closed before evaluation completed")
                episode_seed = seed + episode
                directory = args.output / f"episode_{episode + 1:02d}"
                directory.mkdir()
                start = sample_grasp_start(world, grasp, np.random.default_rng(episode_seed), root, payload)
                try:
                    dock_grasp(world, grasp, start, advance)
                except DockingError:
                    result = dict(success=False, outcome="docking failed")
                else:
                    tracker = GraspEvaluation(world, start, grasp)
                    try:
                        execution = execute_policy(world, client, settings, directory, tracker.observe)
                        result = {**execution, **tracker.result()}
                    finally:
                        tracker.contacts.subscription = None
                result.update(seed=episode_seed)
                results.append(result)
                successes = sum(item["success"] for item in results)
                summary = dict(rack_design=sim["rack_design"], requested=args.episodes,
                               completed=len(results), successes=successes,
                               success_rate=successes / len(results), episodes=results)
                (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                print(f"Evaluation {episode + 1}/{args.episodes}: {result['outcome']} ({successes}/{len(results)})", flush=True)


if __name__ == "__main__":
    main()
