"""Execute FluxVLA action chunks in the existing Isaac Sim workcell."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from .client import PolicyClient
from .config import DEFAULT_CONFIG, POLICY_CHANNELS, load_config


def policy_state(snapshot):
    """Convert the measured workcell joints and linear clamps to training order.

    Args:
        snapshot: Synchronized workcell state returned by Workcell.snapshot.

    Returns:
        The 16-dimensional state, including normalized gripper opening.
    """
    joints = dict(zip(snapshot["joint_names"], snapshot["joints"], strict=True))
    opened, closed = np.asarray(snapshot["clamp_limits"]).T
    opening = np.clip((closed - snapshot["clamps"]) / (closed - opened), 0., 1.)
    joints.update(zip(("left_gripper", "right_gripper"), opening, strict=True))
    return np.asarray([joints[name] for name in POLICY_CHANNELS], dtype=np.float32)


def apply_action(world, action, action_hz):
    """Execute a model target using the existing joint and clamp drives.

    Args:
        world: Running workcell with parked chassis.
        action: Absolute angles and gripper openings in training channel order.
        action_hz: Frequency of the recorded policy actions.
    """
    arms = np.r_[action[:7], action[8:15]]
    previous = world.targets[0, world.arm_dofs]
    max_delta = world.config["control"]["max_joint_speed_rad_s"] / action_hz
    lower, upper = world.limits[world.arm_dofs].T
    targets = np.clip(np.clip(arms, previous - max_delta, previous + max_delta), lower, upper)
    world.command_joints(targets)
    world.command_clamp_opening(action[[7, 15]])


def execute_policy(world, client, settings, output_dir, on_step=None):
    """Run receding-horizon manipulation on a docked robot.

    Args:
        world: Initialized workcell, docked at the pickup position.
        client: Connected native FluxVLA protocol client.
        settings: Policy action frequency, execution horizon and instruction.
        output_dir: Directory for the trajectory summary.
        on_step: Optional callback after each action. Return True to stop.

    Returns:
        Summary of the completed closed-loop execution.
    """
    action_hz = settings["action_hz"]
    physics_hz = world.config["simulation"]["physics_hz"]
    if physics_hz % action_hz:
        raise ValueError("Policy action frequency must divide the workcell physics frequency")
    if not world.chassis_parked:
        raise RuntimeError("Park the chassis before executing the manipulation policy")
    stride = physics_hz // action_hz
    start = world.snapshot()
    steps = 0
    requests = 0
    finished = False
    peak_z = float(start["payload_pose"][2])
    infer_times = []
    client.endpoint("reset")
    try:
        while not finished and steps < settings["max_steps"] and world.app.is_running():
            images = world.capture()
            actions, infer_time = client.predict(policy_state(world.snapshot()), images, settings["instruction"])
            requests += 1
            infer_times.append(infer_time)
            horizon = min(len(actions), settings["execute_steps"], settings["max_steps"] - steps)
            deadline = monotonic()
            for action in actions[:horizon]:
                if not world.app.is_running():
                    break
                apply_action(world, action, action_hz)
                for _ in range(stride):
                    world.step()
                steps += 1
                peak_z = max(peak_z, float(world.payload.get_transforms()[0, 2]))
                if on_step is not None and on_step():
                    finished = True
                    break
                if world.config["simulation"]["realtime"]:
                    deadline += 1 / action_hz
                    sleep(max(0, deadline - monotonic()))
            print(f"Policy step {steps}/{settings['max_steps']}, inference {infer_time:.3f}s", flush=True)
    finally:
        world.hold()
    final = world.snapshot()
    result = dict(instruction=settings["instruction"], action_steps=steps, requests=requests,
                  mean_inference_s=float(np.mean(infer_times)) if infer_times else None,
                  initial_payload_pose=start["payload_pose"].tolist(), final_payload_pose=final["payload_pose"].tolist(),
                  peak_payload_rise_m=peak_z - float(start["payload_pose"][2]),
                  chassis_drift_m=float(np.linalg.norm(final["chassis_pose"][:2] - start["chassis_pose"][:2])))
    (output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    """Dock the workcell and execute one closed-loop grasp task."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--instruction")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--check", action="store_true", help="Check policy server connectivity without launching Isaac Sim")
    args = parser.parse_args()
    config = load_config(args.config)
    sim, settings = config["simulation"], config["client"]
    if args.instruction is not None:
        if not args.instruction.strip():
            parser.error("Provide a nonempty instruction")
        settings["instruction"] = args.instruction
    with PolicyClient(settings["host"], config["server"]["port"], settings["timeout_s"], settings["compress"]) as client:
        print(client.endpoint("ping"), flush=True)
        if args.check:
            return

        from teleop.grasp_setup import dock_grasp, load_grasp_setup, sample_grasp_start
        from teleop.simulation import Workcell

        grasp, workcell = load_grasp_setup(sim["grasp_config"], sim["rack_design"],
                                            headless=sim["headless"] or args.headless)
        workcell["simulation"]["active_gpu"] = sim["active_gpu"]
        output_dir = Path(sim["output_dir"]) / datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir.mkdir(parents=True, exist_ok=False)
        rng = np.random.default_rng(args.seed if args.seed is not None else sim["seed"])
        with Workcell(workcell) as world:
            start = sample_grasp_start(world, grasp, rng, world.initial_pose.copy(),
                                       world.props[world.payload_path][1].copy())
            control_stride = workcell["simulation"]["physics_hz"] // workcell["simulation"]["control_hz"]

            def advance(mobile):
                world.command([None, None], mobile)
                for _ in range(control_stride):
                    world.step()

            dock_grasp(world, grasp, start, advance)
            result = execute_policy(world, client, settings, output_dir)
            print(json.dumps(result, indent=2), flush=True)
            print(f"Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
