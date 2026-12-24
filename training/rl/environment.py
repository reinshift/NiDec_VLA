"""RLinf vector environment bridge to one batched Isaac Lab task."""

from multiprocessing import Pipe
import os
from pathlib import Path
import subprocess

import torch
from omegaconf import OmegaConf

from deployment.config import ROOT


class ToteEnv:
    """Run one leisaac interpreter for the entire batch, keeping Ray on Python 3.10."""

    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        self.cfg = cfg
        self.num_envs = num_envs
        if cfg.auto_reset or cfg.ignore_terminations:
            raise ValueError("ToteEnv uses episodic resets and masked terminal actions")
        params = OmegaConf.to_container(cfg.init_params, resolve=True)
        self.branches = params["isaaclab"]["branches_per_start"]
        if self.branches < 1 or num_envs < 1 or num_envs % self.branches:
            raise ValueError("Each Lab worker needs whole groups of branches")
        groups = num_envs // self.branches
        index = seed_offset * groups
        self.episode = params.get("episode_offset", 0) + index
        self.stride = groups * total_num_processes
        self.set_reset_cycle(["normal"])
        self.pipe, child = Pipe()
        env = {k: v for k, v in os.environ.items() if not k.startswith(
            ("RAY_", "RLINF_", "PYTHON", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES", "NCCL_"))}
        env["PYTHONNOUSERSITE"] = "1"
        self.log = Path(params["output"]) / f"isaaclab-{seed_offset}.log"
        with child, self.log.open("w") as stream:
            self.process = subprocess.Popen(
                [params["isaac_python"], "-u", "-m", "training.rl.isaac", str(child.fileno())],
                cwd=ROOT, env=env, pass_fds=(child.fileno(),), stdout=stream, stderr=subprocess.STDOUT)
        self.pipe.send(dict(params, num_envs=num_envs, start_index=index, count=self.stride))
        self.is_start = True

    def _exchange(self, command):
        try:
            self.pipe.send(command)
            if not self.pipe.poll(240):
                raise TimeoutError(f"Isaac Lab stalled, see {self.log}")
            batch = self.pipe.recv()
        except (EOFError, ConnectionError) as exc:
            raise RuntimeError(f"Isaac Lab exited with {self.process.poll()}, see {self.log}") from exc
        obs = {key: torch.from_numpy(batch[key]) for key in ("states", "main_images", "wrist_images")}
        obs["task_descriptions"] = [self.cfg.init_params.instruction] * self.num_envs
        return obs, batch

    def set_reset_cycle(self, cycle):
        """Change future starts without disturbing seed order or active episodes."""
        self.cycle = tuple(cycle)

    def reset(self):
        """Dock and return a synchronized observation for every slot."""
        starts = [self.cycle[(self.episode + i // self.branches) % len(self.cycle)] for i in range(self.num_envs)]
        obs, _ = self._exchange(starts)
        self.episode += self.stride
        return obs, {}

    def chunk_step(self, chunk_actions):
        """Return per-action rewards and the observation at the chunk boundary."""
        obs, batch = self._exchange(chunk_actions.detach().cpu().numpy())
        rows = batch["rows"]
        rewards, terminated, truncated = [
            torch.from_numpy(batch[key])
            for key in ("rewards", "terminated", "truncated")]
        episode = {key: torch.tensor([row[key] for row in rows], dtype=torch.float32)
                   for key in ("return", "success", "steps")}
        episode["complete"] = (terminated[:, -1] | truncated[:, -1]).float()
        episode["timeout"] = truncated[:, -1].float()
        closest_mm = torch.tensor([row["closest"] * 1000 for row in rows], dtype=torch.float32)
        for name in rows[0]["jaws"]:
            episode[f"jaw/{name}"] = torch.tensor([row["jaws"][name] for row in rows], dtype=torch.float32)
        # RLinf reduces all slots by mean. Keep denominators so an assisted
        # success can never be attributed to an unassisted rollout.
        for stage in ("normal", "approach", "aligned"):
            mask = torch.tensor([row["stage"] == stage for row in rows], dtype=torch.float32)
            prefix = f"reset/{stage}"
            episode[f"{prefix}/fraction"] = mask
            episode[f"{prefix}/success"] = mask * episode["success"]
            episode[f"{prefix}/closest_mm"] = mask * closest_mm
            episode[f"{prefix}/both_closed_rate"] = mask * episode["jaw/both_closed_rate"]
            episode[f"{prefix}/grip"] = mask * torch.tensor([row["scores"]["grip"] > 0 for row in rows])
            episode[f"{prefix}/return"] = mask * episode["return"]
        # Penalty entries only appear in the score dict when the event occurred.
        for name in (*self.cfg.init_params.reward.weights, "approach_time"):
            episode[f"reward/{name}"] = torch.tensor([row["scores"][name] for row in rows], dtype=torch.float32)
        episode["reward/penalty"] = torch.tensor([
            sum(row["scores"].get(key, 0.0) for key in self.cfg.init_params.reward.penalties)
            for row in rows
        ], dtype=torch.float32)
        return [obs], rewards, terminated, truncated, [{"episode": episode}]

    def update_reset_state_ids(self):
        """Seeds advance inside each simulator on reset."""

    def close(self):
        """Let Kit shut down before reclaiming its worker process."""
        self.pipe.close()
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=15)
