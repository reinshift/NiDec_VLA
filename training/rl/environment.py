"""RLinf vector environment backed by independent Isaac Sim processes."""

from multiprocessing import Pipe
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
from omegaconf import OmegaConf

from deployment.config import ROOT


class ToteEnv:
    """Run one isolated leisaac interpreter per slot, keeping Ray on Python 3.10."""

    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        self.cfg = cfg
        self.workers = []
        if cfg.auto_reset or cfg.ignore_terminations:
            raise ValueError("ToteEnv uses episodic resets and masked terminal actions")
        params = OmegaConf.to_container(cfg.init_params, resolve=True)
        for i in range(num_envs):
            index = seed_offset * num_envs + i
            parent, child = Pipe()
            env = {k: v for k, v in os.environ.items() if not k.startswith(
                ("RAY_", "RLINF_", "PYTHON", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES", "NCCL_"))}
            env["PYTHONNOUSERSITE"] = "1"
            log = Path(params["output"]) / f"isaac-{index}.log"
            with log.open("w") as stream:
                process = subprocess.Popen(
                    [params["isaac_python"], "-u", "-m", "training.rl.isaac", str(child.fileno())],
                    cwd=ROOT, env=env, pass_fds=(child.fileno(),), stdout=stream, stderr=subprocess.STDOUT)
            child.close()
            self.workers.append((process, parent, log))
            parent.send(dict(params, index=index, count=num_envs * total_num_processes))
        self.is_start = True

    def _exchange(self, commands):
        for (_, pipe, _), command in zip(self.workers, commands, strict=True):
            pipe.send(command)
        rows = []
        for process, pipe, log in self.workers:
            if not pipe.poll(240):
                raise TimeoutError(f"Isaac Sim stalled, see {log}")
            try:
                rows.append(pipe.recv())
            except EOFError as exc:
                raise RuntimeError(f"Isaac Sim exited with {process.poll()}, see {log}") from exc
        obs = {key: torch.from_numpy(np.stack([row[key] for row in rows]))
               for key in ("states", "main_images", "wrist_images")}
        obs["task_descriptions"] = [self.cfg.init_params.instruction] * len(rows)
        return obs, rows

    def reset(self):
        """Dock and return a synchronized observation for every slot."""
        obs, _ = self._exchange([None] * len(self.workers))
        return obs, {}

    def chunk_step(self, chunk_actions):
        """Return per-action rewards and the observation at the chunk boundary."""
        obs, rows = self._exchange(chunk_actions.detach().cpu().numpy())
        rewards, terminated, truncated = [
            torch.from_numpy(np.stack([row[key] for row in rows]))
            for key in ("rewards", "terminated", "truncated")]
        episode = {key: torch.tensor([row[key] for row in rows], dtype=torch.float32)
                   for key in ("return", "success", "steps")}
        episode["complete"] = (terminated[:, -1] | truncated[:, -1]).float()
        episode["timeout"] = truncated[:, -1].float()
        for name in rows[0]["jaws"]:
            episode[f"jaw/{name}"] = torch.tensor([row["jaws"][name] for row in rows], dtype=torch.float32)
        # RLinf reduces all slots by mean. Keep denominators so an assisted
        # success can never be attributed to an unassisted rollout.
        for stage in ("normal", "approach", "aligned"):
            mask = torch.tensor([row["stage"] == stage for row in rows], dtype=torch.float32)
            prefix = f"reset/{stage}"
            episode[f"{prefix}/fraction"] = mask
            episode[f"{prefix}/success"] = mask * episode["success"]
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
        """Close the private pipes so the Isaac workers can shut down."""
        for process, pipe, _ in self.workers:
            pipe.close()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate()
