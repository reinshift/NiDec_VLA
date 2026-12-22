"""Route native RLinf PPO metrics and complete grasp episodes to SwanLab."""

from collections import deque
import json
import math
from pathlib import Path
from statistics import fmean


def configure_swanlab(options):
    """Set run metadata before RLinf initializes its SwanLab backend."""
    import swanlab

    swanlab.merge_settings({
        "project": {"public": options["public"]},
        "experiment": {"job_type": "RL", "tags": options["tags"]},
        "on_online_error": options["on_online_error"],
        "probe": {"monitor": False, "hardware": False, "runtime": False,
                  "requirements": False, "git": False},
        "terminal": {"proxy_type": "none"},
    })


class GraspMetrics:
    """Keep full TensorBoard logs and send one summary per PPO update to SwanLab."""

    def __init__(self, logger, num_envs, window, best=None):
        """Initialize the driver-side aggregation.

        Args:
            logger: RLinf MetricLogger with the configured native backends.
            num_envs: Number of complete episodes per update.
            window: Number of updates in the trailing means for this run.
            best: Optional selector for the policy that earned each return.
        """
        self.logger = logger
        self.log_path = logger.log_path
        self.history = Path(self.log_path) / "episodes.jsonl"
        self.num_envs = num_envs
        self.rewards = deque(maxlen=window)
        self.successes = deque(maxlen=window)
        self.pending = {}
        self.best = best

    def _episodes(self, data):
        """Measure actual action steps, excluding padding after early termination."""
        if int(data["env/num_trajectories"]) != self.num_envs or data["env/complete"] != 1:
            raise RuntimeError("Expected one finished episode per simulator")
        reward = float(data["env/return"])
        success = float(data["env/success"])
        steps = float(data["env/steps"])
        if not all(map(math.isfinite, (reward, success, steps))) or steps <= 0:
            raise ValueError("Invalid episode return, success rate or step count")

        values = {"RL/reward": reward, "RL/success_rate": success, "RL/episode_steps": steps,
                  "RL/reward_per_step": reward / steps, "RL/timeout_rate": float(data["env/timeout"])}
        if self.rewards:
            values["RL/reward_delta"] = reward - self.rewards[-1]
        self.rewards.append(reward)
        self.successes.append(success)
        values[f"RL/reward_ma{self.rewards.maxlen}"] = fmean(self.rewards)
        values[f"RL/success_rate_ma{self.successes.maxlen}"] = fmean(self.successes)
        values.update({k.removeprefix("env/"): float(v) for k, v in data.items() if k.startswith("env/reward/")})
        values.update({k.removeprefix("env/"): float(v) for k, v in data.items() if k.startswith("env/jaw/")})
        # A missing closure has no left/right timing gap, not a gap of zero.
        gap = values.pop("jaw/close_gap_ms", 0.)
        if values.get("jaw/both_closed_rate", 0.) > 0:
            values["jaw/close_gap_ms"] = gap / values["jaw/both_closed_rate"]
        # Rim drift is defined only for episodes that reached stable grip.
        drift = values.pop("jaw/peak_rim_drift_mm", None)
        if drift is not None and values.get("jaw/stable_grip_rate", 0.) > 0:
            values["jaw/peak_rim_drift_mm"] = drift / values["jaw/stable_grip_rate"]
        values["RL/assistance_rate"] = sum(float(data.get(f"env/reset/{s}/fraction", 0.))
                                           for s in ("aligned", "approach"))
        for stage in ("normal", "approach", "aligned"):
            key = f"env/reset/{stage}"
            fraction = float(data.get(f"{key}/fraction", 0.))
            if fraction > 0:
                values[f"{stage}/episodes"] = round(fraction * self.num_envs)
                for name, field in (("success_rate", "success"), ("grip_rate", "grip"), ("reward", "return")):
                    values[f"{stage}/{name}"] = float(data[f"{key}/{field}"]) / fraction
        return values

    def before_update(self, data, step):
        """Score the sampled actor before PPO changes its training state."""
        values = self._episodes(data)
        # All-assisted updates have no normal/reward, even when their total is high.
        if self.best is not None and "normal/reward" in values:
            record = self.best.consider(values["normal/reward"], step + 1)
            values.update(record)
            self.logger.log(record, step, backend=["tensorboard"])
        self.pending[step] = values

    def log(self, data, step, **kwargs):
        """Combine RLinf's separate environment, rollout, timing and training calls."""
        if kwargs:
            return self.logger.log(data, step, **kwargs)
        self.logger.log(data, step, backend=["tensorboard"])
        values = self.pending.setdefault(step, {})
        if "env/return" in data and "RL/reward" not in values:
            values.update(self._episodes(data))
        for key, value in data.items():
            if key.startswith(("train/actor/", "train/critic/")) or key == "time/step":
                values[key] = float(value)
        if not {"RL/reward", "train/actor/policy_loss", "train/critic/value_loss"} <= values.keys():
            return

        self.pending.pop(step)
        # RLinf numbers its loop from zero. Use checkpoint numbering on SwanLab.
        with self.history.open("a") as stream:
            stream.write(json.dumps({"update": step + 1, **values}) + "\n")
        self.logger.log(values, step + 1, backend=["swanlab"])

    def finish(self):
        """Flush the native TensorBoard and SwanLab writers."""
        self.logger.finish()
        # RLinf's MetricLogger destructor also calls finish on this bundle.
        self.logger.logger.pop("swanlab", None)
