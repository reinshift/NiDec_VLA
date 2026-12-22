"""Export the same FluxVLA policy that interacted with Isaac Sim."""

from fluxvla.engines.runners.rlinf import FluxRolloutWorker

from .best import save_policy


class ToteRollout(FluxRolloutWorker):
    """Retain the sampled policy until RLinf synchronizes the next version."""

    def save_best_policy(self, path, update, reward):
        """Export one replica of the scored policy before the PPO update."""
        if self.version != update - 1:
            raise RuntimeError(f"Rollout {update} used unexpected policy step {self.version}")
        if self._rank == 0:
            save_policy(self.hf_model, path, self.cfg.actor.model.model_path, update, reward)
