"""Score completed episodes before the synchronous RLinf optimizer update."""

from rlinf.utils.metric_utils import compute_evaluate_metrics


class _EpisodeResults:
    """Expose the current interaction handle without changing the worker RPC."""

    def __init__(self, env):
        self.env = env
        self.handle = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def interact(self, **kwargs):
        """Keep the handle until the actor receives the complete trajectory batch."""
        self.handle = self.env.interact(**kwargs)
        return self.handle


class _ScoredActor:
    """Intercept training on the driver, leaving RLinf's PPO loop intact."""

    def __init__(self, runner):
        self.runner = runner
        self.actor = runner.actor

    def __getattr__(self, name):
        return getattr(self.actor, name)

    def run_training(self):
        """Publish any new best before submitting the first optimizer step."""
        # RLinf handles cache their results. Its regular logger reuses this handle.
        results = self.runner.env.handle.wait()
        metrics = compute_evaluate_metrics([r for r in results if r is not None])
        self.runner.metric_logger.before_update(
            {f"env/{key}": value for key, value in metrics.items()}, self.runner.global_step)
        return self.actor.run_training()


def score_before_training(runner):
    """Enable pre-update selection for one synchronized policy per rollout."""
    if runner.weight_sync_interval != 1 or runner.cfg.runner.get("use_training_pipeline", False):
        raise ValueError("Resumable best requires synchronous PPO with weight_sync_interval=1")
    runner.env = _EpisodeResults(runner.env)
    runner.actor = _ScoredActor(runner)
