"""Evaluate PI0.5 flow-matching loss on held-out NiDec action windows."""

import torch
import torch.distributed as dist
from fluxvla.engines.utils import initialize_overwatch
from fluxvla.engines.utils.root import EVALUATORS
from fluxvla.evaluators.evaluator_policies import BaseEvaluator


overwatch = initialize_overwatch(__name__)


@EVALUATORS.register_module()
class NiDecValidationEvaluator(BaseEvaluator):
    """Run deterministic, distributed validation through FluxVLA's eval hook."""

    def __init__(self, eval_every, sample_indices, seed):
        """Set the interval and fixed validation samples.

        Args:
            eval_every: Optimizer steps between validation passes.
            sample_indices: Global indices of the held-out action windows.
            seed: Base seed for flow-matching noise and time samples.
        """
        super().__init__()
        self.eval_every = eval_every
        self.sample_indices = sample_indices
        self.seed = seed

    def should_run(self, runner):
        """Return whether the current optimizer step requires validation."""
        step = runner.metric.global_step
        return step > 0 and step % self.eval_every == 0

    def run(self, runner, dataset):
        """Average masked validation loss across both data-parallel ranks.

        Args:
            runner: Active FluxVLA training runner.
            dataset: Held-out dataset normalized with training statistics.
        """
        world_size, rank = overwatch.world_size(), overwatch.rank()
        device = (torch.device("cuda", runner.device_id) if isinstance(runner.device_id, int)
                  else torch.device(runner.device_id))
        batch_dtype = (runner.mixed_precision_dtype if runner.enable_mixed_precision_training
                       and not runner.keep_params_fp32 else None)
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        was_training = runner.vla.training
        runner.vla.eval()
        try:
            rng_devices = [device.index] if device.type == "cuda" else []
            with torch.no_grad(), torch.random.fork_rng(devices=rng_devices):
                # Every rank must execute the same number of FSDP forwards.
                # Duplicate the final window only for the forward, not its loss.
                for start in range(0, len(self.sample_indices), world_size):
                    position = start + rank
                    index = self.sample_indices[min(position, len(self.sample_indices) - 1)]
                    sample = dataset._get_item_from_global_idx(index)
                    batch = runner._prepare_batch(runner.collator([sample]), runner.device_id, batch_dtype)
                    torch.random.default_generator.manual_seed(self.seed + index)
                    if device.type == "cuda":
                        torch.cuda.manual_seed(self.seed + index)
                    with torch.autocast(device.type, dtype=runner.mixed_precision_dtype,
                                        enabled=runner.enable_mixed_precision_training):
                        output = runner.vla(**batch, return_loss_statistics=True)
                    if position < len(self.sample_indices):
                        totals += torch.stack((output["loss_sum"], output["num_action_targets"])).double()
                    del output, batch
        finally:
            runner.vla.train(was_training)

        if dist.is_initialized():
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        if totals[1].item() <= 0:
            raise ValueError("Validation has no supervised action targets")
        loss = (totals[0] / totals[1]).item()
        step = runner.metric.global_step
        if overwatch.is_rank_zero():
            runner.metric.log(step, {"VLA Train/Step": step, "val_loss": loss})
            overwatch.info(f"[validation] step={step} loss={loss:.6f} windows={len(self.sample_indices)}")
