"""Record loss, gradient norm, and learning rate from FluxVLA training."""

from pathlib import Path

import torch
from fluxvla.engines.metrics.vla_metric import VLAMetric, overwatch
from fluxvla.engines.runners.ddp_train_runner import DDPTrainRunner
from fluxvla.engines.runners.fsdp_train_runner import FSDPTrainRunner
from fluxvla.engines.utils.root import METRICS, RUNNERS


@RUNNERS.register_module()
class NiDecFSDPTrainRunner(FSDPTrainRunner):
    """Capture the global FSDP gradient norm before clipping."""

    def clip_grad_norm(self):
        """Clip synchronized gradients and record their original L2 norm."""
        norm = self.vla.clip_grad_norm_(max_norm=self.max_grad_norm)
        self.metric.commit(grad_norm=norm)


@RUNNERS.register_module()
class NiDecDDPTrainRunner(DDPTrainRunner):
    """Capture the synchronized DDP gradient norm before clipping."""

    def clip_grad_norm(self):
        """Record the gradient L2 norm while respecting the clipping setting."""
        if self.max_grad_norm is None:
            gradients = [param.grad for param in self.vla.parameters() if param.grad is not None]
            norm = torch.nn.utils.get_total_norm(gradients)
        else:
            norm = torch.nn.utils.clip_grad_norm_(self.vla.parameters(), self.max_grad_norm)
        self.metric.commit(grad_norm=norm)


@METRICS.register_module()
class NiDecVLAMetric(VLAMetric):
    """Extend the upstream metric container with a SwanLab experiment."""

    def __init__(self, swanlab_options, **metric_options):
        """Initialize the local trackers and the rank-zero SwanLab run.

        Args:
            swanlab_options: SwanLab project, mode, and log directory settings.
            **metric_options: Arguments for the upstream VLAMetric.
        """
        super().__init__(**metric_options)
        self.swanlab_run = None
        if overwatch.is_rank_zero():
            import swanlab

            self.swanlab_run = swanlab.init(
                name=Path(self.run_dir).name,
                settings=swanlab.Settings(
                    probe={"monitor": False, "hardware": False, "runtime": False,
                           "requirements": False, "git": False},
                    terminal={"proxy_type": "none"},
                ),
                **swanlab_options,
            )

    def log(self, global_step, metrics):
        """Record optimizer-step scalars and validation loss to JSONL and SwanLab.

        Args:
            global_step: Optimizer step number.
            metrics: Scalars emitted by FluxVLA's metric container.
        """
        if not overwatch.is_rank_zero():
            return
        if "val_loss" in metrics:
            value = metrics["val_loss"]
            super().log(global_step, {"VLA Train/Step": global_step, "val_loss": value})
            if self.swanlab_run is not None:
                self.swanlab_run.log({"val_loss": value}, step=global_step)
            return
        if "VLA Train/Loss" not in metrics:
            return
        loss = metrics["VLA Train/Loss"]
        # Use the latest optimizer-step norm and LR rather than the smoothed
        # or rounded values in FluxVLA's presentation-oriented metrics.
        grad_norm = self.state["grad_norm"][-1].item()
        learning_rate = self.state["lr"][-1]
        super().log(global_step, {
            "VLA Train/Step": global_step,
            "VLA Train/Loss": loss,
            "VLA Train/Grad Norm": grad_norm,
            "VLA Train/Learning Rate": learning_rate,
        })
        if self.swanlab_run is not None:
            self.swanlab_run.log({"loss": loss, "grad_norm": grad_norm,
                                  "learning_rate": learning_rate}, step=global_step)

    def finalize(self):
        """Close the underlying metric trackers and SwanLab experiment."""
        super().finalize()
        if self.swanlab_run is not None:
            self.swanlab_run.finish()
