"""RLinf checkpoints for a frozen PI0.5 backbone and a trainable action expert."""

import json
import math
from pathlib import Path

import torch.distributed as dist
from torch.distributed import checkpoint as dcp
from torch.distributed.checkpoint.state_dict import StateDictOptions

from rlinf.hybrid_engines.fsdp.strategy.checkpoint import Checkpoint
from rlinf.hybrid_engines.fsdp.strategy.fsdp2 import FSDP2Strategy
from rlinf.hybrid_engines.fsdp.utils import clip_grad_by_total_norm_, get_grad_norm
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

from .best import base_digest


class TrainableStrategy(FSDP2Strategy):
    """Keep RLinf's optimizer, scheduler and RNG state alongside trainable weights."""

    def clip_grad_norm_(self, model, norm_type=2.0):
        """Clip the action expert and value head separately after gradient accumulation.

        Returns:
            Joint pre-clip L2 norm for RLinf's nonfinite check and historical log.
        """
        if norm_type != 2.0:
            raise ValueError("Independent PPO gradient clipping requires L2 norms")
        actor, critic = [], []
        for name, param in model.named_parameters():
            if param.requires_grad:
                (critic if "value_head" in name else actor).append(param)
        if not actor or not critic:
            raise ValueError("Expected a trainable action expert and value head")
        self.last_norms = {}
        for key, params, limit in (("actor/policy_grad_norm", actor, self.cfg.optim.clip_grad),
                                   ("critic/grad_norm", critic, self.cfg.optim.critic_clip_grad)):
            raw = get_grad_norm(params, dp_group=self._dp_group, norm_type=norm_type)
            if math.isfinite(raw):
                clip_grad_by_total_norm_(params, max_grad_norm=limit, total_norm=raw)
            self.last_norms[key] = raw
            self.last_norms[key + "_clipped"] = get_grad_norm(params, dp_group=self._dp_group, norm_type=norm_type)
        return math.hypot(self.last_norms["actor/policy_grad_norm"], self.last_norms["critic/grad_norm"])

    def _state(self, model, optimizers, lr_schedulers, initial=False):
        # DCP requires all requested entries. PyTorch must allow the omitted
        # frozen keys when applying this partial state to the initialized model.
        options = StateDictOptions(cpu_offload=True, ignore_frozen_params=True, strict=False)
        # Before the first PPO step, DCP would lazily initialize Adam with a
        # dummy step. Preserve the empty state and parameter groups verbatim.
        state = Checkpoint(model, () if initial else optimizers, lr_schedulers,
                           options, self.get_fsdp_version())
        result = {"fsdp_checkpoint": state}
        if initial:
            result["initial_optimizer"] = optimizers.state_dict()
        return result

    def save_checkpoint(self, model, optimizers, lr_schedulers, save_path, save_full_model_weights=False):
        """Write only the PPO state and mark the checkpoint complete after DCP saves."""
        if save_full_model_weights:
            raise ValueError("TrainableStrategy requires save_full_model_weights=False")
        root = Path(save_path)
        initial = not optimizers.state
        state = self._state(model, optimizers, lr_schedulers, initial)
        dcp.save(state, checkpoint_id=root / "trainable_dcp")
        if dist.get_rank() == 0:
            base = self.cfg.model.model_path
            manifest = {"base_checkpoint": base, "sha256": base_digest(base), "initial_optimizer": initial}
            (root / "base.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dist.barrier()

    def load_checkpoint(self, model, optimizers, lr_schedulers, load_path):
        """Restore an expert on its original SFT base, or load an older full snapshot."""
        root = Path(load_path)
        if (root / "dcp_checkpoint").is_dir():
            return super().load_checkpoint(model, optimizers, lr_schedulers, load_path)
        manifest = json.loads((root / "base.json").read_text())
        if base_digest(self.cfg.model.model_path) != manifest["sha256"]:
            raise ValueError(f"RL checkpoint requires the SFT weights from {manifest['base_checkpoint']}")
        initial = manifest.get("initial_optimizer", False)
        state = self._state(model, optimizers, lr_schedulers, initial)
        dcp.load(state, checkpoint_id=root / "trainable_dcp")
        if initial:
            optimizers.load_state_dict(state["initial_optimizer"])
        dist.barrier()


class ToteActor(EmbodiedFSDPActor):
    """Use RLinf's actor and offload lifecycle with compact FSDP2 checkpoints."""

    def __init__(self, cfg):
        super().__init__(cfg)
        if not isinstance(self._strategy, FSDP2Strategy):
            raise ValueError("Compact PI0.5 checkpoints require FSDP2")
        self._strategy = TrainableStrategy(cfg.actor, self._world_size, self._dp_group, self._logger)

    def run_training(self):
        """Report the two groups measured at the optimizer step of this update."""
        metrics = super().run_training()
        metrics.update(self._strategy.last_norms)
        return metrics
