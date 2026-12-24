"""Outcome-only RECAP (arXiv:2511.14759, Eqs. 1 and 5 and Appendix A-F).

Durations and the failure penalty are in control ticks. One policy example
contains at most 50 ticks. Only the terminal tick replaces the usual -1.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Outcome:
    max_steps: int
    failure_cost: int
    horizon: int = 50

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.max_steps, self.failure_cost, self.horizon)):
            raise ValueError("Use positive integer control-step counts")
        if self.failure_cost < self.max_steps:
            raise ValueError("Every failure must score below the longest success")

    @property
    def scale(self):
        return self.max_steps - 1 + self.failure_cost

    def episode_return(self, steps, success):
        """Use this same score for monitoring and model selection."""
        return int(self.reward(steps, success).sum().item())

    def reward(self, steps, success):
        """Undiscounted sums per action chunk, including the short final chunk."""
        if type(steps) is not int or not 0 < steps <= self.max_steps or type(success) is not bool:
            raise ValueError("Require a complete episode and boolean outcome")
        starts = torch.arange(0, steps, self.horizon)
        reward = -(steps - starts).clamp_max(self.horizon).float()
        reward[-1] += 1 if success else 1 - self.failure_cost
        return reward

    def targets(self, steps, success):
        """Normalized Monte Carlo targets at the observed chunk starts."""
        r = self.reward(steps, success)
        return r.flip(0).cumsum(0).flip(0) / self.scale

    def advantage(self, steps, success, values):
        """Exactly one N-tick lookahead. Never bootstrap across a reset."""
        reward = self.reward(steps, success).to(values.device)
        if values.shape != reward.shape or not values.isfinite().all():
            raise ValueError("Need one finite normalized value per action chunk")
        return reward / self.scale + F.pad(values[1:], (0, 1)) - values


def indicators(scores, calibration, interventions, fraction=.4):
    """Use the latest autonomous collection to set the task threshold."""
    if (scores.ndim != 1 or not torch.isfinite(scores).all() or not 0 < fraction < 1
            or any(x.shape != scores.shape or x.dtype != torch.bool for x in (calibration, interventions))
            or not calibration.any() or (calibration & interventions).any()):
        raise ValueError("Invalid advantage labels or calibration population")
    cutoff = torch.quantile(scores[calibration].float(), 1 - fraction)
    return (scores > cutoff) | interventions, cutoff.item()


class DistributionalValue(nn.Module):
    """Categorical value head over frozen VLM features and the current robot state."""

    def __init__(self, width, hidden=128, bins=201):
        super().__init__()
        self.register_buffer("atoms", torch.linspace(-1., 0., bins))
        self.head = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                  nn.Dropout(.15), nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, bins))

    def loss(self, x, target):
        if target.shape != (len(x),) or not ((target >= -1) & (target <= 0)).all():
            raise ValueError("Expected normalized returns in [-1, 0]")
        indices = ((target + 1) * (len(self.atoms) - 1)).round().long()
        return F.cross_entropy(self.head(x), indices)

    def forward(self, x):
        return self.head(x).softmax(-1) @ self.atoms


def flow_matching(model, kv, states, mask, actions, valid):
    """π0.5 conditional flow matching on the actual executed action dimensions."""
    from transformers.cache_utils import DynamicCache

    if (actions.ndim != 3 or actions.shape[-1] < 16 or valid.shape != actions.shape[:2]
            or valid.dtype != torch.bool or not valid.any(1).all()):
        raise ValueError("Invalid execution mask")
    if kv.shape[:2] != (len(actions), 2 * len(model.llm_expert.layers)):
        raise ValueError("Expected one prefix key and value for every expert layer")
    prefix = DynamicCache()
    for j in range(len(model.llm_expert.layers)):
        prefix.update(kv[:, 2*j], kv[:, 2*j+1], j)
    noise = model.sample_noise(actions.shape, actions.device)
    time = model.sample_time(len(actions), actions.device)
    x = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=actions.is_cuda):
        velocity = model.denoise_step(states, mask, prefix, x, time)
    error = (velocity.float() - (noise - actions))[..., :16].square().mean(-1)
    return error.masked_fill(~valid, 0.).sum() / valid.sum()
