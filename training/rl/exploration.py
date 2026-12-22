"""Temporal exploration over the commands executed within one action chunk."""

import math

import torch


def validate_exploration(settings, num_steps):
    """Check that the stochastic steps fit and have nonsingular covariance."""
    if settings.get("step_selection", "suffix") not in ("random_with_final", "suffix"):
        raise ValueError("Choose random_with_final or suffix for step_selection")
    if "max_step_std" in settings and not 0 < settings["max_step_std"] < math.inf:
        raise ValueError("max_step_std must be finite and positive")
    scales = settings["step_scales"]
    if not 1 <= len(scales) <= num_steps or any(not 0 < v <= 1 for v in scales):
        raise ValueError("Use one positive step scale <= 1 per stochastic step")
    if not 0 <= settings["temporal_correlation"] < 1:
        raise ValueError("temporal_correlation must be in [0, 1)")
    if not 0 <= settings["closing_threshold"] <= 1 or not 0 < settings["closing_scale"] <= 1:
        raise ValueError("Invalid closing_threshold or closing_scale")
    if type(settings["jaw_shift_steps"]) is not int or settings["jaw_shift_steps"] < 0:
        raise ValueError("jaw_shift_steps must be a non-negative integer")


def sample_sde_steps(settings, num_steps, batch, device, rng=None):
    """Select ordered stochastic transitions independently for each action chunk.

    Args:
        settings: Exploration settings with one scale per selected step.
        num_steps: Total number of denoising transitions.
        batch: Number of observations.
        device: Device of the rollout.
        rng: Optional generator on the rollout device.

    Returns:
        Zero-based indices of shape [batch, number of stochastic steps].
    """
    count = len(settings["step_scales"])
    if settings.get("step_selection", "suffix") == "suffix" or count in (1, num_steps):
        return torch.arange(num_steps - count, num_steps, device=device).expand(batch, -1)
    # Ranking independent uniform draws samples without replacement.
    draws = torch.rand(batch, num_steps - 1, device=device, generator=rng)
    early = draws.topk(count - 1, dim=1).indices.sort(dim=1).values
    return torch.cat((early, early.new_full((batch, 1), num_steps - 1)), dim=1)


def shift_jaw_means(mean, shift, chunk):
    """Advance or delay the two predicted closure curves by the same offset.

    Args:
        mean: Full final transition mean in the model's action coordinates.
        shift: One integer per observation. Positive advances both jaws.
        chunk: Number of commands sent to the simulator.

    Returns:
        Command means with the original arm trajectory. A delay extends the
        first predicted opening. An advance uses the unexecuted lookahead.
    """
    times = torch.arange(chunk, device=mean.device) + shift.reshape(-1, 1)
    indices = times.clamp(0, mean.shape[1] - 1).unsqueeze(-1).expand(-1, -1, 2)
    commands = mean[:, :chunk].clone()
    commands[:, :, [7, 15]] = mean[:, :, [7, 15]].gather(1, indices)
    return commands


def correlated_noise(reference, rho, rng=None):
    """Sample stationary AR(1) noise independently for each batch and joint.

    Args:
        reference: Float tensor shaped [batch, time, joints].
        rho: Correlation between two adjacent action targets.
        rng: Optional PyTorch generator.

    Returns:
        Standard normal samples with time covariance rho ** abs(i - j).
    """
    noise = torch.randn(reference.shape, device=reference.device, dtype=reference.dtype, generator=rng)
    innovation = math.sqrt(1 - rho**2)
    for t in range(1, noise.shape[1]):
        noise[:, t].mul_(innovation).add_(noise[:, t - 1], alpha=rho)
    return noise


def transition_stats(sample, mean, std, rho):
    """Compute conditional log densities and entropy in the rollout noise model.

    The first target has stationary variance. Each later residual is conditional
    on the previous one. Summing across time gives the joint log density.
    """
    z = (sample - mean) / std
    innovation = math.sqrt(1 - rho**2)
    white = torch.cat((z[:, :1], (z[:, 1:] - rho * z[:, :-1]) / innovation), dim=1)
    log_std = std.log()
    log_scale = torch.cat((log_std[:, :1], log_std[:, 1:] + math.log(innovation)), dim=1)
    logprob = -0.5 * (white.square() + math.log(2 * math.pi)) - log_scale
    entropy = 0.5 * math.log(2 * math.pi * math.e) + log_scale
    return logprob, entropy
