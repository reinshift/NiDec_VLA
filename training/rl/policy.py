"""NiDec's stochastic PI0.5 rollout and PPO replay for the FluxVLA registry."""

import torch
from fluxvla.engines import VLAS
from fluxvla.models.vlas.pi05_rl_policy import FluxPI05RLPolicy
from fluxvla.models.vlas.pi05_rl_sampler import timesteps, transition

from .exploration import (correlated_noise, sample_sde_steps, shift_jaw_means,
                          transition_stats, validate_exploration)


@VLAS.register_module()
class ToteFlowPolicy(FluxPI05RLPolicy):
    """Explore selected flow transitions, keeping upstream evaluation unchanged."""

    def __init__(self, exploration, **kwargs):
        super().__init__(**kwargs)
        validate_exploration(exploration, self.num_steps)
        self.exploration = exploration
        self.rho = exploration["temporal_correlation"]
        self.scales = tuple(exploration["step_scales"])
        self.jaw_shift = exploration["jaw_shift_steps"]

    def _commands(self, x):
        return x[:, :self.action_chunk, :self.action_env_dim]

    def _distribution(self, x, velocity, indices, scale, jaw_shift=None):
        """Use FluxVLA's Flow-SDE mean and marginal std on executed channels."""
        horizon = self.action_chunk + (self.jaw_shift if jaw_shift is not None else 0)
        x = x[:, :horizon, :self.action_env_dim]
        velocity = velocity[:, :horizon, :self.action_env_dim]
        mean, std = transition(x, velocity, indices, num_steps=self.num_steps,
                               noise_level=self.noise_level)
        # Flux accepts scalar noise levels. The SDE correction to the Euler
        # mean is quadratic in noise level, so rescale it per observation.
        ode = x - velocity / self.num_steps
        scale = scale.reshape(-1, 1, 1)
        # At t=1 the default step std is nearly five times the old step-8 std.
        # Apply the same cap to sampling and replay, before reducing grip noise.
        if "max_step_std" in self.exploration:
            scale = scale * (self.exploration["max_step_std"] / std[:, :1, :1]).clamp(max=1.)
        mean = ode + (mean - ode) * scale.square()
        if jaw_shift is not None and self.jaw_shift:
            mean = shift_jaw_means(mean, jaw_shift, self.action_chunk)
        return mean, self._commands(std) * scale

    @torch.no_grad()
    def predict_action(self, env_obs, mode="eval", *, noise=None, rng=None, **kwargs):
        """Sample a chain, saving every stochastic transition for PPO.

        Args:
            env_obs: Raw camera frames, physical state and task description.
            mode: Training samples selected SDE steps. Evaluation uses native ODE.
            noise: Optional initial flow noise for paired comparisons.
            rng: Optional generator for reproducible rollouts.
            **kwargs: Additional RLinf sampling options.

        Returns:
            Physical actions and the RLinf rollout data for replay.
        """
        batch = len(env_obs["states"])
        micro = self.rollout_micro_batch_size
        if mode != "train" or (micro and batch > micro):
            # The parent splits large batches and calls this method per slice.
            return super().predict_action(env_obs, mode, noise=noise, rng=rng, **kwargs)
        obs = self._prepare_obs(env_obs)
        shape = (batch, self.model_action_horizon, self.model_action_dim)
        if noise is None:
            noise = torch.randn(shape, device=self.device, dtype=torch.float32, generator=rng)
        if tuple(noise.shape) != shape:
            raise ValueError(f"Expected flow noise of shape {shape}")
        x = noise.to(device=self.device, dtype=torch.float32)
        hidden, mask, cache = self._prefix(obs)
        times = timesteps(self.num_steps, self.device)
        # Use only measured jaw openings. No privileged geometry or reward phase.
        opening = env_obs["states"][:, [7, 15]].amin(dim=1).to(self.device)
        closing = opening < self.exploration["closing_threshold"]
        scale = torch.where(closing, self.exploration["closing_scale"], 1.0).float()
        if self.jaw_shift + self.action_chunk > self.model_action_horizon:
            raise ValueError("jaw_shift_steps exceeds the model lookahead")
        indices = sample_sde_steps(self.exploration, self.num_steps, batch, self.device, rng)
        scales = scale[:, None] * x.new_tensor(self.scales)
        # ODE steps may separate two draws. Keep both endpoints of each draw.
        before = x.new_empty(batch, len(self.scales), *x.shape[1:])
        samples = x.new_empty(batch, len(self.scales), self.action_chunk, self.action_env_dim)
        shift = torch.zeros(batch, device=self.device, dtype=torch.long)
        logprob = torch.zeros_like(self._commands(x))
        for i in range(self.num_steps):
            velocity = self._velocity(obs, mask, cache, x, times[i].expand(batch))
            following = x + (times[i+1] - times[i]) * velocity
            rows, slots = torch.where(indices == i)
            if rows.numel():
                before[rows, slots] = x[rows]
                eps = correlated_noise(self._commands(x[rows]), self.rho, rng)
                # A policy-independent latent variable, shared by both jaws.
                # Its prior cancels in the conditional PPO likelihood ratio.
                if i == self.num_steps - 1 and self.jaw_shift:
                    shift = torch.randint(-self.jaw_shift, self.jaw_shift + 1, (batch,),
                                          device=self.device, generator=rng).masked_fill(closing, 0)
                mean, std = self._distribution(
                    x[rows], velocity[rows], indices[rows, slots], scales[rows, slots],
                    shift[rows] if i == self.num_steps - 1 else None)
                sample = mean + std * eps
                samples[rows, slots] = sample
                self._commands(following)[rows] = sample
                logprob[rows] += transition_stats(sample, mean, std, self.rho)[0]
            x = following
        actions = self.observation_adapter.env_actions(x, self.action_chunk, self.action_env_dim,
                                                       env_obs=env_obs).to(self.device)
        inputs = dict(obs, sde_steps=indices, sde_before=before, sde_samples=samples, noise_scale=scale[:, None],
                      jaw_shift=shift[:, None], action=actions.flatten(1), model_action=x.flatten(1))
        return actions, dict(prev_logprobs=logprob.contiguous(), prev_values=self._value(hidden, mask)[:, None],
                             forward_inputs={k: v.detach().contiguous() for k, v in inputs.items()})

    def default_forward(self, forward_inputs, compute_logprobs=True, compute_values=True,
                        compute_entropy=False, **kwargs):
        """Replay the stored transitions, summing log densities before chunk aggregation."""
        obs = {k: forward_inputs[k] for k in ("images", "img_masks", "lang_tokens", "lang_masks", "states")}
        hidden, mask, cache = self._prefix(obs)
        batch = len(obs["states"])
        logprob = torch.zeros(batch, self.action_chunk, self.action_env_dim, device=self.device)
        entropy = torch.zeros(batch, 1, device=self.device)
        if compute_logprobs or compute_entropy:
            indices = forward_inputs["sde_steps"]
            inputs, samples = forward_inputs["sde_before"], forward_inputs["sde_samples"]
            if (indices.shape != (batch, len(self.scales)) or inputs.dtype != torch.float32
                    or samples.dtype != torch.float32):
                raise ValueError("PPO replay requires the sampled step indices and FP32 transitions")
            times = timesteps(self.num_steps, self.device)
            scales = forward_inputs["noise_scale"].reshape(batch, 1) * times.new_tensor(self.scales)
            for j in range(len(self.scales)):
                before = inputs[:, j].contiguous()
                step = indices[:, j]
                velocity = self._velocity(obs, mask, cache, before, times[step])
                shift = forward_inputs["jaw_shift"] if j == len(self.scales) - 1 else None
                mean, std = self._distribution(before, velocity, step, scales[:, j], shift)
                lp, ent = transition_stats(samples[:, j], mean, std, self.rho)
                if compute_logprobs:
                    logprob = logprob + lp
                if compute_entropy:
                    entropy += ent.mean(dim=(1, 2))[:, None]
        values = self._value(hidden, mask) if compute_values else torch.zeros(batch, device=self.device)
        return dict(logprobs=logprob.contiguous(), values=values, entropy=entropy)
