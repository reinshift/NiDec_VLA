"""Native π0.5 action expert loading, sampling and learning rate schedule."""

import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .policy import BASE_SHA256, CHUNK, FrozenBase


def expert_parameters(model):
    prefixes = ("llm_expert.layers.", "llm_expert.norm.", "time_mlp_in.", "time_mlp_out.",
                "action_in_proj.", "action_out_proj.")
    return {k: p for k, p in model.named_parameters() if k.startswith(prefixes)}


def load_native(model, path):
    """Refuse non-native tensors, partial checkpoints and implicit prompt changes."""
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        if (meta.get("kind") != "nidec_pi05_expert" or meta.get("sha256") != BASE_SHA256
                or meta.get("sampler") not in ("flow", "endpoint") or "advantage" in meta):
            raise ValueError("Expected a native policy on the original 20k")
        params = expert_parameters(model)
        if not params or params.keys() != set(f.keys()):
            raise ValueError("Unexpected or missing native tensors")
    weights = load_file(path)
    if any(t.shape != params[k].shape or not torch.isfinite(t).all() for k, t in weights.items()):
        raise ValueError("Invalid native parameters")
    model.load_state_dict(weights, strict=False)
    return meta["sampler"]


def save_native(model, path, base, sampler, step):
    save_file({k: p.detach().cpu().contiguous() for k, p in expert_parameters(model).items()}, path,
              metadata=dict(kind="nidec_pi05_expert", sha256=BASE_SHA256, sampler=sampler,
                            base_checkpoint=str(Path(base).resolve()), policy_step=str(step)))


class NativePolicy(FrozenBase):
    """Plain predict_action on current RGB, qpos and instruction only."""

    def select(self, path):
        self.sampler = load_native(self.model, path)
        self.model.num_steps = 1 if self.sampler == "endpoint" else 10
        self.versions = [p._version for p in self.model.parameters()]

    @torch.no_grad()
    def predict(self, rgb, state, rng, execute=CHUNK):
        flow = getattr(self, "sampler", "flow") == "flow"
        if flow and execute == CHUNK:
            return super().predict(rgb, state, rng)
        if self.model.num_steps != (10 if flow else 1):
            raise ValueError("Unexpected number of native integration steps")
        if execute not in range(CHUNK, self.model.n_action_steps + 1, CHUNK):
            raise ValueError("Invalid number of actions per prediction")
        obs = dict(states=state, main_images=rgb[:, 0], wrist_images=rgb[:, 1:],
                   task_descriptions=[self.instruction] * len(state))
        inputs = {k: v.to(self.device).contiguous() for k, v in self.adapter(obs).items()}
        shape = (len(state), self.model.n_action_steps, self.model.max_action_dim)
        noise = (torch.randn(*shape, device=self.device, generator=rng) if flow
                 else torch.zeros(*shape, device=self.device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = self.model.predict_action(**inputs, noise=noise)
        return self.adapter.env_actions(raw, execute, 16, env_obs=obs)


def schedule(step, total, peak):
    warmup = min(50, max(1, total//10))
    if step <= warmup:
        return peak * step / warmup
    return peak * (.55 + .45 * math.cos(math.pi*(step-warmup)/(total-warmup)))
