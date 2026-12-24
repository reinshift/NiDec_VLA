"""Native π0.5 inference with no expert or simulator inputs."""

import torch
from deployment.server import build_model, inference_recipe

CHUNK = 10
JAWS = [7, 15]
BASE_SHA256 = "a7ae19d060ac231c78ce64b4c04530685d63755f2db3b84c0151e80d8d21c963"


class FrozenBase:
    """Use one native π0.5 in the four-cell collector."""

    def __init__(self, settings, deploy, path):
        from .adapter import ToteAdapter

        self.device = torch.device(settings["device"])
        self.micro = settings["micro_batch_size"]
        self.instruction = deploy["client"]["instruction"]
        run = deploy["policy"]["run_dir"]
        config, _, _ = inference_recipe(run)
        self.adapter = ToteAdapter(str(run))
        self.model = build_model(config, path).float().eval().requires_grad_(False).to(self.device)
        self.versions = [p._version for p in self.model.parameters()]

    def assert_frozen(self):
        if self.model.training or any(
            p.requires_grad or p.grad is not None or p._version != version
            for p, version in zip(self.model.parameters(), self.versions, strict=True)
        ):
            raise RuntimeError("Policy changed while collecting data")

    @torch.no_grad()
    def predict(self, rgb, state, rng):
        """Use the deployment transform, noise schedule and action conversion."""
        outputs = []
        for start in range(0, len(state), self.micro):
            ids = slice(start, start + self.micro)
            q, cam = state[ids], rgb[ids]
            obs = dict(states=q, main_images=cam[:, 0], wrist_images=cam[:, 1:],
                       task_descriptions=[self.instruction] * len(q))
            inputs = {k: v.to(self.device).contiguous() for k, v in self.adapter(obs).items()}
            noise = torch.randn(len(q), self.model.n_action_steps, self.model.max_action_dim,
                                device=self.device, generator=rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw = self.model.predict_action(**inputs, noise=noise)
            outputs.append(self.adapter.env_actions(raw, CHUNK, 16, env_obs=obs))
        return torch.cat(outputs)
