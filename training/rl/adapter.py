"""Bridge RLinf observations to the same FluxVLA recipe used in deployment."""

import numpy as np
import torch
from fluxvla.engines import build_dataset_from_cfg, build_transform_from_cfg
from fluxvla.engines.utils import PROCESSORS

from deployment.config import ACTION_DIM, CAMERA_NAMES
from deployment.server import inference_recipe


@PROCESSORS.register_module()
class ToteAdapter:
    """Normalize the three RGB views and restore absolute joint and jaw targets."""

    def __init__(self, run_dir):
        _, dataset, output = inference_recipe(run_dir)
        self.inputs = build_dataset_from_cfg(dataset)
        self.output = build_transform_from_cfg(output)

    def __call__(self, env_obs):
        """Encode a batch in head, left wrist, right wrist order."""
        states = env_obs["states"].cpu().numpy()
        head = env_obs["main_images"].cpu().numpy()
        wrists = env_obs["wrist_images"].cpu().numpy()
        if states.shape[1:] != (ACTION_DIM,) or wrists.shape[1] != 2:
            raise ValueError("Expected 16 state channels and two wrist cameras")
        rows = []
        for state, main, pair, task in zip(states, head, wrists, env_obs["task_descriptions"], strict=True):
            views = dict(zip(CAMERA_NAMES, (main, *pair), strict=True))
            rows.append(self.inputs(dict(qpos=state.copy(), task_description=task, **views)))
        return {key: torch.cat([row[key] for row in rows]) for key in rows[0]}

    def env_actions(self, actions, action_chunk, action_dim, *, env_obs):
        """Undo the training quantiles and arm deltas for executed actions only."""
        if action_dim != ACTION_DIM:
            raise ValueError("Expected 16 physical actions")
        states = env_obs["states"].cpu().numpy()
        actions = actions[:, :action_chunk].float().cpu().numpy()
        targets = [self.output(dict(action=a, state=s, task_suite_name="private"))
                   for a, s in zip(actions, states, strict=True)]
        batch = np.asarray(targets, dtype=np.float32)
        if batch.shape != (len(states), action_chunk, ACTION_DIM) or not np.isfinite(batch).all():
            raise ValueError(f"Invalid policy action batch: {batch.shape}")
        return torch.from_numpy(batch)
