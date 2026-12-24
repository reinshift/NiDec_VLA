"""Action normalization shared by demonstration and policy windows."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from deployment.server import inference_recipe


def normalization(deploy):
    _, _, recipe = inference_recipe(deploy["policy"]["run_dir"])
    stats = json.loads(Path(recipe["norm_stats"]).read_text())[recipe["statistic_name"]]["action"]
    low, high = torch.tensor(stats["q01"]), torch.tensor(stats["q99"])
    if recipe["norm_type"] != "quantile" or not torch.all(high > low):
        raise ValueError("Expected valid 20k action quantiles")
    return torch.tensor(recipe["delta_action_mask"]), low, high


def encode_actions(states, targets, valid, norm, steps, dim):
    """Match RelativeActions and NormalizeStatesAndActions on accepted control ticks."""
    relative, low, high = norm
    delta = targets - states[:, None, :] * relative
    clean = 2 * (delta-low) / (high-low+1e-6) - 1
    pad = steps - targets.shape[1]
    actions = F.pad(clean.masked_fill(~valid[:, :, None], 0.), (0, dim-targets.shape[-1], 0, pad))
    return actions, F.pad(valid, (0, pad))
