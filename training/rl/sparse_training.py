"""Train the outcome model and π0.5 on an expanding set of complete episodes.

The only episode information used by the value objective is duration and final
success. Block order is demos first, followed by chronological rollout batches.
A block has one row per episode and one feature vector per action window.
"""

import numpy as np
import torch

from .native import expert_parameters, schedule
from .sparse_recap import DistributionalValue, flow_matching, indicators


def value_features(blocks):
    """The neutral language prefix and current robot state precede each action."""
    return torch.cat([torch.cat((b["vision"].float(), b["q"].float()), dim=1) for b in blocks])


def fit_distribution(x, targets, initial, train, *, epochs, seed):
    """Fit standardization and a fresh head on training rows only, then predict all rows."""
    if x.ndim != 2 or not x.isfinite().all() or targets.shape != (len(x),):
        raise ValueError("Expected a finite feature matrix and one target per row")
    if epochs < 1 or not len(train) or train.min() < 0 or train.max() >= len(x):
        raise ValueError("Invalid value training split")
    mean = x[train].mean(0)
    scale = x[train].std(0, correction=0).clamp_min(.01)
    data = ((x - mean) / scale).clamp(-5, 5)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = DistributionalValue(x.shape[1])
        if initial is not None:
            model.load_state_dict(initial)
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        for _ in range(epochs):
            for idx in train[torch.randperm(len(train))].split(64):
                opt.zero_grad(set_to_none=True)
                model.loss(data[idx], targets[idx]).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
        model.eval()
        with torch.no_grad():
            values = model(data)
            loss = model.loss(data[train], targets[train]).item()
    return dict(model=model.state_dict(), mean=mean, scale=scale, atoms=len(model.atoms)), values, loss


def fit_value(blocks, task, *, initial=None, epochs=20, seed=73276, fraction=.4):
    """Always start a post-training iteration at the demonstration VM.

    Do not force demonstrations positive once autonomous experience is available.
    The training blocks here are purely autonomous after the initial demonstrations.
    """
    if not blocks or any(not b["rows"] for b in blocks) or (len(blocks) == 1) != (initial is None):
        raise ValueError("Expected demonstrations then rollout batches with a fixed VM initialization")
    if initial is not None and (initial["max_steps"], initial["failure_cost"]) != (task.max_steps, task.failure_cost):
        raise ValueError("Incompatible value normalization")
    episodes, lengths = [], []
    seen = set()
    for i, block in enumerate(blocks):
        count = 0
        for row in block["rows"]:
            if row["seed"] in seen or row["demo"] != (i == 0) or (i == 0 and not row["success"]):
                raise ValueError("Expected distinct successful demos followed by distinct rollouts")
            seen.add(row["seed"])
            episode = (row["steps"], row["success"])
            episodes.append(episode)
            lengths.append(len(task.reward(*episode)))
            count += lengths[-1]
        if count != len(block["q"]) or count != len(block["vision"]):
            raise ValueError("Incorrect number of observations in a data block")
    x = value_features(blocks)
    target = torch.cat([task.targets(*ep) for ep in episodes])
    state, value, loss = fit_distribution(x, target, None if initial is None else initial["model"],
                                          torch.arange(len(x)), epochs=epochs, seed=seed)
    state.update(max_steps=task.max_steps, failure_cost=task.failure_cost, round=len(blocks)-1)
    advantage = torch.cat([task.advantage(*ep, v) for ep, v in zip(episodes, value.split(lengths), strict=True)])
    positive = torch.ones_like(advantage, dtype=torch.bool)
    threshold = None
    if initial is not None:
        calibration = torch.zeros_like(positive)
        calibration[-len(blocks[-1]["q"]):] = True
        positive, threshold = indicators(advantage, calibration, torch.zeros_like(positive), fraction)
    labels = dict(target=target, value=value, advantage=advantage, positive=positive,
                  threshold=threshold, cross_entropy=loss)
    return state, labels


def policy_batches(positive, updates, batch, *, seed, initial=False, dropout=.3):
    """Codes index the negative, positive and plain-text VLM prefixes respectively."""
    if (positive.ndim != 1 or positive.dtype != torch.bool or not 0 <= dropout <= 1
            or not 0 < batch <= len(positive) or updates < 1 or (initial and not positive.all())):
        raise ValueError("Invalid policy sampling configuration")
    rng = np.random.default_rng(seed)
    for _ in range(updates):
        indices = rng.choice(len(positive), batch, replace=False)
        codes = positive[indices].long()
        if not initial:
            codes[torch.from_numpy(rng.random(batch) < dropout)] = 2
        yield indices.tolist(), codes.tolist()


def fit_policy(model, base, blocks, positive, *, updates, batch, lr, seed, log):
    """Restore the original action expert, reset AdamW and fit a single iteration.

    The caller can offload the frozen VLM after computing the three prefix caches.
    Each block indexes both bank and pad by [condition, observation].
    """
    refs = [(b, j) for b in blocks for j in range(len(b["q"]))]
    params = expert_parameters(model)
    if len(refs) != len(positive) or not params or params.keys() != base.keys() or lr <= 0:
        raise ValueError("Mismatched labels or base action expert")
    model.eval().requires_grad_(False)
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(base[name])
            param.requires_grad_(True)
    device = next(iter(params.values())).device
    tensors = [torch.cat([b[k] for b in blocks]).to(device) for k in ("states", "actions", "valid")]
    opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=.01, fused=device.type == "cuda")
    torch.manual_seed(seed)
    model.llm_expert.train()
    batches = policy_batches(positive, updates, batch, seed=seed, initial=len(blocks) == 1)
    try:
        for step, (indices, codes) in enumerate(batches, 1):
            selected = [(refs[j][0], code, refs[j][1]) for j, code in zip(indices, codes, strict=True)]
            kv, pad = [torch.stack([b[k][c, j] for b, c, j in selected]).to(device) for k in ("bank", "pad")]
            ids = torch.tensor(indices, device=device)
            states, actions, valid = [t.index_select(0, ids) for t in tensors]
            opt.zero_grad(set_to_none=True)
            loss = flow_matching(model, kv, states, pad, actions, valid)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
            rate = schedule(step, updates, lr)
            opt.param_groups[0]["lr"] = rate
            opt.step()
            log(dict(step=step, indices=indices, codes=codes, loss=loss.item(), grad=norm.item(), lr=rate))
    finally:
        opt.zero_grad(set_to_none=True)
        model.eval().requires_grad_(False)
    return opt


def pack_episodes(episodes, norm, task, *, demo):
    """Pair measured observations at t with commands on LeRobot rows t+1 to t+horizon."""
    from .runner import encode_actions

    rows, images, states, actions, valid = [], [], [], [], []
    for seed, success, steps, ep in episodes:
        task.reward(steps, success)
        ticks = ep["ticks"]
        starts = torch.arange(0, steps, task.horizon)
        idx = torch.searchsorted(ticks, starts)
        if (not len(ticks) or idx[-1] >= len(ticks) or not torch.equal(ticks[idx], starts)
                or "states" not in ep or len(ep["states"]) != len(ticks) or len(ep["images"]) != len(ticks)):
            raise ValueError("Each action window must start on a measured observation with state")
        command = ep["commands"]
        if command.shape != (steps, 16) or not command.isfinite().all():
            raise ValueError("Invalid command sequence")
        rows.append(dict(seed=seed, success=success, steps=steps, demo=demo))
        for j, chunk in zip(idx.tolist(), command.split(task.horizon), strict=True):
            images.append(ep["images"][j])
            states.append(ep["states"][j])
            actions.append(torch.nn.functional.pad(chunk, (0, 0, 0, task.horizon-len(chunk))))
            valid.append(torch.arange(task.horizon) < len(chunk))
    if not rows:
        raise ValueError("No complete episodes")
    q = torch.stack(states)
    y, mask = encode_actions(q, torch.stack(actions), torch.stack(valid), norm, task.horizon, 32)
    if q.shape[1:] != (16,) or not q.isfinite().all() or not y.isfinite().all():
        raise ValueError("Invalid observation or normalization")
    return dict(rows=rows, q=q, actions=y, valid=mask), torch.stack(images)


@torch.no_grad()
def cache_prefixes(actor, block, images, *, batch=6, storage=None):
    """Evaluate all three instruction variants once, without an advantage hint for V."""
    from fluxvla.engines.utils.model_utils import make_att_2d_masks
    from .best import conditioned
    from .features import pool_prefix

    model = actor.model
    task = actor.instruction
    n = len(images)
    if len(block["q"]) != n or not n or batch < 1 or model.training:
        raise ValueError("Expected an evaluation model and one observation per window")
    masks, representations, states = [], [], []
    for code, text in enumerate((conditioned(task, False), conditioned(task, True), task)):
        pads = []
        for i in range(0, n, batch):
            rgb = images[i:i+batch]
            obs = dict(states=block["q"][i:i+batch], main_images=rgb[:, 0],
                       wrist_images=rgb[:, 1:], task_descriptions=[text]*len(rgb))
            data = {k: v.to(actor.device).contiguous() for k, v in actor.adapter(obs).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prefix, mask, att = model.embed_prefix(data["images"], data["lang_tokens"],
                                                       data["img_masks"], data["lang_masks"])
                model.llm_backbone.config._attn_implementation = model.attention_implementation
                out = model.llm_backbone(
                    inputs_embeds=model._cast_gemma_input(prefix),
                    attention_mask=model._prepare_attention_masks_4d(make_att_2d_masks(mask, att)),
                    position_ids=mask.cumsum(1)-1, use_cache=True, past_key_values=None)
                kv = torch.stack([x for layer in out.past_key_values.layers for x in (layer.keys, layer.values)], 1)
                if code == 2:
                    h = pool_prefix(out.last_hidden_state, mask, data["lang_tokens"].shape[1])
                    representations.append(h.cpu())
                    states.append(data["states"].cpu())
            if not code and not i:
                shape = (3, n, *kv.shape[1:])
                if storage is None:
                    bank = torch.empty(shape, dtype=torch.bfloat16)
                else:
                    import math
                    import os

                    size = math.prod(shape)
                    with storage.open("xb") as stream:
                        os.posix_fallocate(stream.fileno(), 0, size * 2)
                    bank = torch.from_file(str(storage), shared=True, size=size, dtype=torch.bfloat16).view(shape)
            bank[code, i:i+len(rgb)].copy_(kv)
            pads.append(mask.cpu())
        masks.append(torch.cat(pads))
    if torch.equal(bank[0, 0], bank[1, 0]) or torch.equal(bank[1, 0], bank[2, 0]):
        raise ValueError("Advantage conditions collapsed during tokenization")
    block.update(pad=torch.stack(masks), states=torch.cat(states), vision=torch.cat(representations), bank=bank)
    return block
