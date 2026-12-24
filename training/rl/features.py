"""Aggregate frozen camera and language embeddings for the value model."""

import torch


def pool_prefix(hidden, mask, text_length):
    """Keep three spatially distinct camera groups and one unpadded language group."""
    images = hidden.size(1) - text_length
    if images <= 0 or images % 3 or text_length <= 0 or hidden.shape[:2] != mask.shape:
        raise ValueError("Expected three equally sized camera groups and a text suffix")
    tokens = (images // 3,) * 3 + (text_length,)
    pooled = []
    for block, valid in zip(hidden.split(tokens, dim=1), mask.split(tokens, dim=1), strict=True):
        count = valid.sum(1, keepdim=True)
        if (count == 0).any():
            raise ValueError("Missing camera or instruction")
        pooled.append(block.float().masked_fill(~valid.bool().unsqueeze(2), 0.).sum(1) / count)
    return torch.cat(pooled, dim=1)
