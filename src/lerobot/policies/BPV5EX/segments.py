"""Attention visibility for the two BPV5EX segments.

Linear attention mixes left to right, so these two segments are separate
forwards. The masks below are what the full-attention layers must implement,
and what a test can check without loading the language tower.

User segment order: system text, demonstration (Z), current observation,
proprioception, action. Query tokens are not in this segment.

Query segment order: demonstration (Z), then the 96 query slots. Queries see
every Z token and every query slot. Z does not see the query slots, and this
segment does not contain the current observation.
"""

from __future__ import annotations

import torch

USER_ROLES = ("system", "demo", "obs", "proprio", "action")
QUERY_ROLES = ("demo", "query")


def _spans(lengths: dict[str, int], roles: tuple[str, ...]) -> dict[str, slice]:
    spans = {}
    start = 0
    for role in roles:
        length = int(lengths.get(role, 0))
        if length < 0:
            raise ValueError(f"{role} length is {length}")
        spans[role] = slice(start, start + length)
        start += length
    return spans


def _causal_block(mask: torch.Tensor, span: slice) -> None:
    idx = torch.arange(mask.shape[0], device=mask.device)
    inside = (idx >= span.start) & (idx < span.stop)
    square = inside[:, None] & inside[None, :]
    causal = idx[:, None] >= idx[None, :]
    mask[square & ~causal] = False


def user_segment_mask(lengths: dict[str, int], *, device: torch.device | None = None) -> torch.Tensor:
    """Bool mask ``[query, key]``. True means the query position may read that key."""
    spans = _spans(lengths, USER_ROLES)
    total = spans["action"].stop
    mask = torch.zeros(total, total, dtype=torch.bool, device=device)
    idx = torch.arange(total, device=device)

    def mark(query: slice, key: slice, *, causal: bool) -> None:
        q = (idx >= query.start) & (idx < query.stop)
        k = (idx >= key.start) & (idx < key.stop)
        block = q[:, None] & k[None, :]
        if causal:
            block = block & (idx[:, None] >= idx[None, :])
        mask[block] = True

    mark(spans["system"], spans["system"], causal=True)
    mark(spans["demo"], spans["demo"], causal=True)
    for role in ("obs", "proprio"):
        mark(spans[role], spans["system"], causal=False)
        mark(spans[role], spans["demo"], causal=False)
        mark(spans[role], spans["obs"], causal=True)
    mark(spans["proprio"], spans["proprio"], causal=True)
    for role in ("system", "demo", "obs", "proprio"):
        mark(spans["action"], spans[role], causal=False)
    mark(spans["action"], spans["action"], causal=True)
    return mask


def query_segment_mask(lengths: dict[str, int], *, device: torch.device | None = None) -> torch.Tensor:
    """Bool mask for the training-only query segment. Queries are bidirectional."""
    spans = _spans(lengths, QUERY_ROLES)
    total = spans["query"].stop
    mask = torch.zeros(total, total, dtype=torch.bool, device=device)
    idx = torch.arange(total, device=device)
    demo = (idx >= spans["demo"].start) & (idx < spans["demo"].stop)
    query = (idx >= spans["query"].start) & (idx < spans["query"].stop)
    mask[demo[:, None] & demo[None, :] & (idx[:, None] >= idx[None, :])] = True
    mask[query[:, None] & (demo[None, :] | query[None, :])] = True
    return mask
