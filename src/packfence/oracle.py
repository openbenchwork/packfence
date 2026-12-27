"""Independent segment-based mathematical oracle.

This module deliberately does not import PyTorch or Transformers. It computes
the expected effective attention connectivity directly from the declared
segment boundaries and the attention/mask/position semantics described in the
Transformers 4.57.1 padding-free documentation and masking implementation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .spec import LayoutSpec, segment_ids


def _declared_ids(spec: LayoutSpec) -> np.ndarray:
    return np.asarray(segment_ids(spec.segments), dtype=np.int64)


def _window_ok(spec: LayoutSpec, q: np.ndarray, k: np.ndarray) -> np.ndarray:
    if spec.attention_type == "sliding_window":
        if spec.sliding_window is None:
            raise ValueError("sliding_window attention requires sliding_window")
        return (q - k) < int(spec.sliding_window)
    return np.ones(np.broadcast_shapes(q.shape, k.shape), dtype=bool)


def oracle_effective_mask(spec: LayoutSpec) -> np.ndarray:
    """Return the mathematically effective [L, L] bool attention mask.

    Semantics:
      * An explicit 4D block mask is used as supplied (here: the intended
        block-diagonal causal/sliding mask built from the declared segments).
      * If a 2D attention mask is added, packed-boundary inference from
        position ids is disabled, so the whole packed row is one segment.
      * With no attention mask, boundaries are inferred from position-id
        resets (diff != 1). Reset positions reproduce the declared segments;
        monotonic positions or omitted positions yield one segment.
      * An allowed edge is (same effective segment) AND causal (k <= q) AND
        inside the sliding window if configured.
    """
    L = spec.sequence_length
    q = np.arange(L)[:, None]
    k = np.arange(L)[None, :]
    declared = _declared_ids(spec)

    base = (k <= q) & _window_ok(spec, q, k)

    if spec.attention_mask_mode in ("explicit_block_4d", "explicit_block_4d_additive"):
        same = declared[:, None] == declared[None, :]
        return base & same

    # Effective segment ids after mask/position handling.
    if spec.attention_mask_mode == "all_ones":
        eff = np.zeros(L, dtype=np.int64)
    elif spec.attention_mask_mode == "none":
        if spec.position_mode == "reset":
            eff = declared
        elif spec.position_mode in ("monotonic", "none"):
            eff = np.zeros(L, dtype=np.int64)
        else:
            raise ValueError(f"unknown position_mode: {spec.position_mode}")
    else:
        raise ValueError(f"unknown attention_mask_mode: {spec.attention_mask_mode}")

    same = eff[:, None] == eff[None, :]
    return base & same


def oracle_intended_mask(spec: LayoutSpec) -> np.ndarray:
    """The policy mask: declared examples isolated, causal/window preserved."""
    L = spec.sequence_length
    q = np.arange(L)[:, None]
    k = np.arange(L)[None, :]
    declared = _declared_ids(spec)
    return (k <= q) & _window_ok(spec, q, k) & (declared[:, None] == declared[None, :])


def oracle_verdict(spec: LayoutSpec) -> dict[str, Any]:
    effective = oracle_effective_mask(spec)
    intended = oracle_intended_mask(spec)
    declared = _declared_ids(spec)
    L = spec.sequence_length
    forbidden = effective & (declared[:, None] != declared[None, :])
    forbidden_count = int(forbidden.sum())
    extra = effective & ~intended
    permitted = intended
    return {
        "verdict": "LEAK" if forbidden_count > 0 else "SAFE",
        "sequence_length": L,
        "forbidden_edge_count": forbidden_count,
        "extra_allowed_edge_count": int(extra.sum()),
        "permitted_edge_count": int(permitted.sum()),
        "effective_mask": effective,
        "intended_mask": intended,
    }
