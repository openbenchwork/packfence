"""Reconstruct effective packed-attention connectivity with real Transformers
masking utilities and verify numerically with PyTorch CPU SDPA.

Supported paths (CPU, pinned Transformers 4.57.1 + PyTorch 2.7.1):
  * attn implementation ``sdpa`` and ``eager`` via
    ``transformers.masking_utils.create_causal_mask`` /
    ``create_sliding_window_causal_mask``;
  * ``DataCollatorWithFlattening`` output and custom collator adapters;
  * causal and sliding-window masks;
  * reset/monotonic/omitted position ids, no 2D attention mask, an added
    all-ones 2D attention mask, or an explicit 4D block mask.

Everything else (GPU-only kernels, unprobed hybrid paths, non-CPU devices,
invalid 4D/eager mask combinations) returns ``UNKNOWN`` and never a
``SAFE``/``LEAK`` certificate.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from transformers import DataCollatorWithFlattening, PretrainedConfig
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from .spec import (
    ATTENTION_TYPES,
    MASK_MODES,
    POSITION_MODES,
    SUPPORTED_IMPLS,
    VERDICT_LEAK,
    VERDICT_SAFE,
    VERDICT_UNKNOWN,
    LayoutSpec,
    segment_ids,
)

HEADS = 2
HEAD_DIM = 8
NUMERICAL_TOL = 1e-4


# ---------------------------------------------------------------------------
# Small helpers


def _round(x: float, digits: int = 6) -> float:
    v = round(float(x), digits)
    return 0.0 if v == 0 else v


def _stable_ints(seed_parts: Any) -> int:
    h = hashlib.sha256(repr(seed_parts).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def build_qkv(
    segments: tuple[int, ...] | list[int],
    heads: int = HEADS,
    head_dim: int = HEAD_DIM,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic synthetic Q/K/V independent of mask/position variants."""
    L = int(sum(segments))
    g = torch.Generator(device="cpu")
    g.manual_seed(_stable_ints(tuple(segments)))
    # float64 keeps synthetic attention numerically stable and byte-reproducible
    # across CPU microarchitectures/BLAS kernels (float32 SDPA differed at ~1e-6).
    q = torch.randn(1, heads, L, head_dim, generator=g, dtype=torch.float64)
    k = torch.randn(1, heads, L, head_dim, generator=g, dtype=torch.float64)
    v = torch.randn(1, heads, L, head_dim, generator=g, dtype=torch.float64)
    return q, k, v


def intended_mask_torch(
    segments: tuple[int, ...] | list[int],
    attention_type: str,
    sliding_window: int | None,
) -> torch.Tensor:
    """Declared policy mask: same segment, causal, and inside window."""
    L = int(sum(segments))
    ids = torch.tensor(segment_ids(segments), dtype=torch.long)
    q = torch.arange(L)[:, None]
    k = torch.arange(L)[None, :]
    allowed = (k <= q) & (ids[:, None] == ids[None, :])
    if attention_type == "sliding_window":
        if sliding_window is None:
            raise ValueError("sliding_window attention requires sliding_window")
        allowed &= (q - k) < int(sliding_window)
    return allowed


def _block_mask_torch(segments: tuple[int, ...], attention_type: str, window: int | None) -> torch.Tensor:
    return intended_mask_torch(segments, attention_type, window)


def _additive_from_bool(allowed: torch.Tensor) -> torch.Tensor:
    # float64 matches the synthetic Q/K/V dtype so additive masks are never mixed
    # with float32 SDPA internals (which broke large finite-min masks).
    min_dtype = torch.finfo(torch.float64).min
    m = torch.where(allowed, torch.tensor(0.0, dtype=torch.float64), torch.tensor(min_dtype, dtype=torch.float64))
    return m[None, None, :, :]


def _collator_batch(segments: tuple[int, ...]) -> dict[str, torch.Tensor]:
    features = []
    base = 100
    for i, n in enumerate(segments):
        features.append({"input_ids": list(range(base + i * 1000, base + i * 1000 + int(n)))})
    collator = DataCollatorWithFlattening(return_tensors="pt", return_position_ids=True, return_seq_idx=True)
    return collator(features)


# ---------------------------------------------------------------------------
# Supported / unsupported gate


def supported_reasons(spec: LayoutSpec) -> list[str]:
    """Return reasons why a layout cannot be certified locally (empty = supported)."""
    reasons: list[str] = []
    if spec.attn_implementation not in SUPPORTED_IMPLS:
        reasons.append(
            f"attention implementation '{spec.attn_implementation}' is not probed on CPU "
            f"(locally certified: {', '.join(SUPPORTED_IMPLS)})"
        )
    if spec.hybrid_attention is not None:
        reasons.append(f"hybrid attention path '{spec.hybrid_attention}' is unprobed")
    if spec.device != "cpu":
        reasons.append(f"device '{spec.device}' is not CPU; GPU kernels cannot be certified")
    if spec.attention_type not in ATTENTION_TYPES:
        reasons.append(f"unsupported attention type '{spec.attention_type}'")
    if spec.attention_type == "sliding_window" and (
        spec.sliding_window is None or int(spec.sliding_window) <= 0
    ):
        reasons.append("sliding_window attention requires a positive integer sliding_window")
    if spec.position_mode not in POSITION_MODES:
        reasons.append(f"unsupported position mode '{spec.position_mode}'")
    if spec.attention_mask_mode not in MASK_MODES:
        reasons.append(f"unsupported attention mask mode '{spec.attention_mask_mode}'")
    return reasons


# ---------------------------------------------------------------------------
# Result object


@dataclass
class AnalysisResult:
    verdict: str
    verdict_kind: str = "certified"
    reasons: list[str] = field(default_factory=list)
    spec: dict[str, Any] = field(default_factory=dict)
    sequence_length: int = 0
    num_segments: int = 0
    segments: list[int] = field(default_factory=list)
    transformers_mask_kind: str = ""
    forbidden_edge_count: int = 0
    forbidden_influence: float = 0.0
    max_forbidden_weight: float = 0.0
    cross_example_activation_change: float = 0.0
    numerical_max_abs_error: float = 0.0
    numerical_verified: bool = False
    offending_pairs: list[dict[str, Any]] = field(default_factory=list)
    offending_pair_total: int = 0
    segment_pair_counts: dict[str, int] = field(default_factory=dict)
    affected_segments: list[int] = field(default_factory=list)
    affected_source_segments: list[int] = field(default_factory=list)
    affected_tokens: int = 0
    fraction_of_tokens_affected: float = 0.0
    permitted_edge_count: int = 0
    permitted_edges_present: int = 0
    extra_allowed_edge_count: int = 0
    recommendation: list[dict[str, Any]] = field(default_factory=list)
    certified: bool = True
    effective_mask: torch.Tensor | None = field(default=None, repr=False)
    sdpa_output: torch.Tensor | None = field(default=None, repr=False)
    heatmap: torch.Tensor | None = field(default=None, repr=False)

    @classmethod
    def unknown(cls, spec_dict: dict[str, Any], reasons: list[str]) -> AnalysisResult:
        return cls(
            verdict=VERDICT_UNKNOWN,
            verdict_kind="unsupported",
            reasons=list(reasons),
            spec=spec_dict,
            certified=False,
        )

    def to_dict(self, include_heatmap: bool = False) -> dict[str, Any]:
        d = asdict(self)
        d.pop("effective_mask", None)
        d.pop("sdpa_output", None)
        d.pop("heatmap", None)
        d["forbidden_influence"] = _round(self.forbidden_influence)
        d["max_forbidden_weight"] = _round(self.max_forbidden_weight)
        d["cross_example_activation_change"] = _round(self.cross_example_activation_change)
        d["numerical_max_abs_error"] = _round(self.numerical_max_abs_error)
        d["fraction_of_tokens_affected"] = _round(self.fraction_of_tokens_affected)
        if include_heatmap:
            if self.heatmap is None:
                d["heatmap"] = None
            else:
                d["heatmap"] = [[_round(v, 6) for v in row] for row in self.heatmap.tolist()]
        return d


# ---------------------------------------------------------------------------
# Input resolution


@dataclass
class ResolvedInputs:
    segments: tuple[int, ...]
    position_ids: torch.Tensor | None
    attention_mask: torch.Tensor | None
    attention_type: str
    sliding_window: int | None
    attn_implementation: str


def resolve_layout(spec: LayoutSpec) -> ResolvedInputs:
    """Build real DataCollatorWithFlattening output and apply layout options."""
    batch = _collator_batch(spec.segments)
    L = spec.sequence_length
    if spec.position_mode == "reset":
        position_ids: torch.Tensor | None = batch["position_ids"]
    elif spec.position_mode == "monotonic":
        position_ids = torch.arange(L, dtype=torch.int64)[None, :]
    else:
        position_ids = None

    mode = spec.attention_mask_mode
    if mode == "none":
        attention_mask: torch.Tensor | None = None
    elif mode == "all_ones":
        attention_mask = torch.ones((1, L), dtype=torch.int64)
    elif mode in ("explicit_block_4d", "explicit_block_4d_additive"):
        allowed = _block_mask_torch(spec.segments, spec.attention_type, spec.sliding_window)
        additive = mode == "explicit_block_4d_additive" or spec.attn_implementation == "eager"
        if additive:
            attention_mask = _additive_from_bool(allowed)
        else:
            attention_mask = allowed[None, None, :, :]
    else:  # pragma: no cover - guarded by supported_reasons
        raise ValueError(f"unsupported attention mask mode: {mode}")

    return ResolvedInputs(
        segments=spec.segments,
        position_ids=position_ids,
        attention_mask=attention_mask,
        attention_type=spec.attention_type,
        sliding_window=spec.sliding_window,
        attn_implementation=spec.attn_implementation,
    )


def infer_segments_from_batch(batch: dict[str, Any]) -> tuple[int, ...]:
    """Infer declared segment lengths from metadata emitted by a collator.

    Priority: explicit ``segments`` -> ``seq_idx`` runs -> position-id reset
    boundaries. A user collator with monotonic positions must provide
    ``segments`` (or a custom adapter returning ``segments``/``seq_idx``).
    """
    if "segments" in batch and batch["segments"] is not None:
        segs = batch["segments"]
        if isinstance(segs, torch.Tensor):
            segs = segs.flatten().tolist()
        return tuple(int(x) for x in segs)

    if "seq_idx" in batch and batch["seq_idx"] is not None:
        seq_idx = torch.as_tensor(batch["seq_idx"]).flatten().tolist()
        segs: list[int] = []
        prev = None
        for value in seq_idx:
            if value != prev:
                segs.append(1)
                prev = value
            else:
                segs[-1] += 1
        return tuple(segs)

    if batch.get("position_ids") is not None:
        pos = torch.as_tensor(batch["position_ids"]).flatten().tolist()
        if not pos:
            raise ValueError("empty position_ids")
        segs = [1]
        for prev, cur in zip(pos[:-1], pos[1:], strict=False):
            if cur - prev != 1:
                segs.append(1)
            else:
                segs[-1] += 1
        return tuple(segs)

    raise ValueError(
        "cannot infer declared example boundaries: pass segments=, or emit seq_idx / "
        "resetting position_ids from the collator (or use an adapter returning segments)"
    )


def _normalize_batch(batch: dict[str, Any], adapter: Callable[[dict[str, Any]], dict[str, Any]] | None) -> dict[str, Any]:
    if adapter is not None:
        batch = adapter(batch)
    if not isinstance(batch, dict):
        raise ValueError("collator output/adapter must be a dict")
    out: dict[str, Any] = {}
    for key, value in batch.items():
        if value is None:
            out[key] = None
        elif key in ("input_ids", "position_ids", "attention_mask", "seq_idx"):
            t = torch.as_tensor(value)
            out[key] = t
        elif key == "segments":
            if isinstance(value, torch.Tensor):
                out[key] = [int(x) for x in value.flatten().tolist()]
            else:
                out[key] = [int(x) for x in value]
        else:
            out[key] = value
    return out


def _length_of_batch(batch: dict[str, Any]) -> int:
    for key in ("input_ids", "position_ids", "attention_mask", "seq_idx"):
        if batch.get(key) is not None:
            t = torch.as_tensor(batch[key])
            if key == "attention_mask" and t.ndim == 4:
                return int(t.shape[-1])
            if t.ndim >= 1:
                return int(t.shape[-1])
    if batch.get("segments") is not None:
        return int(sum(batch["segments"]))
    raise ValueError("collator output has no token dimension")


# ---------------------------------------------------------------------------
# Transformers mask reconstruction + SDPA verification


def _config_for(resolved: ResolvedInputs) -> PretrainedConfig:
    config = PretrainedConfig()
    config._attn_implementation = resolved.attn_implementation
    if resolved.attention_type == "sliding_window":
        config.sliding_window = int(resolved.sliding_window)  # type: ignore[arg-type]
    return config


def _extract_allowed(
    raw: torch.Tensor | None,
    L: int,
    attn_implementation: str,
) -> tuple[torch.Tensor, torch.Tensor | None, bool, str]:
    """Return (allowed[L,L] bool, sdpa_mask, sdpa_is_causal, kind)."""
    if raw is None:
        allowed = torch.tril(torch.ones((L, L), dtype=torch.bool))
        return allowed, None, True, "transformers_returned_none_is_causal"

    if not isinstance(raw, torch.Tensor) or raw.ndim != 4:
        raise ValueError(f"unexpected mask from Transformers: {type(raw)}")
    if raw.shape[1] != 1 or raw.shape[2] != L or raw.shape[3] != L:
        raise ValueError(f"unsupported mask shape from Transformers: {tuple(raw.shape)}")

    if raw.dtype == torch.bool:
        if attn_implementation == "eager":
            raise ValueError("4D bool attention mask cannot be added by eager attention (needs additive float mask)")
        allowed = raw[0, 0].to(torch.bool).clone()
        return allowed, raw, False, "transformers_bool_4d"

    if raw.is_floating_point():
        finite_min = torch.finfo(raw.dtype).min
        allowed = raw[0, 0] > finite_min / 2
        return allowed, raw, False, "transformers_additive_4d"

    raise ValueError(f"unsupported mask dtype from Transformers: {raw.dtype}")


def _sdpa_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sdpa_mask: torch.Tensor | None,
    is_causal: bool,
) -> torch.Tensor:
    if sdpa_mask is not None and sdpa_mask.is_floating_point() and sdpa_mask.dtype != q.dtype:
        sdpa_mask = sdpa_mask.to(q.dtype)
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=sdpa_mask,
        dropout_p=0.0,
        is_causal=is_causal,
    )


def _manual_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    allowed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = q.shape[-1]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
    scores = scores.masked_fill(~allowed[None, None, :, :], float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = weights @ v
    return out, weights


def _recommendation(spec: LayoutSpec | None, verdict: str, mask_kind: str) -> list[dict[str, Any]]:
    if verdict == VERDICT_UNKNOWN:
        return []
    if verdict == VERDICT_SAFE:
        return [
            {
                "strategy": "none",
                "description": "Effective attention already isolates the declared examples.",
                "applicable": True,
            }
        ]
    recs: list[dict[str, Any]] = [
        {
            "strategy": "explicit_block_diagonal_4d_mask",
            "description": (
                "Pass a 4D block-diagonal mask built from the declared segment boundaries "
                "(bool for SDPA, additive float for eager); verified by repair_layout()."
            ),
            "applicable": True,
        }
    ]
    if spec is not None and spec.attention_mask_mode == "all_ones":
        recs.append(
            {
                "strategy": "remove_2d_attention_mask",
                "description": (
                    "Drop the added all-ones 2D attention mask (pass attention_mask=None) together "
                    "with resetting position_ids so Transformers packing detection applies."
                ),
                "applicable": True,
            }
        )
    if spec is not None and spec.position_mode in ("monotonic", "none"):
        recs.append(
            {
                "strategy": "reset_position_ids",
                "description": (
                    "Emit per-example resetting position_ids (DataCollatorWithFlattening default) "
                    "and pass attention_mask=None so packed boundaries are inferred."
                ),
                "applicable": True,
            }
        )
    return recs


def _analyze_resolved(resolved: ResolvedInputs, spec_for_report: LayoutSpec) -> AnalysisResult:
    spec_dict = spec_for_report.to_dict()
    reasons = supported_reasons(spec_for_report)
    if reasons:
        return AnalysisResult.unknown(spec_dict, reasons)

    segments = tuple(resolved.segments)
    L = int(sum(segments))
    config = _config_for(resolved)
    embeds = torch.zeros((1, L, HEAD_DIM), dtype=torch.float64)
    cache_position = torch.arange(L, dtype=torch.long)

    try:
        if resolved.attention_type == "causal":
            raw_mask = create_causal_mask(
                config,
                embeds,
                resolved.attention_mask,
                cache_position,
                None,
                position_ids=resolved.position_ids,
            )
        else:
            raw_mask = create_sliding_window_causal_mask(
                config,
                embeds,
                resolved.attention_mask,
                cache_position,
                None,
                position_ids=resolved.position_ids,
            )
        allowed, sdpa_mask, sdpa_is_causal, mask_kind = _extract_allowed(
            raw_mask, L, resolved.attn_implementation
        )
    except Exception as exc:  # transform errors -> explicit UNKNOWN, never SAFE
        return AnalysisResult.unknown(spec_dict, [f"Transformers mask reconstruction failed: {exc}"])

    if not bool(allowed.any(dim=-1).all()):
        return AnalysisResult.unknown(
            spec_dict, ["effective mask leaves at least one query token with no visible key"]
        )

    q, k, v = build_qkv(segments)
    try:
        out = _sdpa_forward(q, k, v, sdpa_mask, sdpa_is_causal)
        manual_out, weights = _manual_attention(q, k, v, allowed)
    except Exception as exc:
        return AnalysisResult.unknown(spec_dict, [f"PyTorch CPU SDPA verification failed: {exc}"])

    if not bool(torch.isfinite(out).all()):
        return AnalysisResult.unknown(spec_dict, ["PyTorch CPU SDPA output contains non-finite values"])

    numerical_error = float((out - manual_out).abs().max().item())
    numerical_verified = numerical_error < NUMERICAL_TOL
    if not numerical_verified:
        return AnalysisResult.unknown(
            spec_dict,
            [f"SDPA output did not match reconstructed mask attention (max abs error {numerical_error:.3e})"],
        )

    declared = torch.tensor(segment_ids(segments), dtype=torch.long)
    intended = intended_mask_torch(segments, resolved.attention_type, resolved.sliding_window)
    forbidden = allowed & (declared[:, None] != declared[None, :])
    forbidden_count = int(forbidden.sum().item())
    extra = allowed & ~intended
    permitted_count = int(intended.sum().item())
    permitted_present = int((allowed & intended).sum().item())

    w_heads = weights.max(dim=1).values[0]  # [L, L]
    if forbidden_count > 0:
        forbidden_influence = float(w_heads[forbidden].max().item())
    else:
        forbidden_influence = 0.0

    # Enumerate forbidden pairs (top 20 by weight) and segment-pair counts.
    offending_pairs: list[dict[str, Any]] = []
    segment_pair_counts: Counter[tuple[int, int]] = Counter()
    if forbidden_count > 0:
        idx = torch.nonzero(forbidden, as_tuple=False)  # (q_idx, k_idx)
        w_vals = w_heads[idx[:, 0], idx[:, 1]]
        order = torch.argsort(w_vals, descending=True)
        top_n = min(20, int(idx.shape[0]))
        for rank in range(top_n):
            pos = int(order[rank].item())
            qi = int(idx[pos, 0].item())
            ki = int(idx[pos, 1].item())
            offending_pairs.append(
                {
                    "query_index": qi,
                    "key_index": ki,
                    "source_segment": int(declared[ki].item()),
                    "target_segment": int(declared[qi].item()),
                    "attention_weight": _round(float(w_vals[pos].item()), 6),
                }
            )
        src = declared[idx[:, 1]].tolist()
        dst = declared[idx[:, 0]].tolist()
        segment_pair_counts = Counter(zip(src, dst, strict=False))

    # Numerical cross-example influence witness: perturb V at the highest-weight
    # forbidden source token and measure SDPA output change at its target token.
    cross_example_change = 0.0
    if forbidden_count > 0:
        w_masked = torch.where(forbidden, w_heads, torch.full_like(w_heads, -1.0))
        flat = int(torch.argmax(w_masked).item())
        q_star, k_star = divmod(flat, L)
        delta = torch.tensor([1.0 if d % 2 == 0 else -1.0 for d in range(HEAD_DIM)], dtype=v.dtype)
        v_pert = v.clone()
        v_pert[:, :, k_star, :] += delta[None, None, :]
        try:
            out_pert = _sdpa_forward(q, k, v_pert, sdpa_mask, sdpa_is_causal)
            cross_example_change = float(
                (out_pert[:, :, q_star, :] - out[:, :, q_star, :]).abs().max().item()
            )
        except Exception as exc:
            return AnalysisResult.unknown(spec_dict, [f"SDPA perturbation verification failed: {exc}"])

    verdict = VERDICT_LEAK if forbidden_count > 0 else VERDICT_SAFE
    row_has_forbidden = forbidden.any(dim=1)
    affected_tokens = int(row_has_forbidden.sum().item())
    affected_segments = sorted({int(x) for x in declared[torch.nonzero(row_has_forbidden, as_tuple=False).flatten()].tolist()}) if forbidden_count else []
    affected_sources = sorted({int(x) for x in declared[torch.nonzero(forbidden.any(dim=0), as_tuple=False).flatten()].tolist()}) if forbidden_count else []
    segment_pair_counts_dict = {
        f"{src}->{dst}": int(count) for (src, dst), count in sorted(segment_pair_counts.items())
    }

    return AnalysisResult(
        verdict=verdict,
        verdict_kind="certified",
        reasons=[],
        spec=spec_dict,
        sequence_length=L,
        num_segments=len(segments),
        segments=list(segments),
        transformers_mask_kind=mask_kind,
        forbidden_edge_count=forbidden_count,
        forbidden_influence=forbidden_influence,
        max_forbidden_weight=forbidden_influence,
        cross_example_activation_change=cross_example_change,
        numerical_max_abs_error=numerical_error,
        numerical_verified=numerical_verified,
        offending_pairs=offending_pairs,
        offending_pair_total=forbidden_count,
        segment_pair_counts=segment_pair_counts_dict,
        affected_segments=affected_segments,
        affected_source_segments=affected_sources,
        affected_tokens=affected_tokens,
        fraction_of_tokens_affected=(affected_tokens / L) if L else 0.0,
        permitted_edge_count=permitted_count,
        permitted_edges_present=permitted_present,
        extra_allowed_edge_count=int(extra.sum().item()),
        recommendation=_recommendation(spec_for_report, verdict, mask_kind),
        certified=True,
        effective_mask=allowed,
        sdpa_output=out,
        heatmap=w_heads,
    )


# ---------------------------------------------------------------------------
# Public APIs


def analyze_layout(spec: LayoutSpec) -> AnalysisResult:
    """Analyze one declared layout/configuration through real Transformers + SDPA."""
    reasons = supported_reasons(spec)
    if reasons:
        return AnalysisResult.unknown(spec.to_dict(), reasons)
    resolved = resolve_layout(spec)
    return _analyze_resolved(resolved, spec)


def analyze_collator_output(
    batch: dict[str, Any],
    *,
    segments: tuple[int, ...] | list[int] | None = None,
    adapter: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    attention_type: str = "causal",
    sliding_window: int | None = None,
    attn_implementation: str = "sdpa",
    device: str = "cpu",
    hybrid_attention: str | None = None,
) -> AnalysisResult:
    """Analyze a user's actual collator output / attention configuration.

    ``batch`` may be the dict returned by Transformers
    ``DataCollatorWithFlattening`` (with ``position_ids``, optional ``seq_idx``,
    optional ``attention_mask``), or any dict normalized by a custom
    ``adapter``. Declared boundaries come from ``segments``, ``batch["segments"]``,
    ``seq_idx`` runs, or resetting position ids.
    """
    try:
        norm = _normalize_batch(batch, adapter)
        L = _length_of_batch(norm)
        if segments is None:
            segs = infer_segments_from_batch(norm)
        else:
            segs = tuple(int(x) for x in segments)
        if int(sum(segs)) != L:
            raise ValueError(f"declared segments sum to {sum(segs)}, but batch has {L} tokens")
        if "input_ids" in norm and norm["input_ids"] is not None and norm["input_ids"].ndim >= 2:
            if norm["input_ids"].shape[0] != 1:
                raise ValueError("only single-row packed batches (batch size 1) are supported")
        for key in ("position_ids", "seq_idx"):
            if norm.get(key) is not None and norm[key].ndim >= 2 and norm[key].shape[0] != 1:
                raise ValueError(f"only single-row packed batches are supported ({key} batch dim != 1)")

        attention_mask = norm.get("attention_mask")
        if attention_mask is not None and attention_mask.ndim not in (2, 4):
            raise ValueError("attention_mask must be 2D [1, L] or 4D [1, 1, L, L]")
        if attention_mask is not None and attention_mask.ndim == 4:
            if attention_mask.shape != (1, 1, L, L):
                raise ValueError(f"unsupported 4D attention_mask shape {tuple(attention_mask.shape)}")
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape != (1, L):
            raise ValueError(f"unsupported 2D attention_mask shape {tuple(attention_mask.shape)}")

        position_ids = norm.get("position_ids")
        if position_ids is not None:
            if position_ids.ndim == 1:
                position_ids = position_ids[None, :]
            if position_ids.shape != (1, L):
                raise ValueError(f"unsupported position_ids shape {tuple(position_ids.shape)}")

        if attention_mask is None:
            mask_mode = "none"
        elif attention_mask.ndim == 2:
            is_ones = bool(torch.all(attention_mask != 0).item())
            mask_mode = "all_ones" if is_ones else "provided_2d"
        else:
            mask_mode = "explicit_block_4d"
    except Exception as exc:
        return AnalysisResult.unknown({"source": "collator_output"}, [f"invalid collator output: {exc}"])

    if position_ids is None:
        position_mode = "none"
    else:
        pos = position_ids.flatten().tolist()
        boundaries = []
        offset = 0
        for n in segs[:-1]:
            offset += n
            boundaries.append((pos[offset - 1], pos[offset]))
        position_mode = "monotonic" if all((cur - prev) == 1 for prev, cur in boundaries) else "reset"

    spec = LayoutSpec(
        segments=segs,
        attention_type=attention_type,
        sliding_window=sliding_window,
        attn_implementation=attn_implementation,
        position_mode=position_mode if position_mode in POSITION_MODES else "reset",
        attention_mask_mode=mask_mode if mask_mode in MASK_MODES else "explicit_block_4d",
        hybrid_attention=hybrid_attention,
        device=device,
    )
    # User-supplied 4D bool masks are not additive for eager attention.
    if (
        attn_implementation == "eager"
        and attention_mask is not None
        and attention_mask.ndim == 4
        and attention_mask.dtype == torch.bool
    ):
        return AnalysisResult.unknown(
            spec.to_dict(),
            ["4D bool attention mask is not a valid additive mask for eager attention (would add 0/1, not mask)"],
        )
    reasons = supported_reasons(spec)
    if reasons:
        return AnalysisResult.unknown(spec.to_dict(), reasons)

    resolved = ResolvedInputs(
        segments=segs,
        position_ids=position_ids,
        attention_mask=attention_mask,
        attention_type=attention_type,
        sliding_window=sliding_window,
        attn_implementation=attn_implementation,
    )
    return _analyze_resolved(resolved, spec)


def _evaluate_repair_candidate(candidate: LayoutSpec) -> dict[str, Any]:
    result = analyze_layout(candidate)
    if result.verdict == VERDICT_UNKNOWN:
        return {
            "strategy_spec": candidate.to_dict(),
            "verified": False,
            "verdict": result.verdict,
            "reasons": result.reasons,
        }
    allowed = result.effective_mask
    assert allowed is not None
    intended = intended_mask_torch(candidate.segments, candidate.attention_type, candidate.sliding_window)
    permitted_losses = int((intended & ~allowed).sum().item())
    extra = int((allowed & ~intended).sum().item())

    # Numerical output equivalence against the independently built policy mask.
    q, k, v = build_qkv(candidate.segments)
    ref_out = F.scaled_dot_product_attention(q, k, v, attn_mask=intended[None, None, :, :], is_causal=False)
    out_diff = float((result.sdpa_output - ref_out).abs().max().item()) if result.sdpa_output is not None else float("inf")

    verified = (
        not result.reasons
        and result.numerical_verified
        and result.forbidden_edge_count == 0
        and extra == 0
        and permitted_losses == 0
        and result.forbidden_influence < 1e-6
        and result.cross_example_activation_change < 1e-6
        and out_diff < 1e-5
    )
    return {
        "strategy_spec": candidate.to_dict(),
        "verified": bool(verified),
        "verdict": result.verdict,
        "reasons": result.reasons,
        "forbidden_influence": _round(result.forbidden_influence),
        "cross_example_activation_change": _round(result.cross_example_activation_change),
        "permitted_edge_losses": permitted_losses,
        "extra_allowed_edge_count": extra,
        "permitted_edge_count": result.permitted_edge_count,
        "permitted_edges_present": result.permitted_edges_present,
        "numerical_output_max_diff_vs_intended": _round(out_diff),
        "numerical_verified": result.numerical_verified,
    }


def repair_layout(spec: LayoutSpec, strategy: str = "auto") -> dict[str, Any]:
    """Generate and numerically verify an isolation repair for a layout.

    Strategies:
      * ``explicit_block_4d_mask``: replace the mask with an explicit 4D
        block-diagonal causal/sliding mask built from declared segments
        (bool for SDPA, additive float for eager);
      * ``reset_position_ids``: reset position ids at declared boundaries and
        drop a 2D attention mask so Transformers packing detection applies;
      * ``auto`` (default): try explicit block mask, then metadata reset.
    """
    candidates: list[tuple[str, LayoutSpec]] = []
    if spec.attn_implementation in SUPPORTED_IMPLS and spec.device == "cpu" and spec.hybrid_attention is None:
        mask_mode = "explicit_block_4d_additive" if spec.attn_implementation == "eager" else "explicit_block_4d"
        if strategy in ("auto", "explicit_block_4d_mask"):
            candidates.append(("explicit_block_4d_mask", spec.with_changes(attention_mask_mode=mask_mode)))
        if strategy in ("auto", "reset_position_ids"):
            candidates.append(("reset_position_ids", spec.with_changes(position_mode="reset", attention_mask_mode="none")))
    if not candidates:
        return {
            "verified": False,
            "strategy_used": None,
            "reasons": ["unsupported layout: no locally verifiable repair strategy"],
            "candidates": [],
        }

    evaluated: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None
    for name, candidate in candidates:
        ev = _evaluate_repair_candidate(candidate)
        ev["strategy"] = name
        evaluated.append(ev)
        if ev["verified"] and chosen is None:
            chosen = ev

    base = {
        "verified": chosen is not None,
        "strategy_used": chosen["strategy"] if chosen else None,
        "candidates": evaluated,
    }
    if chosen is not None:
        base.update(
            {
                "forbidden_influence": chosen["forbidden_influence"],
                "cross_example_activation_change": chosen["cross_example_activation_change"],
                "permitted_edge_losses": chosen["permitted_edge_losses"],
                "extra_allowed_edge_count": chosen["extra_allowed_edge_count"],
                "permitted_edge_count": chosen["permitted_edge_count"],
                "permitted_edges_present": chosen["permitted_edges_present"],
                "numerical_output_max_diff_vs_intended": chosen["numerical_output_max_diff_vs_intended"],
                "strategy_spec": chosen["strategy_spec"],
            }
        )
    else:
        base.update(
            {
                "forbidden_influence": None,
                "permitted_edge_losses": None,
                "reasons": ["no candidate repair verified"],
            }
        )
    return base


def library_versions() -> dict[str, str]:
    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": str(bool(torch.cuda.is_available())),
        "device": "cpu",
    }
