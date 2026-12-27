"""Layout specification and shared constants."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

VERDICT_SAFE = "SAFE"
VERDICT_LEAK = "LEAK"
VERDICT_UNKNOWN = "UNKNOWN"

ATTENTION_TYPES = ("causal", "sliding_window")
POSITION_MODES = ("reset", "monotonic", "none")
MASK_MODES = ("none", "all_ones", "explicit_block_4d", "explicit_block_4d_additive")
SUPPORTED_IMPLS = ("sdpa", "eager")


@dataclass(frozen=True)
class LayoutSpec:
    """Description of one packed single-row training example layout.

    segments: declared example lengths in tokens (sum is the packed length).
    attention_type: "causal" or "sliding_window".
    sliding_window: window size when attention_type == "sliding_window".
    attn_implementation: Transformers attention implementation selected.
    position_mode: "reset" (per-example resetting positions, as produced by
        DataCollatorWithFlattening), "monotonic" (no resets) or "none".
    attention_mask_mode: "none", "all_ones" (2D all-ones attention mask) or an
        explicit 4D block-diagonal mask built from the declared segments.
    hybrid_attention: non-None marks an unprobed hybrid attention path.
    device: "cpu" is supported; anything else is UNKNOWN.
    """

    segments: tuple[int, ...]
    attention_type: str = "causal"
    sliding_window: int | None = None
    attn_implementation: str = "sdpa"
    position_mode: str = "reset"
    attention_mask_mode: str = "none"
    hybrid_attention: str | None = None
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError("segments must be non-empty")
        if any((not isinstance(n, int)) or n <= 0 for n in self.segments):
            raise ValueError(f"segment lengths must be positive integers: {self.segments}")

    @property
    def sequence_length(self) -> int:
        return int(sum(self.segments))

    def with_changes(self, **changes: Any) -> LayoutSpec:
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["segments"] = list(self.segments)
        return d


def normalize_segments(segments: Any) -> tuple[int, ...]:
    return tuple(int(n) for n in segments)


def segment_ids(segments: tuple[int, ...] | list[int]) -> list[int]:
    ids: list[int] = []
    for idx, length in enumerate(segments):
        ids.extend([idx] * int(length))
    return ids
