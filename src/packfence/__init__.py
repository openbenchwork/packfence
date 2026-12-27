"""PackFence: token-to-token attention reachability for packed training examples.

Given declared packing boundaries and the attention configuration actually
selected by a training pipeline, PackFence reconstructs the effective attention
connectivity with the pinned Transformers masking utilities, verifies it
numerically with PyTorch CPU scaled-dot-product attention (SDPA) on synthetic
Q/K/V, reports forbidden token-to-token influence, and verifies block-diagonal
or metadata repairs. Unsupported kernels and unprobed hybrid paths return
explicit ``UNKNOWN`` verdicts.
"""

from .analyzer import (
    AnalysisResult,
    analyze_collator_output,
    analyze_layout,
    infer_segments_from_batch,
    repair_layout,
    supported_reasons,
)
from .oracle import oracle_effective_mask, oracle_verdict
from .spec import (
    VERDICT_LEAK,
    VERDICT_SAFE,
    VERDICT_UNKNOWN,
    LayoutSpec,
)

__version__ = "0.1.0"

__all__ = [
    "VERDICT_LEAK",
    "VERDICT_SAFE",
    "VERDICT_UNKNOWN",
    "AnalysisResult",
    "LayoutSpec",
    "analyze_collator_output",
    "analyze_layout",
    "infer_segments_from_batch",
    "oracle_effective_mask",
    "oracle_verdict",
    "repair_layout",
    "supported_reasons",
]
