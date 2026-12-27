"""Live analyzer tests through pinned Transformers 4.57.1 masking + PyTorch 2.7.1 CPU SDPA."""

from __future__ import annotations

import torch
import transformers
from transformers import DataCollatorWithFlattening

from packfence import (
    VERDICT_LEAK,
    VERDICT_SAFE,
    VERDICT_UNKNOWN,
    LayoutSpec,
    analyze_collator_output,
    analyze_layout,
    infer_segments_from_batch,
    repair_layout,
    supported_reasons,
)

pytestmark = __import__("pytest").mark.live


def test_pinned_framework_versions_and_cpu_only() -> None:
    assert transformers.__version__ == "4.57.1"
    assert torch.__version__.startswith("2.7.1")
    assert torch.cuda.is_available() is False


def test_safe_reset_positions_without_mask() -> None:
    result = analyze_layout(LayoutSpec(segments=(3, 4)))
    assert result.verdict == VERDICT_SAFE
    assert result.numerical_verified is True
    assert result.forbidden_edge_count == 0
    assert result.forbidden_influence == 0.0
    assert result.transformers_mask_kind in {"transformers_bool_4d", "transformers_additive_4d"}
    assert result.certified is True
    assert result.permitted_edges_present == result.permitted_edge_count
    assert result.heatmap is not None
    assert result.effective_mask is not None
    assert result.sdpa_output is not None


def test_all_ones_mask_leaks_cross_example() -> None:
    result = analyze_layout(LayoutSpec(segments=(3, 4), attention_mask_mode="all_ones"))
    assert result.verdict == VERDICT_LEAK
    assert result.forbidden_edge_count == 3 * 4
    assert result.forbidden_influence > 0.0
    assert result.cross_example_activation_change >= 1e-4
    assert result.affected_segments == [1]
    assert result.affected_source_segments == [0]
    assert result.offending_pairs
    assert result.offending_pairs[0]["attention_weight"] >= result.offending_pairs[-1]["attention_weight"]
    assert result.segment_pair_counts == {"0->1": 12}
    assert {r["strategy"] for r in result.recommendation} >= {
        "explicit_block_diagonal_4d_mask",
        "remove_2d_attention_mask",
    }


def test_monotonic_positions_leak_and_suggest_reset() -> None:
    result = analyze_layout(LayoutSpec(segments=(2, 5), position_mode="monotonic"))
    assert result.verdict == VERDICT_LEAK
    assert result.forbidden_edge_count == 2 * 5
    assert any(rec["strategy"] == "reset_position_ids" for rec in result.recommendation)


def test_none_positions_leak() -> None:
    result = analyze_layout(LayoutSpec(segments=(2, 3), position_mode="none"))
    assert result.verdict == VERDICT_LEAK
    assert result.forbidden_edge_count == 2 * 3


def test_explicit_block_mask_is_safe_for_sdpa_and_eager() -> None:
    for impl, mode in (
        ("sdpa", "explicit_block_4d"),
        ("eager", "explicit_block_4d_additive"),
        ("eager", "explicit_block_4d"),
    ):
        spec = LayoutSpec(segments=(2, 3, 2), attn_implementation=impl, attention_mask_mode=mode)
        result = analyze_layout(spec)
        assert result.reasons == []
        assert result.verdict == VERDICT_SAFE
        assert result.forbidden_edge_count == 0
        assert result.numerical_verified is True


def test_sliding_window_safe_under_reset_and_leaks_under_all_ones() -> None:
    safe = analyze_layout(
        LayoutSpec(segments=(2, 4), attention_type="sliding_window", sliding_window=2)
    )
    assert safe.verdict == VERDICT_SAFE
    assert safe.forbidden_edge_count == 0
    leak = analyze_layout(
        LayoutSpec(
            segments=(2, 4),
            attention_type="sliding_window",
            sliding_window=2,
            attention_mask_mode="all_ones",
        )
    )
    assert leak.verdict == VERDICT_LEAK
    assert leak.forbidden_edge_count > 0


def test_unknown_backends_and_hybrids_never_certify() -> None:
    cases = [
        LayoutSpec(segments=(2, 2), attn_implementation="flash_attention_2"),  # type: ignore[arg-type]
        LayoutSpec(segments=(2, 2), device="cuda"),
        LayoutSpec(segments=(2, 2), hybrid_attention="chunked_attention"),
        LayoutSpec(segments=(2, 2), attention_type="sliding_window", sliding_window=None),
    ]
    for spec in cases:
        assert supported_reasons(spec)
        result = analyze_layout(spec)
        assert result.verdict == VERDICT_UNKNOWN
        assert result.certified is False
        assert result.reasons
        assert result.effective_mask is None
        assert result.recommendation == []


def test_repair_layout_auto_verifies_block_mask_and_preserves_attention() -> None:
    spec = LayoutSpec(segments=(4, 4), attention_mask_mode="all_ones")
    rep = repair_layout(spec)
    assert rep["verified"] is True
    assert rep["strategy_used"] in {"explicit_block_4d_mask", "reset_position_ids"}
    assert rep["forbidden_influence"] == 0.0
    assert rep["permitted_edge_losses"] == 0
    assert rep["extra_allowed_edge_count"] == 0
    assert rep["permitted_edges_present"] == rep["permitted_edge_count"]
    repaired = LayoutSpec(segments=spec.segments, **{
        k: v for k, v in rep["strategy_spec"].items() if k != "segments"
    })
    assert analyze_layout(repaired).verdict == VERDICT_SAFE


def test_repair_reset_strategy_on_monotonic() -> None:
    spec = LayoutSpec(segments=(3, 2), position_mode="monotonic")
    rep = repair_layout(spec, strategy="reset_position_ids")
    assert rep["verified"] is True
    assert rep["strategy_used"] == "reset_position_ids"
    assert rep["permitted_edge_losses"] == 0


def test_repair_unsupported_is_explicitly_unverified() -> None:
    rep = repair_layout(LayoutSpec(segments=(2, 2), device="cuda"))
    assert rep["verified"] is False
    assert rep["strategy_used"] is None
    assert rep["reasons"]


def test_max_top_entries_and_heatmap_serialization() -> None:
    result = analyze_layout(LayoutSpec(segments=(2, 3), attention_mask_mode="all_ones"))
    payload = result.to_dict(include_heatmap=True)
    assert payload["verdict"] == VERDICT_LEAK
    assert payload["heatmap"] is not None
    assert len(payload["heatmap"]) == 5
    assert "effective_mask" not in payload
    assert "sdpa_output" not in payload
    no_heat = analyze_layout(LayoutSpec(segments=(2, 3))).to_dict()
    assert "heatmap" not in no_heat


def test_infer_segments_from_collator_and_from_adapter() -> None:
    features = [{"input_ids": list(range(10, 14))}, {"input_ids": list(range(20, 27))}]
    batch = DataCollatorWithFlattening(return_tensors="pt", return_position_ids=True, return_seq_idx=True)(
        features
    )
    assert infer_segments_from_batch(batch) == (4, 7)

    result = analyze_collator_output(
        batch,
        attention_type="causal",
        attn_implementation="sdpa",
    )
    assert result.verdict == VERDICT_SAFE
    assert result.segments == [4, 7]

    leak_batch = dict(batch)
    leak_batch["attention_mask"] = torch.ones((1, 11), dtype=torch.long)
    leak = analyze_collator_output(leak_batch)
    assert leak.verdict == VERDICT_LEAK
    assert leak.forbidden_edge_count == 4 * 7


def test_collator_output_custom_adapter_and_validation_errors() -> None:
    batch = {
        "tokens": torch.arange(6),
        "pos": torch.tensor([0, 1, 2, 0, 1, 2]),
    }

    def adapter(raw: dict) -> dict:
        return {
            "input_ids": raw["tokens"],
            "segments": [3, 3],
            "position_ids": raw["pos"],
        }

    result = analyze_collator_output(batch, adapter=adapter)
    assert result.verdict == VERDICT_SAFE
    assert result.segments == [3, 3]

    bad_sum = analyze_collator_output(batch, adapter=adapter, segments=[2, 2])
    assert bad_sum.verdict == VERDICT_UNKNOWN
    assert "sum" in " ".join(bad_sum.reasons)

    bad_batch = analyze_collator_output({"input_ids": torch.zeros((2, 3), dtype=torch.long)}, segments=[3])
    assert bad_batch.verdict == VERDICT_UNKNOWN
    assert "batch size 1" in " ".join(bad_batch.reasons)

    bool_eager = analyze_collator_output(
        {
            "input_ids": torch.arange(4),
            "segments": [2, 2],
            "attention_mask": torch.ones((1, 1, 4, 4), dtype=torch.bool),
        },
        attn_implementation="eager",
    )
    assert bool_eager.verdict == VERDICT_UNKNOWN
    assert "additive" in " ".join(bool_eager.reasons)

    no_boundaries = analyze_collator_output({"input_ids": torch.arange(4)}, segments=[2, 2])
    assert no_boundaries.verdict == VERDICT_LEAK  # no position resets or block mask isolate the segments


def test_collator_explicit_block_mask_safe() -> None:
    features = [{"input_ids": list(range(0, 3))}, {"input_ids": list(range(100, 102))}]
    batch = DataCollatorWithFlattening(return_tensors="pt", return_position_ids=True, return_seq_idx=True)(
        features
    )
    allowed = torch.zeros((5, 5), dtype=torch.bool)
    allowed[:3, :3] = torch.tril(torch.ones((3, 3), dtype=torch.bool))
    allowed[3:, 3:] = torch.tril(torch.ones((2, 2), dtype=torch.bool))
    batch["attention_mask"] = allowed[None, None, :, :]
    result = analyze_collator_output(batch)
    assert result.verdict == VERDICT_SAFE
    assert result.transformers_mask_kind == "transformers_bool_4d"
    assert result.forbidden_edge_count == 0
