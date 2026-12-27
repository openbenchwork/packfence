"""Offline unit tests for layout specs and the independent NumPy oracle."""

from __future__ import annotations

import numpy as np
import pytest

from packfence.oracle import oracle_effective_mask, oracle_intended_mask, oracle_verdict
from packfence.spec import LayoutSpec, normalize_segments, segment_ids


def test_layout_spec_validation_and_properties() -> None:
    spec = LayoutSpec(segments=(2, 3))
    assert spec.sequence_length == 5
    assert spec.to_dict()["segments"] == [2, 3]
    with pytest.raises(ValueError):
        LayoutSpec(segments=())
    with pytest.raises(ValueError):
        LayoutSpec(segments=(2, 0))
    with pytest.raises(ValueError):
        LayoutSpec(segments=(2, -1))
    with pytest.raises(ValueError):
        LayoutSpec(segments=(2, 1.5))  # type: ignore[arg-type]


def test_with_changes_returns_new_spec() -> None:
    spec = LayoutSpec(segments=(2, 2))
    changed = spec.with_changes(attention_mask_mode="all_ones")
    assert spec.attention_mask_mode == "none"
    assert changed.attention_mask_mode == "all_ones"
    assert changed.segments == spec.segments


def test_segment_helpers() -> None:
    assert normalize_segments([2, "3"]) == (2, 3)  # type: ignore[list-item]
    assert segment_ids((2, 1, 2)) == [0, 0, 1, 2, 2]


def test_oracle_reset_no_mask_is_safe() -> None:
    spec = LayoutSpec(segments=(3, 4))
    effective = oracle_effective_mask(spec)
    intended = oracle_intended_mask(spec)
    assert np.array_equal(effective, intended)
    verdict = oracle_verdict(spec)
    assert verdict["verdict"] == "SAFE"
    assert verdict["forbidden_edge_count"] == 0
    assert verdict["permitted_edge_count"] == int(intended.sum())


def test_oracle_all_ones_and_monotonic_leak_across_boundary() -> None:
    for spec in (
        LayoutSpec(segments=(2, 3), attention_mask_mode="all_ones"),
        LayoutSpec(segments=(2, 3), position_mode="monotonic"),
        LayoutSpec(segments=(2, 3), position_mode="none"),
    ):
        verdict = oracle_verdict(spec)
        assert verdict["verdict"] == "LEAK"
        # Second segment's tokens can see every token of the first segment.
        assert verdict["forbidden_edge_count"] == 2 * 3
        effective = oracle_effective_mask(spec)
        assert bool(effective[2, 0]) and bool(effective[3, 1])


def test_oracle_explicit_block_mask_is_safe_for_both_encodings() -> None:
    for mode in ("explicit_block_4d", "explicit_block_4d_additive"):
        spec = LayoutSpec(segments=(2, 3, 2), attention_mask_mode=mode)
        assert oracle_verdict(spec)["verdict"] == "SAFE"
        assert np.array_equal(oracle_effective_mask(spec), oracle_intended_mask(spec))


def test_oracle_sliding_window_respects_window_and_segments() -> None:
    spec = LayoutSpec(segments=(2, 4), attention_type="sliding_window", sliding_window=2)
    effective = oracle_effective_mask(spec)
    assert np.array_equal(effective, oracle_intended_mask(spec))
    assert oracle_verdict(spec)["verdict"] == "SAFE"
    # Offset 3 attends to offset 2 (diff=1 < window) and itself inside segment 1.
    assert effective[3].tolist() == [False, False, True, True, False, False]
    assert effective[4].tolist() == [False, False, False, True, True, False]


def test_oracle_requires_window_for_sliding_window() -> None:
    with pytest.raises(ValueError):
        oracle_effective_mask(LayoutSpec(segments=(1, 1), attention_type="sliding_window"))


def test_oracle_rejects_unknown_modes() -> None:
    with pytest.raises(ValueError):
        oracle_effective_mask(LayoutSpec(segments=(1, 1), attention_mask_mode="bogus"))
    with pytest.raises(ValueError):
        oracle_effective_mask(LayoutSpec(segments=(1, 1), position_mode="bogus"))
