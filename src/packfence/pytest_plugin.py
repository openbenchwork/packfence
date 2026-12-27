"""Pytest integration for PackFence.

Provides the ``packfence_analyze`` fixture and :func:`assert_isolated` helper so
test suites can assert that a declared packed layout isolates its examples under
the attention/mask configuration actually used by the training pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from .analyzer import AnalysisResult, analyze_layout
from .spec import VERDICT_SAFE, LayoutSpec


def assert_isolated(spec: LayoutSpec) -> AnalysisResult:
    """Assert that ``spec`` is certified SAFE (no cross-example influence).

    Raises AssertionError for LEAK or UNKNOWN results, including the observed
    forbidden edges/reasons so failures are actionable.
    """
    result = analyze_layout(spec)
    if result.verdict != VERDICT_SAFE:
        detail = "; ".join(result.reasons) if result.reasons else (
            f"{result.forbidden_edge_count} forbidden edges, "
            f"max influence {result.forbidden_influence:.6g}, "
            f"cross-example activation change {result.cross_example_activation_change:.6g}"
        )
        raise AssertionError(f"packed layout is not isolated: verdict={result.verdict} ({detail}) spec={spec.to_dict()}")
    return result


def assert_leaks(spec: LayoutSpec) -> AnalysisResult:
    """Assert that ``spec`` is certified LEAK with forbidden cross-example edges."""
    result = analyze_layout(spec)
    if result.verdict != "LEAK":
        raise AssertionError(
            f"expected LEAK but got verdict={result.verdict} reasons={result.reasons} spec={spec.to_dict()}"
        )
    return result


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "packfence: test asserts packed-attention isolation via the PackFence analyzer",
    )


@pytest.fixture
def packfence_analyze() -> Callable[[LayoutSpec], AnalysisResult]:
    """Fixture returning :func:`packfence.analyzer.analyze_layout`."""
    return analyze_layout


@pytest.fixture
def packfence_spec() -> Callable[..., LayoutSpec]:
    """Fixture returning the :class:`LayoutSpec` constructor."""

    def _make(**kwargs: Any) -> LayoutSpec:
        return LayoutSpec(**kwargs)

    return _make
