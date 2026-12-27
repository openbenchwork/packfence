"""CLI and pytest-plugin tests."""

from __future__ import annotations

import json

import pytest

from packfence import LayoutSpec
from packfence.cli import main
from packfence.pytest_plugin import assert_isolated, assert_leaks


def test_versions_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["versions"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["device"] == "cpu"
    assert data["cuda_available"] == "False"
    assert data["transformers"] == "4.57.1"
    assert data["torch"].startswith("2.7.1")


@pytest.mark.live
def test_analyze_json_safe(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "analyze",
            "--segments",
            "3,4",
            "--attention-type",
            "causal",
            "--attn-implementation",
            "sdpa",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "SAFE"
    assert payload["segments"] == [3, 4]
    assert payload["forbidden_edge_count"] == 0
    assert payload["numerical_verified"] is True
    assert payload["library_versions"]["transformers"] == "4.57.1"
    assert "heatmap" not in payload


@pytest.mark.live
def test_analyze_leak_fail_flag_and_heatmap(capsys: pytest.CaptureFixture[str]) -> None:
    args = [
        "analyze",
        "--segments",
        "3",
        "4",
        "--attention-mask-mode",
        "all_ones",
        "--json",
        "--heatmap",
    ]
    assert main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "LEAK"
    assert payload["forbidden_edge_count"] == 12
    assert payload["heatmap"] is not None
    assert main([*args, "--fail-on-leak"]) == 1


@pytest.mark.live
def test_analyze_text_summary_and_repair(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "analyze",
            "--segments",
            "4,4",
            "--position-mode",
            "monotonic",
            "--repair",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "verdict: LEAK" in out
    assert "repair_verified: True" in out
    assert "recommendations:" in out


@pytest.mark.live
def test_repair_command_json_and_failure(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["repair", "--segments", "4,4", "--attention-mask-mode", "all_ones", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verified"] is True
    assert payload["permitted_edge_losses"] == 0

    assert main(["repair", "--segments", "2,2", "--device", "cuda", "--json", "--fail-if-unverified"]) == 1
    bad = json.loads(capsys.readouterr().out)
    assert bad["verified"] is False


@pytest.mark.live
def test_analyze_unknown_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "analyze",
            "--segments",
            "2,2",
            "--attn-implementation",
            "eager",
            "--attention-mask-mode",
            "explicit_block_4d",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "SAFE"

    code = main(["analyze", "--segments", "2,2", "--device", "cuda", "--fail-on-unknown"])
    assert code == 1


def test_invalid_segments_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["analyze", "--segments", "nope"]) == 2
    assert "segments must be comma-separated integers" in capsys.readouterr().err
    assert main(["analyze", "--segments", "0,2"]) == 2


@pytest.mark.live
def test_pytest_plugin_helpers() -> None:
    safe = assert_isolated(LayoutSpec(segments=(2, 2)))
    assert safe.verdict == "SAFE"
    leak = assert_leaks(LayoutSpec(segments=(2, 2), attention_mask_mode="all_ones"))
    assert leak.verdict == "LEAK"
    with pytest.raises(AssertionError):
        assert_isolated(LayoutSpec(segments=(2, 2), attention_mask_mode="all_ones"))
    with pytest.raises(AssertionError):
        assert_leaks(LayoutSpec(segments=(2, 2)))


@pytest.mark.live
def test_pytest_plugin_fixtures(packfence_analyze, packfence_spec) -> None:
    result = packfence_analyze(packfence_spec(segments=(2, 3)))
    assert result.verdict == "SAFE"
