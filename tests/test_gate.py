"""Gate evidence freshness, tamper detection, and report consistency tests."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def _load_check_gate() -> ModuleType:
    path = ROOT / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("packfence_check_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checked_in_gate_matches_fresh_computation() -> None:
    module = _load_check_gate()
    stored = json.loads((REPORTS / "gate.json").read_text(encoding="utf-8"))
    fresh = module.compute_gate()
    assert fresh == stored
    assert fresh["gate_passed"] is True
    assert fresh["all_success_passed"] is True
    assert fresh["kill_triggered"] is False
    assert all(c["passed"] for c in fresh["criteria"])
    assert all(not k["triggered"] for k in fresh["kill_criteria"])


def test_evidence_files_and_hashes_present() -> None:
    gate = json.loads((REPORTS / "gate.json").read_text(encoding="utf-8"))
    for name in [
        "matrix.json",
        "mechanisms.json",
        "oracle.json",
        "repair.json",
        "unsupported.json",
    ]:
        assert (REPORTS / name).is_file(), name
        assert gate["evidence_sha256"][name] and len(gate["evidence_sha256"][name]) == 64
    # Findings summary is generated from the same evidence and must be present.
    findings = (REPORTS / "findings.md").read_text(encoding="utf-8")
    assert "gate_passed" in findings and "PackFence" in findings


def test_tampered_oracle_triggers_kill(tmp_path: Path, monkeypatch) -> None:
    module = _load_check_gate()
    for name in ["matrix.json", "mechanisms.json", "oracle.json", "repair.json", "unsupported.json"]:
        shutil.copy2(REPORTS / name, tmp_path / name)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    oracle = json.loads((tmp_path / "oracle.json").read_text(encoding="utf-8"))
    oracle["false_safe"] = 2
    (tmp_path / "oracle.json").write_text(json.dumps(oracle), encoding="utf-8")
    gate = module.compute_gate()
    assert gate["gate_passed"] is False
    assert gate["kill_triggered"] is True
    by_id = {k["id"]: k for k in gate["kill_criteria"]}
    assert by_id["K1"]["triggered"] is True
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S3"]["passed"] is False


def test_tampered_repair_permitted_loss_triggers_k2(tmp_path: Path, monkeypatch) -> None:
    module = _load_check_gate()
    for name in ["matrix.json", "mechanisms.json", "oracle.json", "repair.json", "unsupported.json"]:
        shutil.copy2(REPORTS / name, tmp_path / name)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    repair = json.loads((tmp_path / "repair.json").read_text(encoding="utf-8"))
    repair["permitted_edge_losses"] = 3
    (tmp_path / "repair.json").write_text(json.dumps(repair), encoding="utf-8")
    gate = module.compute_gate()
    assert gate["gate_passed"] is False
    assert {k["id"]: k for k in gate["kill_criteria"]}["K2"]["triggered"] is True


def test_missing_evidence_fails_gate(tmp_path: Path, monkeypatch) -> None:
    module = _load_check_gate()
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    gate = module.compute_gate()
    assert gate["gate_passed"] is False
    assert all(not c["passed"] for c in gate["criteria"])
    assert {k["id"]: k for k in gate["kill_criteria"]}["K3"]["triggered"] is True


def test_matrix_report_has_216_completed_rows() -> None:
    matrix = json.loads((REPORTS / "matrix.json").read_text(encoding="utf-8"))
    assert matrix["combinations"] == 216
    assert matrix["completed"] == 216
    assert matrix["errors"] == 0
    assert len(matrix["results"]) == 216
    assert all(r["completed"] for r in matrix["results"])
    assert all(r["numerical_verified"] for r in matrix["results"])
    assert matrix["environment"]["model_weights_loaded"] is False
    assert matrix["environment"]["cuda_available"] is False


def test_unsupported_report_and_oracle_reports_consistent() -> None:
    oracle = json.loads((REPORTS / "oracle.json").read_text(encoding="utf-8"))
    assert oracle["valid"] == 120 and oracle["violating"] == 96
    assert oracle["false_safe"] == 0 and oracle["false_alarms"] == 0
    assert all(r["match"] for r in oracle["results"])
    unsupported = json.loads((REPORTS / "unsupported.json").read_text(encoding="utf-8"))
    assert unsupported["configs"] == 30 and unsupported["unknown"] == 30
    assert unsupported["incorrectly_certified"] == 0
    assert all(r["verdict"] == "UNKNOWN" for r in unsupported["results"])
    repair = json.loads((REPORTS / "repair.json").read_text(encoding="utf-8"))
    assert repair["violating_layouts"] == 96 and repair["verified"] >= 90
    assert repair["permitted_edge_losses"] == 0
    mech = json.loads((REPORTS / "mechanisms.json").read_text(encoding="utf-8"))
    assert mech["reproduced"] == 2
    assert all(m["cross_example_activation_change"] >= 1e-4 for m in mech["mechanisms"])
