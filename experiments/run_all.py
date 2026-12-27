"""Regenerate all PackFence evidence reports and the gate decision deterministically."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_gate  # noqa: E402
import run_matrix  # noqa: E402
import run_mechanisms  # noqa: E402
import run_oracle  # noqa: E402
import run_repair  # noqa: E402
import run_unsupported  # noqa: E402
from write_findings import write_findings  # noqa: E402


def main() -> None:
    maybe = [
        ("matrix.json", run_matrix.main, "run_matrix"),
        ("mechanisms.json", run_mechanisms.main, "run_mechanisms"),
        ("oracle.json", run_oracle.main, "run_oracle"),
        ("repair.json", run_repair.main, "run_repair"),
        ("unsupported.json", run_unsupported.main, "run_unsupported"),
    ]
    only = set(sys.argv[1:])
    for filename, fn, module_name in maybe:
        if only and module_name not in only and filename not in only:
            continue
        fn()
    if not only or "findings" in only:
        write_findings()
    gate = check_gate.compute_gate()
    import json

    (ROOT / "reports" / "gate.json").write_text(
        json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"GATE PASSED: {gate['gate_passed']}")
    if not gate["gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
