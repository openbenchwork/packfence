"""Shared helper for deterministic experiment reports (run from project root)."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)


def environment() -> dict[str, Any]:
    import numpy as np
    import torch
    import transformers

    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "platform": f"{platform.system().lower()}-{platform.machine()}",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "synthetic_activations_only": True,
        "model_weights_loaded": False,
    }


def write_json(name: str, payload: dict[str, Any]) -> Path:
    path = REPORTS / name
    text = json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def read_json(name: str) -> dict[str, Any]:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))
