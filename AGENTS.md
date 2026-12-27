# AGENTS.md — packfence

## Project

Preflight checker for packed training examples: reconstruct which tokens can attend to
which under the selected Transformers/PyTorch mask configuration, verify numerically
with CPU SDPA on synthetic Q/K/V, report cross-example leakage, and verify block-mask
or position-reset repairs. Public repo `openbenchwork/packfence` (Apache-2.0).

## Rules

- Work only in this repo. No model weights, GPU, paid APIs, secrets, or public
  listeners. Pinned CPU-only stack: `torch==2.7.1+cpu`, `transformers==4.57.1`,
  `numpy==2.2.6`, Python 3.12.
- Pre-registered gate is `GATE.md` (batch 10 PackFence). Evidence is generated from
  real runs by `experiments/run_all.py`; `experiments/check_gate.py` must emit
  `reports/gate.json` with `gate_passed=true` and no kill trigger. Never weaken criteria
  or hard-code observed values.
- Unsupported paths (GPU-only kernels, unprobed hybrids, non-CPU devices, invalid
  collators, failed numerical checks) must return `UNKNOWN`, never `SAFE`/`LEAK`.
- Keep the reproduced mechanisms framed honestly as documented Transformers 4.57.1
  behavior on synthetic activations, not new upstream bug claims.

## Commands

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -q -m "not live"     # 18 offline tests
uv run pytest -q                   # 40 tests (incl. real Transformers/SDPA)
uv run python experiments/run_all.py   # regenerate reports + gate (~5s)
uv run python experiments/check_gate.py --check
uv build
```

## Snapshot

216/216 matrix completed (162 LEAK / 54 SAFE); 2/2 boundary-loss mechanisms reproduced
(2.523309 activation change, 118 forbidden edges each); oracle 120 valid + 96 violating,
0 false safe / 0 false alarms; 96/96 repairs verified with 0 permitted-edge losses;
30/30 unsupported configs UNKNOWN; kill criteria clear. See `reports/findings.md`.
