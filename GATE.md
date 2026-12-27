# PackFence — pre-registered release gate

Copied from `proposals/batch-10-selected.md` (batch-10, PackFence) before any
implementation. No success or kill criterion depends on external humans,
maintainers, stars, downloads, or adoption. Criteria are not weakened.

## Success criteria

- **S1:** Run 216 combinations of packing boundaries, sequence lengths, masks,
  position IDs and causal/window configs through pinned Transformers and
  PyTorch; `completed == 216`, `errors == 0`.
  - Check: `uv run python experiments/run_matrix.py` writes
    `reports/matrix.json`; `uv run python experiments/check_gate.py` evaluates S1.
- **S2:** Reproduce both boundary-loss mechanisms on Transformers 4.57.1 +
  PyTorch 2.7.1 CPU using an added all-ones attention mask and omitted position
  resets respectively; each shows cross-example activation change >= `1e-4`;
  `reproduced == 2`.
  - Check: `uv run python experiments/run_mechanisms.py` writes
    `reports/mechanisms.json`; `uv run python experiments/check_gate.py` evaluates S2.
- **S3:** Match an independent segment-based mathematical oracle on 120 valid +
  96 violating layouts; `false_safe == 0` and `false_alarms <= 1`.
  - Check: `uv run python experiments/run_oracle.py` writes `reports/oracle.json`;
    `uv run python experiments/check_gate.py` evaluates S3.
- **S4:** >= 90 of the 96 violating layouts admit a repair reducing forbidden
  influence below `1e-6` while preserving permitted within-segment attention;
  `verified >= 90` and `permitted_edge_losses == 0`.
  - Check: `uv run python experiments/run_repair.py` writes `reports/repair.json`;
    `uv run python experiments/check_gate.py` evaluates S4.
- **S5:** Return `UNKNOWN` for all 30 unsupported configurations (GPU-only
  kernels / unprobed hybrid paths); `unknown == 30` and
  `incorrectly_certified == 0`.
  - Check: `uv run python experiments/run_unsupported.py` writes
    `reports/unsupported.json`; `uv run python experiments/check_gate.py` evaluates S5.

## Kill criteria

- **K1:** Any false-safe result (a violating layout classified safe).
- **K2:** Any repair isolates by disabling required within-example attention
  (`permitted_edge_losses > 0`).
- **K3:** Either boundary-loss reproduction fails (`reproduced < 2` or a
  cross-example activation change < `1e-4`).
- **K4:** Any unsupported backend reported verified
  (`incorrectly_certified > 0`).

All four kill criteria are checked by `experiments/check_gate.py` from
generated reports (`reports/*.json`).

## Scope constraints

- Synthetic activations only; no model weights, no GPU, no paid APIs; CPU SDPA.
- Pinned Transformers 4.57.1 + PyTorch 2.7.1 CPU, Python 3.12.
- Deterministic, bounded memory/time.
- Gate decision: `experiments/check_gate.py` emits `reports/gate.json`; only
  `gate_passed == true` with no kill triggered permits creating/pushing the
  public repo or tagging/releasing `v0.1.0`.

## Post-release (not part of gate)

Distribution via PyPI/pytest integration/HTML report only after the gate passes.
No external adoption criteria.
