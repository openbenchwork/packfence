# Changelog

## [0.1.0] - 2026-12-27

Initial public release.

### Added

- `LayoutSpec` + analyzer reconstructing effective packed-attention connectivity with
  pinned Transformers 4.57.1 masking utilities and verifying numerically via PyTorch
  2.7.1 CPU SDPA on deterministic synthetic Q/K/V (`sdpa`/`eager`, causal and
  sliding-window, reset/monotonic/none positions, no/all-ones/explicit-block masks).
- `analyze_collator_output` for real `DataCollatorWithFlattening` batches or custom
  adapter-normalized collator outputs, with boundary inference from `segments`/
  `seq_idx`/position resets.
- Independent NumPy segment-based mathematical oracle and `repair_layout` with
  explicit 4D block-mask and position-reset strategies, verifying zero forbidden
  influence with zero permitted-edge loss.
- CLI (`packfence analyze|repair|versions`) with JSON output, heatmap, `--fail-on-leak` /
  `--fail-on-unknown`, and pytest plugin (`packfence_analyze`/`packfence_spec`
  fixtures, `assert_isolated`/`assert_leaks` helpers).
- Pre-registered gate and checked-in real-run evidence: 216/216 matrix combinations
  (162 LEAK / 54 SAFE), both boundary-loss mechanisms reproduced (118 forbidden edges,
  2.523309 activation change), oracle parity on 120 valid + 96 violating layouts (0
  false safe/false alarms), 96/96 verified repairs with `permitted_edge_losses=0`,
  30/30 unsupported configurations `UNKNOWN`.
- 40 tests (18 offline + 22 live), CI offline + live jobs with report determinism
  check, README, methodology, and generated findings.
