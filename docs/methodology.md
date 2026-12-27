# Methodology

## Question

Given declared example boundaries inside one packed sequence and the attention/mask
configuration a training pipeline actually uses, can any token of one example attend
to tokens of another? If so, can an isolation repair be verified numerically without
removing permitted within-example attention?

## Definitions

A layout is described by `LayoutSpec`:

- `segments`: positive token lengths of the packed examples, in order (`sum = L`).
- `attention_type`: `causal` or `sliding_window` (with positive `sliding_window`).
- `attn_implementation`: selected Transformers backend. Certified on CPU: `sdpa`,
  `eager`.
- `position_mode`: `reset` (per-example resetting positions as emitted by
  `DataCollatorWithFlattening`), `monotonic` (no resets), or `none`.
- `attention_mask_mode`: `none`, `all_ones` (added 2D all-ones mask),
  `explicit_block_4d` (block-diagonal mask built from declared segments), or
  `explicit_block_4d_additive` (additive float encoding of the same mask).
- `hybrid_attention`: non-`None` marks an unprobed hybrid path.
- `device`: `cpu` only; anything else is `UNKNOWN`.

The **policy mask** (what correct packing must preserve) allows query `q` to attend key
`k` iff they are in the same declared segment, `k <= q`, and — for sliding-window
attention — `q - k < window`. Forbidden edges are exactly the cross-segment entries in
the effective mask.

## Detection path

`analyze_layout(spec)` builds a real `DataCollatorWithFlattening` batch (or replaces
position ids/mask per the spec), calls Transformers 4.57.1
`create_causal_mask` / `create_sliding_window_causal_mask` with a minimal
`PretrainedConfig`, and extracts the effective allowed mask from the returned 4D bool
or additive tensor (or treats `None` as full causal). It then:

1. Refuses unsupported specs up front (`UNKNOWN` with reasons; no mask reconstruction).
2. Builds deterministic synthetic Q/K/V (`torch.Generator` seeded by SHA-256 of the
   segment tuple) and runs PyTorch CPU `F.scaled_dot_product_attention` with the
   returned mask, plus a manual masked softmax attention across heads. The result is
   numerically verified only if max abs error < 1e-4 and all outputs are finite;
   otherwise `UNKNOWN`.
3. Counts forbidden edges and computes max forbidden attention weight (across heads,
   then max over forbidden entries). It enumerates up to 20 top forbidden pairs
   `(query_index, key_index, source_segment, target_segment, weight)` and per
   segment-pair counts.
4. Perturbs the source token's V vector at the highest-weight forbidden edge by a
   deterministic ±1 vector and measures the max change at the target token's SDPA
   output (the cross-example activation-change witness).
5. Returns `LEAK` if any forbidden edge exists, else `SAFE`, with recommendations.

`analyze_collator_output(batch, ...)` accepts an actual collator dict, normalizes
tensor fields, infers declared boundaries from `segments`/`seq_idx`/resetting
`position_ids`, determines mask/position modes, rejects unsupported shapes or 4D bool
masks under eager attention as `UNKNOWN`, and then runs the same resolved path.
Only single-row packed batches are supported.

## Independent oracle

`src/packfence/oracle.py` deliberately imports only NumPy and the spec module — no
PyTorch or Transformers — and computes the effective matrix directly from the
documented semantics: an explicit block mask is used as supplied; an added 2D mask
disables packed-boundary inference (one effective segment); with no mask, resetting
position ids define declared segments while monotonic/none collapse to one segment;
then causal/sliding-window edges are intersected with same-effective-segment. It
reports verdict, forbidden edges, extra allowed edges and permitted edge counts.

## Gate experiments

All reports are generated from real runs by `experiments/run_all.py`; nothing in
`experiments/check_gate.py` hardcodes observed values.

- **S1 matrix (`run_matrix.py`):** 6 boundary templates × 3 target lengths
  (12/64/240) × 2 mask modes (`none`/`all_ones`) × 2 position modes
  (`reset`/`monotonic`) × 3 attention configs (causal SDPA, causal eager,
  sliding-window SDPA window=8) = **216** combinations. Every row must complete with a
  certified verdict and numerical verification.
- **S2 mechanisms (`run_mechanisms.py`):** `segments=(6,8,5)` causal SDPA reference
  with reset positions/no mask is SAFE. Two mechanisms — added all-ones 2D mask;
  omitted resets (monotonic positions) — must each be LEAK with cross-example
  activation change (both the direct mask-perturbation witness and a full-output
  difference vs the reference on later examples) >= 1e-4.
- **S3 oracle (`run_oracle.py`):** 120 valid layouts (60 reset+no-mask, 60 explicit
  4D block masks across reset/monotonic/none positions) + 96 violating layouts
  (48 all-ones mask with reset positions, 48 monotonic/none positions without mask),
  varying boundaries, lengths 8–256, causal/sliding-window and sdpa/eager. Detector
  verdict must match the NumPy oracle (`false_safe=0`, `false_alarms<=1`), numerical
  checks must pass, and effective boolean masks must match the oracle edge-for-edge.
- **S4 repairs (`run_repair.py`):** all 96 violating layouts are repaired with
  `repair_layout(strategy="auto")` (explicit 4D block mask attempted first, then reset
  positions with no mask). A repair verifies only if verdict SAFE, numerical check
  passes, forbidden influence and cross-example activation change < 1e-6, zero extra
  allowed edges, zero permitted-edge losses, and SDPA output matches the independently
  built policy mask within 1e-5. The report also aggregates permitted-edge losses
  across all evaluated candidate repairs and separately verifies the metadata
  `reset_position_ids` strategy for all 96.
- **S5 unsupported (`run_unsupported.py`):** 30 configurations: 10 FlashAttention-2,
  6 FlashAttention-3, 4 flex attention, 3 CUDA-device SDPA, and 7 unprobed hybrid
  paths. Each must return `UNKNOWN` with `certified=false`, no reconstructed mask/SDPA
  output, and non-empty reasons.
- **Kill criteria:** any false-safe result; any repair isolating by losing permitted
  within-example attention; either mechanism failing to reproduce; any unsupported
  backend certified.

## Determinism and environment

Pinned Python 3.12, `torch==2.7.1+cpu` (PyTorch CPU index), `transformers==4.57.1`,
`numpy==2.2.6`. Q/K/V and additive masks use float64 synthetic tensors so SDPA
results are byte-reproducible across CPU microarchitectures/BLAS kernels; reports
contain no timestamps or local paths.
Two consecutive full runs of `experiments/run_all.py` produce byte-identical reports
and `reports/gate.json`; CI checks this with `git diff --exit-code -- reports/`.

## Limitations and non-claims

- Only CPU `sdpa`/`eager` Transformers mask construction with PyTorch CPU SDPA is
  certified. GPU kernels, FlashAttention-2/3, flex attention, chunked/hybrid caches,
  mixed linear-attention layers and other frameworks return `UNKNOWN`.
- Reproduced mechanisms are documented Transformers 4.57.1 packing behaviors tested
  on synthetic activations; they are not claims of newly discovered upstream bugs.
- Synthetic Q/K/V and single-row batches only; sequence lengths in the gate are
  8–256. PackFence checks attention-connectivity isolation, not training convergence,
  loss scaling, or numerical behavior of real model weights.
- Mask reconstruction failure, invalid collator output, or non-finite SDPA output
  yields `UNKNOWN`, never `SAFE`.
- Prior-art search was bounded (Transformers collator/masking utilities and docs,
  Halo, `varlen-pack`, framework packing tests); no exhaustive novelty claim.
