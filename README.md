# PackFence

**Show which tokens in a packed training sequence can attend to each other under the attention/mask configuration actually selected — before an example silently influences another.**

Packed training concatenates multiple examples into one sequence. Isolation depends
on the interaction between the collator's metadata (position ids, `seq_idx`, attention
mask) and the model's attention implementation. PackFence reconstructs the effective
attention connectivity for a declared layout using real pinned Transformers masking
utilities, verifies it numerically with PyTorch CPU scaled-dot-product attention on
synthetic Q/K/V, reports forbidden token-to-token influence, and verifies repairs.
Unsupported GPU kernels and unprobed hybrid paths return explicit `UNKNOWN`, never
`SAFE`.

## Gate result — PASS

Pre-registered criteria in [`GATE.md`](GATE.md) (copied from `proposals/batch-10-selected.md`
before implementation) are evaluated by `experiments/check_gate.py` from checked-in
real-run reports. [`reports/gate.json`](reports/gate.json) shows
`gate_passed=true`, `all_success_passed=true`, `kill_triggered=false`.

| Criterion | Requirement | Observed |
|---|---|---|
| S1 | 216 combinations through pinned Transformers 4.57.1 + PyTorch 2.7.1 CPU; `completed==216`, `errors==0` | 216/216 completed, 0 errors; 162 LEAK / 54 SAFE; max SDPA-vs-mask error < 1e-4 |
| S2 | Reproduce both boundary-loss mechanisms with cross-example activation change >= 1e-4 | 2/2 reproduced: added all-ones 2D mask and omitted position resets; both **1.889161** activation change, 118 forbidden edges each on segments `(6, 8, 5)` |
| S3 | Match independent segment-based mathematical oracle on 120 valid + 96 violating layouts; `false_safe==0`, `false_alarms<=1` | 120 valid / 96 violating; `false_safe=0`, `false_alarms=0`, 0 mask mismatches, 0 detector errors |
| S4 | >= 90/96 violating layouts admit repair with forbidden influence < 1e-6 and `permitted_edge_losses==0` | 96/96 verified; forbidden influence max 0.0; `permitted_edge_losses=0`; all 96 metadata resets also verified |
| S5 | All 30 unsupported configurations return `UNKNOWN`; `incorrectly_certified==0` | 30/30 UNKNOWN; 0 incorrectly certified |
| Kill | false-safe, permitted-edge loss, failed reproduction, or certified unsupported backend | none triggered |

Environment: Python 3.12, Linux x86-64, CPU-only, pinned `torch==2.7.1+cpu`,
`transformers==4.57.1`, `numpy==2.2.6`. No model weights, GPUs, or paid APIs.

See [`reports/findings.md`](reports/findings.md) for the generated findings summary and
[`docs/methodology.md`](docs/methodology.md) for method, oracle, and limitations.

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). PyTorch CPU is resolved
from the pinned CPU wheel index in `pyproject.toml`.

```bash
uv sync --locked --extra dev
```

## CLI

```bash
# Certify a correctly reset packed layout (SAFE)
uv run packfence analyze --segments 6,6

# Detect leakage caused by an added all-ones 2D attention mask (exit 1 with --fail-on-leak)
uv run packfence analyze --segments 6,6 --attention-mask-mode all_ones --json --fail-on-leak

# Detect leakage from monotonic position ids and verify a repair
uv run packfence analyze --segments 4,4 --position-mode monotonic --repair
uv run packfence repair --segments 4,4 --attention-mask-mode all_ones --json

# Sliding-window attention and eager implementation
uv run packfence analyze --segments 3,5 --attention-type sliding_window --sliding-window 4

# Unsupported kernel returns explicit UNKNOWN
uv run packfence analyze --segments 2,2 --attn-implementation eager --attention-mask-mode all_ones

uv run packfence versions
```

`analyze --json` emits the full result: verdict, mask kind, forbidden edge count and
influence, cross-example activation change, top offending token pairs (top 20),
segment-pair counts, affected segments/tokens, permitted edges present, numerical
verification error, recommendations, and (with `--heatmap`) the attention weight
matrix. `repair` tries an explicit 4D block-diagonal mask and a metadata position-reset
strategy, verifying zero forbidden influence, zero extra allowed edges, and zero
permitted-edge loss against an independently built policy mask.

## Python API

```python
from packfence import LayoutSpec, analyze_layout, repair_layout

spec = LayoutSpec(segments=(3, 5), attention_mask_mode="all_ones")
result = analyze_layout(spec)
print(result.verdict, result.forbidden_edge_count, result.cross_example_activation_change)
rep = repair_layout(spec)
print(rep["verified"], rep["strategy_used"], rep["permitted_edge_losses"])
```

For a real collator batch (e.g. `DataCollatorWithFlattening` output):

```python
from transformers import DataCollatorWithFlattening
from packfence import analyze_collator_output

batch = DataCollatorWithFlattening(return_tensors="pt", return_position_ids=True, return_seq_idx=True)(
    [{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]}]
)
result = analyze_collator_output(batch, attention_type="causal", attn_implementation="sdpa")
print(result.verdict)
```

Declared boundaries are inferred from explicit `segments`, `batch["segments"]`,
`seq_idx` runs, or resetting position ids; a custom `adapter=` normalizes other collator
outputs to this shape. Batches must be single-row packed (`batch size 1`).

## pytest integration

The installed plugin provides the `packfence_analyze` / `packfence_spec` fixtures and
helpers:

```python
from packfence import LayoutSpec
from packfence.pytest_plugin import assert_isolated

def test_packed_layout_is_isolated(packfence_analyze, packfence_spec):
    spec = packfence_spec(segments=(3, 4), attention_type="causal")
    assert packfence_analyze(spec).verdict == "SAFE"

def test_direct_helper():
    assert_isolated(LayoutSpec(segments=(3, 4)))
```

## What PackFence checks

- **Supported CPU paths** (pinned Transformers 4.57.1 + PyTorch 2.7.1):
  `attn_implementation` `sdpa` and `eager`; causal and sliding-window masks;
  `DataCollatorWithFlattening` output and custom adapters; reset/monotonic/omitted
  position ids; no 2D mask, an added all-ones 2D mask, or an explicit 4D block mask.
- **Verdicts**:
  - `SAFE` — no forbidden cross-example edges; every query still sees permitted
    within-example keys; SDPA matches reconstructed-mask attention.
  - `LEAK` — at least one forbidden cross-example edge; reports edge count, max
    influence, a numeric cross-example activation-change witness, offending pairs,
    and recommendations.
  - `UNKNOWN` — unsupported implementation/device/hybrid path, invalid collator
    output, mask reconstruction failure, or failed numerical verification. Never
    treated as safe.

## Key findings (pinned snapshot)

- Both boundary-loss mechanisms are execution-verified on Transformers 4.57.1:
  adding an all-ones 2D attention mask disables packed-boundary inference, and omitting
  per-example position resets makes `diff(position_ids) == 1` everywhere; in both cases
  the causal mask spans examples with **118** forbidden edges on `(6, 8, 5)` and
  **1.889161** max activation change vs the isolated control.
- Across 216 combinations, 162 LEAK and 54 SAFE; the detector matched our independent
  NumPy segment oracle on all 216 layouts including sliding-window and eager cases.
- All 96 violating layouts have a verified repair (`explicit_block_4d_mask`) with zero
  forbidden influence and zero loss of permitted within-example attention; metadata
  position resets also verified in all 96.
- 30 unsupported configurations (FlashAttention-2/3, CUDA SDPA, flex attention, seven
  unprobed hybrid paths) return explicit `UNKNOWN`.

## Prior art and limitations

- **Prior art:** Transformers `DataCollatorWithFlattening`, `masking_utils.py` (4.57.1),
  padding-free training documentation, Halo padding-free collator notes, existing
  framework-specific packing tests, and `varlen-pack` (CUDA-only). PackFence's wedge is
  a framework-agnostic preflight check over the actual collator output/attention
  configuration with numeric SDPA witnesses and verified repairs. Search was bounded;
  no exhaustive novelty claim.
- **Not discovered bugs:** the reproduced mechanisms follow documented Transformers
  4.57.1 packing behavior; PackFence reproduces and tests them rather than claiming new
  upstream defects.
- **Scope:** synthetic activations only; single-row packed batches; CPU `sdpa`/`eager`
  mask construction; sequence lengths in the matrix are 8–256. No model weights,
  GPU kernels, FlashAttention, flex attention, chunked/hybrid caches, or real training
  runs. Numerical results are deterministic for the fixed synthetic Q/K/V.
- Raises/refuses on invalid shapes instead of guessing; unsupported inputs yield
  `UNKNOWN`, and no `SAFE` claim is made outside supported paths.

## Development

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -q -m "not live"   # offline unit + gate evidence tests
uv run pytest -q                 # includes real Transformers/SDPA tests
uv run python experiments/run_all.py   # regenerate reports + gate from real runs
uv run python experiments/check_gate.py --check
uv build
```

`experiments/run_all.py` rewrites `reports/*.json`, `reports/findings.md`, and
`reports/gate.json`; repeated runs are byte-identical in the pinned environment.

## Repository layout

```text
src/packfence/
  spec.py        LayoutSpec + constants
  analyzer.py    collator/Transformers mask reconstruction + SDPA verification + repairs
  oracle.py      independent NumPy segment-based mathematical oracle
  cli.py         `packfence analyze|repair|versions`
  pytest_plugin.py  fixtures + assert helpers
experiments/     matrix, mechanisms, oracle, repair, unsupported, gate, findings
reports/         checked-in JSON evidence, gate.json, generated findings.md
tests/           18 offline + 22 live tests
docs/methodology.md
```

## License

Apache-2.0. See [LICENSE](LICENSE).
