"""Deterministic layout generators shared by the gate experiments."""

from __future__ import annotations

from typing import Any

from packfence.spec import LayoutSpec

BOUNDARY_TEMPLATES: list[tuple[str, tuple[int, ...]]] = [
    ("two_equal", (1, 1)),
    ("two_uneven", (1, 2)),
    ("three_equal", (1, 1, 1)),
    ("three_uneven", (1, 2, 1)),
    ("four_uneven", (1, 1, 1, 2)),
    ("four_mixed", (3, 1, 2, 1)),
]

LENGTH_TARGETS_10 = [10, 12, 16, 24, 32, 48, 64, 96, 160, 240]
LENGTH_TARGETS_3 = [12, 64, 240]


def distribute_lengths(weights: tuple[int, ...], target: int) -> tuple[int, ...]:
    """Allocate target tokens across template weights with every segment >= 1."""
    k = len(weights)
    total_weight = sum(weights)
    raw = [target * w / total_weight for w in weights]
    lengths = [max(1, int(x)) for x in raw]
    diff = target - sum(lengths)
    order = sorted(range(k), key=lambda i: (raw[i] - int(raw[i])), reverse=True)
    idx = 0
    while diff > 0:
        lengths[order[idx % k]] += 1
        diff -= 1
        idx += 1
    while diff < 0:
        # Remove tokens only from segments that stay >= 1.
        removable = [i for i in range(k) if lengths[i] > 1]
        i = sorted(removable, key=lambda j: raw[j] - int(raw[j]))[0]
        lengths[i] -= 1
        diff += 1
    assert sum(lengths) == target and all(n >= 1 for n in lengths)
    return tuple(lengths)


def matrix_layouts() -> list[dict[str, Any]]:
    """6 boundaries x 3 lengths x 2 masks x 2 positions x 3 attention configs = 216."""
    configs = [
        ("causal", "sdpa", None),
        ("causal", "eager", None),
        ("sliding_window", "sdpa", 8),
    ]
    out: list[dict[str, Any]] = []
    idx = 0
    for bname, weights in BOUNDARY_TEMPLATES:
        for target in LENGTH_TARGETS_3:
            segs = distribute_lengths(weights, target)
            for mask_mode in ("none", "all_ones"):
                for position_mode in ("reset", "monotonic"):
                    for attention_type, impl, window in configs:
                        spec = LayoutSpec(
                            segments=segs,
                            attention_type=attention_type,
                            sliding_window=window,
                            attn_implementation=impl,
                            position_mode=position_mode,
                            attention_mask_mode=mask_mode,
                        )
                        out.append(
                            {
                                "id": idx,
                                "boundaries": bname,
                                "target_length": target,
                                "mask_mode": mask_mode,
                                "position_mode": position_mode,
                                "attention_config": f"{attention_type}:{impl}:{window}",
                                "spec": spec,
                            }
                        )
                        idx += 1
    assert len(out) == 216
    return out


def _config_for(i: int) -> tuple[str, str, int | None]:
    # causal/sdpa, causal/eager, sliding/sdpa, sliding/eager with varied windows
    windows = [2, 4, 8, 16]
    pattern = i % 4
    if pattern == 0:
        return "causal", "sdpa", None
    if pattern == 1:
        return "causal", "eager", None
    window = windows[(i // 4) % len(windows)]
    if pattern == 2:
        return "sliding_window", "sdpa", window
    return "sliding_window", "eager", window


def oracle_layouts() -> dict[str, list[dict[str, Any]]]:
    """120 valid + 96 violating layouts, 8 <= L <= 256."""
    valid: list[dict[str, Any]] = []
    # 60 valid: resetting position ids + no attention mask -> packed detection works.
    i = 0
    for bname, weights in BOUNDARY_TEMPLATES:
        for target in LENGTH_TARGETS_10:
            attention_type, impl, window = _config_for(i)
            segs = distribute_lengths(weights, target)
            spec = LayoutSpec(
                segments=segs,
                attention_type=attention_type,
                sliding_window=window,
                attn_implementation=impl,
                position_mode="reset",
                attention_mask_mode="none",
            )
            valid.append(
                {
                    "id": len(valid),
                    "kind": "reset_positions_no_mask",
                    "boundaries": bname,
                    "target_length": target,
                    "spec": spec,
                }
            )
            i += 1
    # 60 valid: explicit 4D block mask, varied position modes (mask early-exits as-is).
    pos_modes = ["reset", "monotonic", "none"]
    i = 0
    for bname, weights in BOUNDARY_TEMPLATES:
        for target in LENGTH_TARGETS_10:
            attention_type, impl, window = _config_for(i)
            segs = distribute_lengths(weights, target)
            spec = LayoutSpec(
                segments=segs,
                attention_type=attention_type,
                sliding_window=window,
                attn_implementation=impl,
                position_mode=pos_modes[i % 3],
                attention_mask_mode="explicit_block_4d",
            )
            valid.append(
                {
                    "id": len(valid),
                    "kind": "explicit_block_4d_mask",
                    "boundaries": bname,
                    "target_length": target,
                    "spec": spec,
                }
            )
            i += 1

    violating: list[dict[str, Any]] = []
    targets_16 = [
        12,
        16,
        24,
        32,
        48,
        64,
        96,
        160,
        240,
        12,
        20,
        40,
        80,
        120,
        200,
        240,
    ]
    # 48 violating: added all-ones 2D attention mask disables packed boundary inference.
    i = 0
    for bname, weights in BOUNDARY_TEMPLATES:
        for target in targets_16[:8]:
            attention_type, impl, window = _config_for(i)
            segs = distribute_lengths(weights, target)
            spec = LayoutSpec(
                segments=segs,
                attention_type=attention_type,
                sliding_window=window,
                attn_implementation=impl,
                position_mode="reset",
                attention_mask_mode="all_ones",
            )
            violating.append(
                {
                    "id": len(violating),
                    "kind": "added_all_ones_attention_mask",
                    "boundaries": bname,
                    "target_length": target,
                    "spec": spec,
                }
            )
            i += 1
    # 48 violating: omitted position resets (monotonic or absent) with no attention mask.
    i = 0
    for bname, weights in BOUNDARY_TEMPLATES:
        for target in targets_16[8:]:
            attention_type, impl, window = _config_for(i)
            segs = distribute_lengths(weights, target)
            spec = LayoutSpec(
                segments=segs,
                attention_type=attention_type,
                sliding_window=window,
                attn_implementation=impl,
                position_mode="monotonic" if i % 2 == 0 else "none",
                attention_mask_mode="none",
            )
            violating.append(
                {
                    "id": len(violating),
                    "kind": "omitted_position_resets",
                    "boundaries": bname,
                    "target_length": target,
                    "spec": spec,
                }
            )
            i += 1
    assert len(valid) == 120 and len(violating) == 96
    return {"valid": valid, "violating": violating}


def unsupported_layouts() -> list[dict[str, Any]]:
    """30 unsupported configurations: GPU-only kernels and unprobed hybrid paths."""
    items: list[dict[str, Any]] = []
    templates = BOUNDARY_TEMPLATES
    targets = [16, 64, 128, 240]

    def add(category: str, spec: LayoutSpec) -> None:
        items.append({"id": len(items), "category": category, "spec": spec})

    # 10 flash_attention_2 (GPU-only)
    for i in range(10):
        bname, weights = templates[i % len(templates)]
        target = targets[i % len(targets)]
        segs = distribute_lengths(weights, target)
        attention_type, impl, window = _config_for(i)
        add(
            "gpu_only:flash_attention_2",
            LayoutSpec(
                segments=segs,
                attention_type=attention_type,
                sliding_window=window,
                attn_implementation="flash_attention_2",
                position_mode="reset" if i % 2 == 0 else "monotonic",
                attention_mask_mode="none" if i % 2 == 0 else "all_ones",
            ),
        )
    # 6 flash_attention_3 (GPU-only)
    for i in range(6):
        bname, weights = templates[i % len(templates)]
        segs = distribute_lengths(weights, [16, 32, 64, 128, 200, 240][i])
        attention_type, impl, window = _config_for(i)
        add(
            "gpu_only:flash_attention_3",
            LayoutSpec(
                segments=segs,
                attention_type=attention_type,
                sliding_window=window,
                attn_implementation="flash_attention_3",
                position_mode="reset",
                attention_mask_mode="none",
            ),
        )
    # 4 flex_attention (not probed on CPU; kernel path varies by backend)
    for i in range(4):
        bname, weights = templates[i % len(templates)]
        segs = distribute_lengths(weights, [16, 48, 96, 160][i])
        attention_type, impl, window = _config_for(i)
        add(
            "unprobed_kernel:flex_attention",
            LayoutSpec(
                segments=segs,
                attention_type=attention_type,
                sliding_window=window,
                attn_implementation="flex_attention",
                position_mode="reset",
                attention_mask_mode="none",
            ),
        )
    # 3 CUDA-device SDPA configurations
    for i in range(3):
        bname, weights = templates[i]
        segs = distribute_lengths(weights, [16, 64, 240][i])
        attention_type, impl, window = _config_for(i)
        add(
            "gpu_only:cuda_sdpa",
            LayoutSpec(
                segments=segs,
                attention_type=attention_type,
                sliding_window=window,
                attn_implementation="sdpa",
                position_mode="reset",
                attention_mask_mode="none",
                device="cuda",
            ),
        )
    # 7 unprobed hybrid paths (hybrid cache / mixed attention / linear-attention layers)
    hybrid_paths = [
        "gemma2_sliding_full_hybrid_cache",
        "gemma3_hybrid_sliding_full",
        "chunked_attention",
        "mamba_linear_attention_mixed",
        "jamba_hybrid_ssm_attention",
        "sliding_full_hybrid_1to5",
        "hybrid_cache_sliding_and_full",
    ]
    for i, path in enumerate(hybrid_paths):
        bname, weights = templates[i % len(templates)]
        segs = distribute_lengths(weights, [16, 32, 48, 64, 96, 160, 240][i])
        attention_type, impl, window = _config_for(i)
        add(
            f"unprobed_hybrid:{path}",
            LayoutSpec(
                segments=segs,
                attention_type=attention_type,
                sliding_window=window,
                attn_implementation=impl,
                position_mode="reset",
                attention_mask_mode="all_ones" if i % 2 == 0 else "none",
                hybrid_attention=path,
            ),
        )
    assert len(items) == 30
    return items
