"""S2: reproduce both boundary-loss mechanisms on pinned Transformers/PyTorch."""

from __future__ import annotations

from _common import environment, write_json

from packfence import VERDICT_LEAK, VERDICT_SAFE, LayoutSpec, analyze_layout

SEGMENTS = (6, 8, 5)
THRESHOLD = 1e-4


def target_slice(segments: tuple[int, ...]) -> slice:
    # Later examples (all tokens except the first declared example).
    return slice(segments[0], sum(segments))


def main() -> dict:
    env = environment()
    reference_spec = LayoutSpec(
        segments=SEGMENTS,
        attention_type="causal",
        attn_implementation="sdpa",
        position_mode="reset",
        attention_mask_mode="none",
    )
    reference = analyze_layout(reference_spec)
    assert reference.sdpa_output is not None
    sl = target_slice(SEGMENTS)

    mechanism_specs = [
        {
            "id": "added_all_ones_attention_mask",
            "description": (
                "Add an all-ones 2D attention_mask while keeping resetting position ids. "
                "Transformers 4.57.1 skips packed-boundary inference whenever a 2D "
                "attention mask is present, so the causal mask spans packed examples."
            ),
            "spec": LayoutSpec(
                segments=SEGMENTS,
                attention_type="causal",
                attn_implementation="sdpa",
                position_mode="reset",
                attention_mask_mode="all_ones",
            ),
        },
        {
            "id": "omitted_position_resets",
            "description": (
                "Omit per-example position resets (monotonic position_ids 0..L-1) with "
                "attention_mask=None. find_packed_sequence_indices sees diff==1 "
                "everywhere, so all packed tokens belong to one inferred sequence and "
                "the causal mask spans packed examples."
            ),
            "spec": LayoutSpec(
                segments=SEGMENTS,
                attention_type="causal",
                attn_implementation="sdpa",
                position_mode="monotonic",
                attention_mask_mode="none",
            ),
        },
    ]

    mechanisms = []
    reproduced = 0
    for entry in mechanism_specs:
        spec = entry["spec"]
        result = analyze_layout(spec)
        assert result.sdpa_output is not None
        # Cross-example activation change directly from SDPA outputs: perturbed
        # layout output vs correct packed reference output on later examples.
        activation_change = float(
            (result.sdpa_output[:, :, sl, :] - reference.sdpa_output[:, :, sl, :]).abs().max().item()
        )
        is_reproduced = bool(
            result.verdict == VERDICT_LEAK
            and result.forbidden_edge_count > 0
            and result.numerical_verified
            and activation_change >= THRESHOLD
            and result.cross_example_activation_change >= THRESHOLD
        )
        if is_reproduced:
            reproduced += 1
        mechanisms.append(
            {
                "id": entry["id"],
                "description": entry["description"],
                "spec": spec.to_dict(),
                "verdict": result.verdict,
                "transformers_mask_kind": result.transformers_mask_kind,
                "forbidden_edge_count": result.forbidden_edge_count,
                "forbidden_influence": round(result.forbidden_influence, 6),
                "mechanism_perturbation_change": round(result.cross_example_activation_change, 6),
                "cross_example_activation_change": round(activation_change, 6),
                "activation_threshold": THRESHOLD,
                "numerical_max_abs_error": round(result.numerical_max_abs_error, 6),
                "numerical_verified": result.numerical_verified,
                "reproduced": is_reproduced,
            }
        )

    report = {
        "criterion": "S2",
        "environment": env,
        "pinned_versions_expected": {
            "torch": "2.7.1+cpu",
            "transformers": "4.57.1",
            "device": "cpu",
        },
        "segments": list(SEGMENTS),
        "reference": {
            "spec": reference_spec.to_dict(),
            "verdict": reference.verdict,
            "forbidden_edge_count": reference.forbidden_edge_count,
            "cross_example_activation_change": round(reference.cross_example_activation_change, 6),
            "transformers_mask_kind": reference.transformers_mask_kind,
            "numerical_verified": reference.numerical_verified,
            "control_isolated": bool(
                reference.verdict == VERDICT_SAFE and reference.forbidden_edge_count == 0
            ),
        },
        "activation_threshold": THRESHOLD,
        "mechanisms": mechanisms,
        "reproduced": reproduced,
    }
    write_json("mechanisms.json", report)
    print(
        "S2 mechanisms: reproduced="
        f"{reproduced} changes={[m['cross_example_activation_change'] for m in mechanisms]}"
    )
    return report


if __name__ == "__main__":
    main()
