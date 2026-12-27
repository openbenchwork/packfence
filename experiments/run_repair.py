"""S4: verify repairs reduce forbidden influence below 1e-6 with no permitted-edge loss."""

from __future__ import annotations

from _common import environment, write_json
from layouts import oracle_layouts

from packfence import repair_layout

THRESHOLD = 1e-6


def main() -> dict:
    violating_items = oracle_layouts()["violating"]
    verified = 0
    permitted_edge_losses_total = 0
    layouts_with_permitted_loss = 0
    forbidden_influence_max = 0.0
    activation_change_max = 0.0
    extra_allowed_total = 0
    required_attention_preserved = 0
    metadata_verified = 0
    rows = []

    for item in violating_items:
        spec = item["spec"]
        rep = repair_layout(spec, strategy="auto")
        row = {
            "id": item["id"],
            "kind": item["kind"],
            "segments": list(spec.segments),
            "attention_type": spec.attention_type,
            "sliding_window": spec.sliding_window,
            "attn_implementation": spec.attn_implementation,
            "position_mode": spec.position_mode,
            "attention_mask_mode": spec.attention_mask_mode,
        }
        # Sum losses across all evaluated candidate repairs as well.
        candidate_losses = sum(int(c.get("permitted_edge_losses", 0) or 0) for c in rep.get("candidates", []))
        if rep.get("verified"):
            verified += 1
            fi = float(rep["forbidden_influence"])
            ac = float(rep["cross_example_activation_change"])
            permitted_losses = int(rep["permitted_edge_losses"])
            extra = int(rep["extra_allowed_edge_count"])
            forbidden_influence_max = max(forbidden_influence_max, fi)
            activation_change_max = max(activation_change_max, ac)
            permitted_edge_losses_total += permitted_losses + candidate_losses
            extra_allowed_total += extra
            if permitted_losses > 0 or candidate_losses > 0:
                layouts_with_permitted_loss += 1
            if int(rep["permitted_edges_present"]) == int(rep["permitted_edge_count"]):
                required_attention_preserved += 1
            row.update(
                {
                    "verified": True,
                    "strategy_used": rep["strategy_used"],
                    "forbidden_influence": round(fi, 9),
                    "cross_example_activation_change": round(ac, 9),
                    "permitted_edge_losses": permitted_losses,
                    "permitted_edge_count": int(rep["permitted_edge_count"]),
                    "permitted_edges_present": int(rep["permitted_edges_present"]),
                    "extra_allowed_edge_count": extra,
                    "numerical_output_max_diff_vs_intended": round(
                        float(rep["numerical_output_max_diff_vs_intended"]), 9
                    ),
                }
            )
        else:
            permitted_edge_losses_total += candidate_losses
            row.update({"verified": False, "reasons": rep.get("reasons", ["not verified"])})

        meta = repair_layout(spec, strategy="reset_position_ids")
        meta_ok = bool(meta.get("verified") and int(meta.get("permitted_edge_losses", 1)) == 0)
        if meta_ok:
            metadata_verified += 1
        row["metadata_reset_verified"] = meta_ok
        rows.append(row)

    report = {
        "criterion": "S4",
        "environment": environment(),
        "violating_layouts": len(violating_items),
        "verified": verified,
        "forbidden_influence_threshold": THRESHOLD,
        "forbidden_influence_max": round(forbidden_influence_max, 9),
        "cross_example_activation_change_max": round(activation_change_max, 9),
        "permitted_edge_losses": permitted_edge_losses_total,
        "layouts_with_permitted_loss": layouts_with_permitted_loss,
        "required_attention_preserved": required_attention_preserved,
        "extra_allowed_edge_count": extra_allowed_total,
        "metadata_reset_verified": metadata_verified,
        "strategy_counts": {
            "explicit_block_4d_mask": sum(1 for r in rows if r.get("strategy_used") == "explicit_block_4d_mask"),
            "reset_position_ids": sum(1 for r in rows if r.get("strategy_used") == "reset_position_ids"),
        },
        "results": rows,
    }
    write_json("repair.json", report)
    print(
        f"S4 repair: violating={len(violating_items)} verified={verified} "
        f"permitted_edge_losses={permitted_edge_losses_total} "
        f"max_forbidden_influence={forbidden_influence_max:.3g} metadata_verified={metadata_verified}"
    )
    return report


if __name__ == "__main__":
    main()
