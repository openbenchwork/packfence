"""S1: run 216 combinations through pinned Transformers + PyTorch CPU SDPA."""

from __future__ import annotations

from _common import environment, write_json
from layouts import matrix_layouts

from packfence import VERDICT_UNKNOWN, analyze_layout


def main() -> dict:
    entries = []
    completed = 0
    errors = 0
    error_details: list[dict] = []
    verdict_counts: dict[str, int] = {}

    for item in matrix_layouts():
        spec = item["spec"]
        row = {
            "id": item["id"],
            "boundaries": item["boundaries"],
            "target_length": item["target_length"],
            "mask_mode": item["mask_mode"],
            "position_mode": item["position_mode"],
            "attention_config": item["attention_config"],
            "segments": list(spec.segments),
        }
        try:
            result = analyze_layout(spec)
            ok = (
                result.verdict != VERDICT_UNKNOWN
                and result.numerical_verified
                and bool(result.reasons) is False
            )
            row.update(
                {
                    "verdict": result.verdict,
                    "forbidden_edge_count": result.forbidden_edge_count,
                    "forbidden_influence": round(result.forbidden_influence, 6),
                    "cross_example_activation_change": round(result.cross_example_activation_change, 6),
                    "numerical_max_abs_error": round(result.numerical_max_abs_error, 6),
                    "numerical_verified": result.numerical_verified,
                    "transformers_mask_kind": result.transformers_mask_kind,
                    "completed": ok,
                }
            )
            verdict_counts[result.verdict] = verdict_counts.get(result.verdict, 0) + 1
            if ok:
                completed += 1
            else:
                errors += 1
                row["error"] = "; ".join(result.reasons) or "numerical/unverified result"
                error_details.append({"id": item["id"], "error": row["error"]})
        except Exception as exc:  # noqa: BLE001
            errors += 1
            row["completed"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"
            error_details.append({"id": item["id"], "error": row["error"]})
        entries.append(row)

    report = {
        "criterion": "S1",
        "environment": environment(),
        "design": {
            "boundary_templates": 6,
            "length_targets": 3,
            "mask_modes": 2,
            "position_modes": 2,
            "attention_configs": 3,
            "combinations": 216,
        },
        "combinations": len(entries),
        "completed": completed,
        "errors": errors,
        "error_details": error_details,
        "verdict_counts": verdict_counts,
        "results": entries,
    }
    write_json("matrix.json", report)
    print(f"S1 matrix: combinations={len(entries)} completed={completed} errors={errors}")
    return report


if __name__ == "__main__":
    main()
