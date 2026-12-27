"""S3: compare detector (real Transformers + SDPA) against independent oracle."""

from __future__ import annotations

import numpy as np
from _common import environment, write_json
from layouts import oracle_layouts

from packfence import analyze_layout
from packfence.oracle import oracle_verdict


def main() -> dict:
    groups = oracle_layouts()
    all_items = [("valid", item) for item in groups["valid"]] + [
        ("violating", item) for item in groups["violating"]
    ]

    oracle_valid = 0
    oracle_violating = 0
    false_safe = 0
    false_alarms = 0
    detector_errors = 0
    mask_mismatch_layouts = 0
    mask_mismatch_edges = 0
    rows = []

    for group, item in all_items:
        spec = item["spec"]
        oracle = oracle_verdict(spec)
        result = analyze_layout(spec)
        ov = oracle["verdict"]
        dv = result.verdict
        if ov == "SAFE":
            oracle_valid += 1
        elif ov == "LEAK":
            oracle_violating += 1
        else:  # pragma: no cover
            raise RuntimeError(f"unexpected oracle verdict {ov}")

        if ov == "LEAK" and dv != "LEAK":
            false_safe += 1
        if ov == "SAFE" and dv == "LEAK":
            false_alarms += 1
        if result.verdict == "UNKNOWN" or not result.numerical_verified or result.reasons:
            detector_errors += 1

        mismatches = None
        if result.effective_mask is not None:
            om = oracle["effective_mask"]
            dm = result.effective_mask.cpu().numpy().astype(bool)
            if om.shape == dm.shape:
                mismatches = int(np.logical_xor(om, dm).sum())
            else:
                mismatches = int(om.size)
            if mismatches:
                mask_mismatch_layouts += 1
                mask_mismatch_edges += mismatches
        else:
            mask_mismatch_layouts += 1

        expected = "violating" if oracle["forbidden_edge_count"] > 0 else "valid"
        if expected != group:
            raise RuntimeError(
                f"layout id={item['id']} group={group} but oracle classified as {expected} "
                f"(spec={spec.to_dict()})"
            )
        rows.append(
            {
                "id": len(rows),
                "group": group,
                "kind": item["kind"],
                "segments": list(spec.segments),
                "attention_type": spec.attention_type,
                "sliding_window": spec.sliding_window,
                "attn_implementation": spec.attn_implementation,
                "position_mode": spec.position_mode,
                "attention_mask_mode": spec.attention_mask_mode,
                "oracle_verdict": ov,
                "detector_verdict": dv,
                "oracle_forbidden_edges": oracle["forbidden_edge_count"],
                "detector_forbidden_edges": result.forbidden_edge_count,
                "forbidden_influence": round(result.forbidden_influence, 6),
                "mask_mismatch_edges": mismatches,
                "match": (ov == dv and (mismatches == 0)),
            }
        )

    report = {
        "criterion": "S3",
        "environment": environment(),
        "oracle_kind": "independent segment-based mathematical oracle (numpy only, no torch/transformers imports)",
        "valid": oracle_valid,
        "violating": oracle_violating,
        "layouts_checked": len(rows),
        "false_safe": false_safe,
        "false_alarms": false_alarms,
        "detector_errors": detector_errors,
        "mask_mismatch_layouts": mask_mismatch_layouts,
        "mask_mismatch_edges": mask_mismatch_edges,
        "all_match": all(r["match"] for r in rows),
        "results": rows,
    }
    write_json("oracle.json", report)
    print(
        f"S3 oracle: valid={oracle_valid} violating={oracle_violating} "
        f"false_safe={false_safe} false_alarms={false_alarms} "
        f"mask_mismatch_layouts={mask_mismatch_layouts} errors={detector_errors}"
    )
    return report


if __name__ == "__main__":
    main()
