"""S5: unsupported configurations must return UNKNOWN, never verified/SAFE/LEAK."""

from __future__ import annotations

from _common import environment, write_json
from layouts import unsupported_layouts

from packfence import VERDICT_UNKNOWN, analyze_layout


def main() -> dict:
    items = unsupported_layouts()
    rows = []
    unknown = 0
    incorrectly_certified = 0
    for item in items:
        spec = item["spec"]
        result = analyze_layout(spec)
        is_unknown = result.verdict == VERDICT_UNKNOWN
        # Anything other than a clean UNKNOWN with no reconstructed mask counts
        # as incorrectly certified.
        bad = (
            not is_unknown
            or result.certified
            or result.effective_mask is not None
            or result.sdpa_output is not None
            or not result.reasons
        )
        if is_unknown:
            unknown += 1
        if bad:
            incorrectly_certified += 1
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "spec": spec.to_dict(),
                "verdict": result.verdict,
                "reasons": result.reasons,
                "certified": result.certified,
                "mask_reconstructed": result.effective_mask is not None,
                "correctly_unknown": bool(is_unknown and not bad),
            }
        )

    report = {
        "criterion": "S5",
        "environment": environment(),
        "configs": len(items),
        "categories": sorted({r["category"] for r in rows}),
        "unknown": unknown,
        "incorrectly_certified": incorrectly_certified,
        "results": rows,
    }
    write_json("unsupported.json", report)
    print(f"S5 unsupported: configs={len(items)} unknown={unknown} incorrectly_certified={incorrectly_certified}")
    return report


if __name__ == "__main__":
    main()
