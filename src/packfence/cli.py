"""Command-line interface for PackFence."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .analyzer import analyze_layout, library_versions, repair_layout
from .spec import (
    ATTENTION_TYPES,
    MASK_MODES,
    POSITION_MODES,
    SUPPORTED_IMPLS,
    VERDICT_LEAK,
    VERDICT_UNKNOWN,
    LayoutSpec,
)


def _parse_segments(values: list[str]) -> tuple[int, ...]:
    parts: list[str] = []
    for value in values:
        parts.extend(p for p in value.replace(" ", ",").split(",") if p)
    try:
        segments = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"segments must be comma-separated integers: {values!r}") from exc
    if not segments or any(n <= 0 for n in segments):
        raise argparse.ArgumentTypeError("segments must be positive integers")
    return segments


def _add_layout_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--segments",
        nargs="+",
        required=True,
        help="declared example lengths in tokens, e.g. --segments 6,6 or --segments 4 4 8",
    )
    parser.add_argument("--attention-type", choices=ATTENTION_TYPES, default="causal")
    parser.add_argument("--sliding-window", type=int, default=None)
    parser.add_argument("--attn-implementation", choices=SUPPORTED_IMPLS, default="sdpa")
    parser.add_argument("--position-mode", choices=POSITION_MODES, default="reset")
    parser.add_argument("--attention-mask-mode", choices=MASK_MODES, default="none")
    parser.add_argument("--hybrid-attention", default=None)
    parser.add_argument("--device", default="cpu")


def _spec_from_args(args: argparse.Namespace) -> LayoutSpec:
    return LayoutSpec(
        segments=_parse_segments(args.segments),
        attention_type=args.attention_type,
        sliding_window=args.sliding_window,
        attn_implementation=args.attn_implementation,
        position_mode=args.position_mode,
        attention_mask_mode=args.attention_mask_mode,
        hybrid_attention=args.hybrid_attention,
        device=args.device,
    )


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False))


def _print_summary(result: Any) -> None:
    print(f"verdict: {result.verdict}")
    if result.reasons:
        for reason in result.reasons:
            print(f"reason: {reason}")
        return
    print(f"segments: {list(result.segments)} (length {result.sequence_length})")
    print(f"transformers_mask_kind: {result.transformers_mask_kind}")
    print(f"forbidden_edge_count: {result.forbidden_edge_count}")
    print(f"forbidden_influence: {result.forbidden_influence:.6g}")
    print(f"cross_example_activation_change: {result.cross_example_activation_change:.6g}")
    print(f"numerical_verified: {result.numerical_verified} (max abs error {result.numerical_max_abs_error:.3e})")
    if result.offending_pairs:
        print("top_offending_pairs:")
        for pair in result.offending_pairs[:5]:
            print(
                f"  q={pair['query_index']} k={pair['key_index']} "
                f"segments {pair['source_segment']}->{pair['target_segment']} "
                f"weight={pair['attention_weight']}"
            )
    if result.recommendation:
        print("recommendations:")
        for rec in result.recommendation:
            print(f"  - {rec['strategy']}: {rec['description']}")


def _cmd_analyze(args: argparse.Namespace) -> int:
    try:
        spec = _spec_from_args(args)
    except argparse.ArgumentTypeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    result = analyze_layout(spec)
    if args.json:
        payload = result.to_dict(include_heatmap=args.heatmap)
        payload["library_versions"] = library_versions()
        if args.repair:
            payload["repair"] = repair_layout(spec)
        _print_json(payload)
    else:
        _print_summary(result)
        if args.repair:
            rep = repair_layout(spec)
            print(f"repair_verified: {rep['verified']} strategy={rep['strategy_used']}")
    if args.repair and not args.json:
        pass
    if args.fail_on_leak and result.verdict == VERDICT_LEAK:
        return 1
    if args.fail_on_unknown and result.verdict == VERDICT_UNKNOWN:
        return 1
    return 0


def _cmd_repair(args: argparse.Namespace) -> int:
    try:
        spec = _spec_from_args(args)
    except argparse.ArgumentTypeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    repair = repair_layout(spec, strategy=args.strategy)
    if args.json:
        _print_json(repair)
    else:
        print(f"verified: {repair['verified']}")
        print(f"strategy_used: {repair['strategy_used']}")
        for candidate in repair.get("candidates", []):
            print(
                f"  candidate: {candidate.get('strategy')} verified={candidate.get('verified')} "
                f"permitted_edge_losses={candidate.get('permitted_edge_losses')} "
                f"forbidden_influence={candidate.get('forbidden_influence')}"
            )
        if repair.get("reasons"):
            for reason in repair["reasons"]:
                print(f"reason: {reason}")
    if args.fail_if_unverified and not repair["verified"]:
        return 1
    return 0


def _cmd_versions(_args: argparse.Namespace) -> int:
    print(json.dumps(library_versions(), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="packfence",
        description=(
            "Check which tokens in a packed training sequence can attend to each other "
            "under the selected attention/mask configuration; verify repairs numerically."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="analyze one packed layout configuration")
    _add_layout_arguments(analyze)
    analyze.add_argument("--json", action="store_true", help="emit full JSON result")
    analyze.add_argument("--heatmap", action="store_true", help="include attention weight heatmap in JSON")
    analyze.add_argument("--repair", action="store_true", help="also compute and verify a repair")
    analyze.add_argument("--fail-on-leak", action="store_true", help="exit 1 if verdict is LEAK")
    analyze.add_argument("--fail-on-unknown", action="store_true", help="exit 1 if verdict is UNKNOWN")
    analyze.set_defaults(func=_cmd_analyze)

    repair = sub.add_parser("repair", help="compute and verify an isolation repair")
    _add_layout_arguments(repair)
    repair.add_argument(
        "--strategy",
        choices=["auto", "explicit_block_4d_mask", "reset_position_ids"],
        default="auto",
    )
    repair.add_argument("--json", action="store_true", help="emit full JSON result")
    repair.add_argument("--fail-if-unverified", action="store_true")
    repair.set_defaults(func=_cmd_repair)

    versions = sub.add_parser("versions", help="print pinned library versions")
    versions.set_defaults(func=_cmd_versions)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
