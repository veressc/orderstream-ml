"""Command-line entry point for the local demo and a read-only replay."""

import argparse
import json

from .pipeline import demo, replay


def main():
    parser = argparse.ArgumentParser(description="OrderStream delivery risk lab")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("demo", help="Generate orders, train, evaluate, and replay")
    build.add_argument("--rows", type=int, default=100_000, help="Orders before retries (min 2000)")
    build.add_argument("--seed", type=int, default=42, help="Unsigned 32-bit seed")
    inspect = commands.add_parser("inspect", help="Replay one checkout from the test window")
    inspect.add_argument("order_id", type=int)
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            print(json.dumps(replay(args.order_id), indent=2))
            return
        print(
            f"Generating {args.rows:,} synthetic orders and training locally...",
            flush=True,
        )
        report = demo(args.rows, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Selected threshold: {report['threshold']:.2f}")
    for name, result in report["test"].items():
        print(
            f"{name:>8} | precision {result['precision']:.3f} | recall {result['recall']:.3f}"
            f" | F1 {result['f1']:.3f} | cost/1000 {result['cost_per_1000']:.2f}"
        )
    for item in report["agent_examples"]:
        print(f"Dry run: {item['action']} | python -m orderstream inspect {item['order_id']}")
    print("Report: artifacts/metrics.json")


if __name__ == "__main__":
    main()
