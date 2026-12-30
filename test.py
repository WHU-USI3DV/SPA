"""Evaluate SPA depth without training caches."""
import argparse
import json
from pathlib import Path

from runtime import evaluate, loader, model, restore, protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/o.json")
    parser.add_argument("--checkpoint", help="Override the configured checkpoint")
    parser.add_argument("--split", help="Override the configured test split")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--depth-axis", choices=("z", "radial"), default="z",
                        help="Camera z (paper) or radial distance (legacy evaluation)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    split, checkpoint = protocol(config)
    split = args.split or split
    net = model(config, args.device)
    restore(net, args.checkpoint or checkpoint)
    batches = loader(config, split, limit=args.limit)
    metrics = evaluate(net, batches, args.device, depth_axis=args.depth_axis)
    metrics.update(split=split, partial=bool(args.limit))
    report = json.dumps(metrics, indent=2)
    Path(args.output).write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
