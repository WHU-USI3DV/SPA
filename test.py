"""Evaluate SPA depth without training caches."""
import argparse
import json
from pathlib import Path

from runtime import evaluate, loader, model, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paper.json")
    parser.add_argument("--checkpoint", default="pretrained/sasp_best.pth")
    parser.add_argument("--split", default="test_mount5200_20260922")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--depth-axis", choices=("z", "radial"), default="z",
                        help="Camera z (paper) or radial distance (legacy evaluation)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    net = model(config, args.device)
    restore(net, args.checkpoint)
    batches = loader(config, args.split, limit=args.limit)
    metrics = evaluate(net, batches, args.device, depth_axis=args.depth_axis)
    metrics.update(split=args.split, partial=bool(args.limit))
    report = json.dumps(metrics, indent=2)
    Path(args.output).write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
