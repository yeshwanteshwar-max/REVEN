#!/usr/bin/env python3
"""Train/evaluate an offline RAVEN semantic-segmentation candidate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Support invoking this script from a source checkout without requiring an editable install.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from raven_learning.vision_training import train_model, validate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Dataset root with images/{train,val,test} and masks/{train,val,test}")
    parser.add_argument("--output", default="models", help="Candidate output root (never the active runtime model path)")
    parser.add_argument("--base-model", default="nvidia/segformer-b0-finetuned-cityscapes-1024-1024")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--validate-only", action="store_true", help="Validate paired files and class IDs without importing torch")
    args = parser.parse_args()
    report = validate_dataset(args.dataset)
    if args.validate_only:
        print(json.dumps({"valid": True, "counts": {key: value["sample_count"] for key, value in report["splits"].items()}}, indent=2))
        return 0
    result = train_model(args.dataset, args.output, base_model=args.base_model, epochs=args.epochs,
                         batch_size=args.batch_size, learning_rate=args.learning_rate,
                         image_size=args.image_size, device=None if args.device == "auto" else args.device, seed=args.seed)
    print(json.dumps({"candidate_dir": str(Path(result["candidate_dir"]).resolve()), "metadata": result["metadata"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
