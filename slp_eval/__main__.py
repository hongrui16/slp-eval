"""Command line evaluation for one paired NPZ file."""
import argparse
import json

import numpy as np

from . import frame_alignment, motion_scores, reference_ratio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", help="NPZ with aligned generated and recorded arrays")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", action="store_true", help="Score one pair of frame sequences")
    parser.add_argument("--demo", action="store_true", help="Run three synthetic controls")
    args = parser.parse_args()
    if args.demo:
        if args.file or args.frames:
            parser.error("Use --demo alone")
        y = np.arange(8, dtype=float)[:, None]
        result = {key: motion_scores(x, y, seed=args.seed)
                  for key, x in [("paired", y), ("reversed", y[::-1]), ("constant", y * 0)]}
    else:
        if not args.file:
            parser.error("Specify an NPZ file or --demo")
        with np.load(args.file, allow_pickle=False) as data:
            x, y = data["generated"], data["recorded"]
            if args.frames:
                result = frame_alignment(x, y, seed=args.seed)
            else:
                result = motion_scores(x, y, seed=args.seed, permutation=data.get("permutation"))
                if "same_pairs" in data or "different_pairs" in data:
                    result["rho_faith_ref"] = reference_ratio(
                        y, data["same_pairs"], data["different_pairs"])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
