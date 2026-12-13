"""Train a baseline (full, LoRA, BitFit, LayerNorm, residual-only) for several seeds.

Example:
    python scripts/train.py --method lora --data data/sp500.csv --out checkpoints/lora
"""

import argparse

from learning_what_matters import config, pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=pipeline.METHODS)
    parser.add_argument("--data", default="data/sp500.csv", help="wide CSV of daily close prices")
    parser.add_argument("--out", default=None, help="checkpoint directory (default: checkpoints/<method>)")
    parser.add_argument("--runs", type=int, default=config.NUM_RUNS)
    parser.add_argument("--backend", default="gpu", choices=["gpu", "cpu", "tpu"])
    parser.add_argument("--no-ood", action="store_true", help="skip the out-of-domain evaluation")
    args = parser.parse_args()

    results = pipeline.train_runs(
        args.method, args.data, args.out or f"checkpoints/{args.method}",
        num_runs=args.runs, backend=args.backend, ood=not args.no_ood,
    )
    print({k: v for k, v in results.items() if k.startswith(("mean_", "best_"))})


if __name__ == "__main__":
    main()
