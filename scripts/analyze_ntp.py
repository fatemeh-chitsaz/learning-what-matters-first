"""Normalized Tuning Progress (NTP) of each TimesFM module during full fine-tuning.

Step 1 trains with full fine-tuning and saves a checkpoint after EVERY epoch
(~800 MB each). Step 2 takes the best-validation epoch as the target and
computes NTP_t = (theta_t - theta_{t-1}) . GAV / ||GAV||^2 per module.

Example:
    python scripts/analyze_ntp.py --data data/sp500.csv --out checkpoints/ntp
"""

import argparse
import glob
import os

import pandas as pd

from learning_what_matters import config, data, pipeline, training, weight_analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/sp500.csv")
    parser.add_argument("--out", default="checkpoints/ntp")
    parser.add_argument("--skip-training", action="store_true", help="reuse saved epoch checkpoints")
    parser.add_argument("--backend", default="gpu", choices=["gpu", "cpu", "tpu"])
    args = parser.parse_args()

    tfm = training.load_pretrained_timesfm(args.backend)
    stocks = data.build_datasets(args.data, config.SP100_TICKERS)
    method = pipeline.build_method("full", tfm)
    trainer = training.Trainer(training.build_task(method.model_cfg, method.learner()), stocks.num_ts)
    init = pipeline.init_from_pretrained(method, trainer, stocks, tfm._train_state.mdl_vars["params"])

    val_losses = []
    if not args.skip_training:
        from paxml import checkpoints
        from praxis import py_utils

        def save_epoch(epoch, replicated):
            state = py_utils.maybe_unreplicate_for_fully_replicated(replicated)
            checkpoints.save_checkpoint(state, os.path.join(args.out, f"epoch{epoch + 1}"), overwrite=True)
            val_losses.append(trainer.eval_loss(replicated, stocks.val_batches))

        training.fit(trainer, init, stocks, os.path.join(args.out, "best"), on_epoch_end=save_epoch)
        pd.Series(val_losses, name="val_loss").to_csv(os.path.join(args.out, "val_losses.csv"))
    else:
        val_losses = pd.read_csv(os.path.join(args.out, "val_losses.csv"))["val_loss"].tolist()

    n_epochs = len(glob.glob(os.path.join(args.out, "epoch*")))
    target = int(pd.Series(val_losses).idxmin()) + 1  # best-validation epoch
    snapshots = [init.mdl_vars["params"]["core_layer"]] + [
        training.restore(init, os.path.join(args.out, f"epoch{t}")).mdl_vars["params"]["core_layer"]
        for t in range(1, n_epochs + 1)
    ]
    # GAV uses the target epoch; NTP is reported for every epoch (pre- and post-target).
    full = weight_analysis.normalized_tuning_progress(snapshots, target=target)
    pre = full[full["epoch"] <= target]
    print("Mean NTP before the target epoch:\n", pre.drop(columns="epoch").mean().sort_values(ascending=False))
    full["phase"] = ["pre-target" if t <= target else "post-target" for t in full["epoch"]]
    full.to_csv(os.path.join(args.out, "ntp.csv"), index=False)


if __name__ == "__main__":
    main()
