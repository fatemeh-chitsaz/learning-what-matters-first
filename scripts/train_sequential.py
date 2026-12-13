"""Sequential layer-wise fine-tuning (ours) or a Gradual-Unfreezing baseline.

Example:
    python scripts/train_sequential.py --plan sequential --data data/sp500.csv --out checkpoints/sequential
    python scripts/train_sequential.py --plan if_gu   # Input-First Gradual Unfreezing
    python scripts/train_sequential.py --plan gu      # original Gradual Unfreezing
"""

import argparse
import json
import os

from learning_what_matters import config, data, evaluation, sequential, training


def evaluate(tfm, stocks, split="test"):
    batches = stocks.test_batches if split == "test" else stocks.val_batches
    return evaluation.mean_mse(list(evaluation.forecaster_predictions(batches, tfm)), stocks.scalers)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", default="sequential", choices=sequential.PLANS)
    parser.add_argument("--data", default="data/sp500.csv")
    parser.add_argument("--out", default=None, help="default: checkpoints/<plan>")
    parser.add_argument("--start-phase", type=int, default=0, help="resume from this phase index")
    parser.add_argument("--best-eval-loss", type=float, default=1e7, help="best val loss so far (when resuming)")
    parser.add_argument("--backend", default="gpu", choices=["gpu", "cpu", "tpu"])
    args = parser.parse_args()
    out = args.out or f"checkpoints/{args.plan}"

    tfm = training.load_pretrained_timesfm(args.backend)
    in_domain = data.build_datasets(args.data, config.SP100_TICKERS)
    best_loss, best_phase = sequential.run_plan(
        args.plan, tfm, in_domain, out, start_phase=args.start_phase, best_eval_loss=args.best_eval_loss
    )

    # Evaluate the overall best checkpoint (last phase that improved validation loss).
    if best_phase is not None:
        from timesfm import patched_decoder
        from praxis import pax_fiddle

        model_cfg = pax_fiddle.Config(patched_decoder.PatchedDecoderFinetuneModel, core_layer_tpl=tfm.model_p)
        trainer = training.Trainer(training.build_task(model_cfg, training.build_learner()), in_domain.num_ts)
        states = training.restore(trainer.init_states(in_domain.sample_train_batch()),
                                  os.path.join(out, f"phase{best_phase}"))
        tfm._train_state.mdl_vars["params"] = states.mdl_vars["params"]["core_layer"]
        tfm.jit_decode()

    out_domain = data.build_datasets(args.data, config.OOD_TICKERS, work_csv="stock_data_ood.csv")
    results = {
        "plan": args.plan,
        "best_phase": best_phase,
        "best_val_loss": best_loss,
        "val_mse": evaluate(tfm, in_domain, "val"),
        "test_mse_in_domain": evaluate(tfm, in_domain),
        "test_mse_out_of_domain": evaluate(tfm, out_domain),
    }
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
