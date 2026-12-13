"""End-to-end helpers: build a method, train N runs, evaluate checkpoints."""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Callable, Optional

import numpy as np

from . import config, evaluation, strategies, training

#: This repository has no adapter methods (see the dual-adaptation-tsfm repo).
DUAL_METHODS = {}
METHODS = sorted(DUAL_METHODS) + sorted(strategies.STRATEGIES)


@dataclasses.dataclass
class Method:
    """Everything needed to train / evaluate one fine-tuning method."""

    name: str
    model_cfg: object
    learner_kwargs: dict
    uses_adapter: bool

    def learner(self):
        return training.build_learner(**self.learner_kwargs)


def build_method(name: str, tfm) -> Method:
    """Creates the PAX model config + learner settings for ``name``.

    Note: for LoRA this also inserts LoRA layers into ``tfm`` (in place).
    """
    if name in DUAL_METHODS:
        from . import dual_adapter

        return Method(
            name=name,
            model_cfg=dual_adapter.build_model(**DUAL_METHODS[name]),
            learner_kwargs=dict(exclusion=dual_adapter.DUAL_EXCLUSION),
            uses_adapter=True,
        )
    strategy = strategies.get(name)
    model_cfg = strategies.build_plain_model(tfm)
    if strategy.lora_rank:
        strategies.add_lora(tfm, model_cfg, strategy.lora_rank)
    return Method(
        name=name,
        model_cfg=model_cfg,
        learner_kwargs=dict(
            exclusion=strategy.exclusion, inclusion=strategy.inclusion, **strategy.learner_kwargs
        ),
        uses_adapter=False,
    )


def init_from_pretrained(method: Method, trainer: training.Trainer, data, pretrained_params):
    """Fresh states whose backbone holds the pretrained TimesFM weights."""
    states = trainer.init_states(data.sample_train_batch())
    core = states.mdl_vars["params"]["core_layer"]
    if method.uses_adapter:
        for name in ("freq_emb", "horizon_ff_layer", "input_ff_layer", "stacked_transformer_layer"):
            core[name] = pretrained_params[name]
    else:
        states.mdl_vars["params"]["core_layer"] = pretrained_params
    return states


def evaluate_states(method: Method, trainer, states, tfm, data, split: str = "test", ticker: Optional[str] = None):
    """MSE (price space, mean over stocks) of ``states`` on ``split``."""
    batches = data.test_batches if split == "test" else data.val_batches
    if method.uses_adapter:
        from paxml import trainer_lib

        replicated = trainer_lib.replicate_model_state(states)
        preds = list(evaluation.eval_step_predictions(batches, trainer, replicated))
    else:
        tfm._train_state.mdl_vars["params"] = states.mdl_vars["params"]["core_layer"]
        tfm.jit_decode()
        preds = list(evaluation.forecaster_predictions(batches, tfm))
    if ticker:
        return evaluation.ticker_mse(preds, data.scalers, ticker)
    return evaluation.mean_mse(preds, data.scalers)


def train_runs(
    method_name: str,
    prices_csv: str,
    out_dir: str,
    num_runs: int = config.NUM_RUNS,
    backend: str = "gpu",
    ood: bool = True,
    log: Callable[[str], None] = print,
) -> dict:
    """Trains ``num_runs`` seeds of a method on S&P 100 and evaluates them.

    Writes ``<out_dir>/run{i}/`` checkpoints and ``<out_dir>/results.json``.
    """
    from . import data as data_lib

    tfm = training.load_pretrained_timesfm(backend)
    method = build_method(method_name, tfm)
    pretrained = tfm._train_state.mdl_vars["params"]
    in_domain = data_lib.build_datasets(prices_csv, config.SP100_TICKERS)
    out_domain = data_lib.build_datasets(prices_csv, config.OOD_TICKERS, work_csv="stock_data_ood.csv") if ood else None

    results = {"method": method_name, "runs": []}
    for run in range(num_runs):
        log(f"========== {method_name}: run {run + 1}/{num_runs} ==========")
        # As in the original notebooks every run starts from the same initial
        # state (seed 1234); run-to-run variation comes from non-deterministic
        # GPU kernels. This also makes the cross-run weight analysis meaningful.
        trainer = training.Trainer(training.build_task(method.model_cfg, method.learner()),
                                   in_domain.num_ts, seed=config.BASE_SEED)
        states = init_from_pretrained(method, trainer, in_domain, pretrained)
        if run == 0:
            params = states.mdl_vars["params"]
            log(f"total params: {training.count_params(params):,} | trainable: "
                f"{training.count_trainable_params(params, method.learner_kwargs.get('exclusion', ()), method.learner_kwargs.get('inclusion', ())):,}")

        ckpt = os.path.join(out_dir, f"run{run}")
        training.fit(trainer, states, in_domain, ckpt, log=log)
        best = training.restore(states, ckpt)

        row = {
            "run": run,
            "val_mse": evaluate_states(method, trainer, best, tfm, in_domain, "val"),
            "test_mse_in_domain": evaluate_states(method, trainer, best, tfm, in_domain, "test"),
            "test_mse_aapl": evaluate_states(method, trainer, best, tfm, in_domain, "test", "AAPL"),
        }
        if out_domain is not None:
            row["test_mse_out_of_domain"] = evaluate_states(method, trainer, best, tfm, out_domain, "test")
        tfm._train_state.mdl_vars["params"] = pretrained  # undo evaluation side effect
        log(json.dumps(row))
        results["runs"].append(row)

    for key in [k for k in results["runs"][0] if k != "run"]:
        results[f"mean_{key}"] = float(np.mean([r[key] for r in results["runs"]]))
    results["best_run_by_val"] = int(np.argmin([r["val_mse"] for r in results["runs"]]))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results
