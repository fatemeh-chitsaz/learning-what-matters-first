"""Layer-wise sequential fine-tuning of TimesFM and Gradual-Unfreezing baselines.

A *plan* is a list of phases; each phase is the list of parameter-path
prefixes that are trainable in that phase (everything else is frozen).

* ``sequential`` (ours) -- ONE module per phase, in the order given by the
  NTP analysis: freq_emb -> input_ff -> transformer 0..19 -> horizon_ff.
  A phase runs while validation loss beats the best value so far
  (across all phases); after ``patience`` bad epochs we move on.
* ``gu`` -- Gradual Unfreezing (Howard & Ruder, 2018): cumulative, from the
  output layer down to the input, with discriminative learning rates
  (/2.6 per layer) and a slanted-triangular schedule.
* ``if_gu`` -- Input-First Gradual Unfreezing: the same, but starting from the
  input side (freq_emb, input_ff, transformer 0..19).
* ``adaptive`` -- extra experiment: like ``sequential`` but horizon_ff is
  tuned third (right after the input modules).
"""

from __future__ import annotations

import os
from typing import Callable, List

import jax.numpy as jnp
from praxis import pax_fiddle, py_utils, schedules

from . import config, training

FREQ = "core_layer/freq_emb"
INPUT = "core_layer/input_ff_layer"
HORIZON = "core_layer/horizon_ff_layer"
STACK = "core_layer/stacked_transformer_layer"


def block(i: int) -> str:
    return f"{STACK}/x_layers_{i}/"


BLOCKS = [block(i) for i in range(config.NUM_LAYERS)]


def _cumulative(order: List[str]) -> List[List[str]]:
    return [order[: k + 1] for k in range(len(order))]


def build_plan(name: str) -> List[List[str]]:
    """Returns the phases of a plan (see module docstring)."""
    if name == "sequential":
        return [[m] for m in [FREQ, INPUT, *BLOCKS, HORIZON]]
    if name == "adaptive":
        return [[m] for m in [FREQ, INPUT, HORIZON, *BLOCKS]]
    if name == "if_gu":
        # [freq], [freq, input], [freq, input, block0], ... then everything.
        return _cumulative([FREQ, INPUT, *BLOCKS]) + [[FREQ, INPUT, STACK, HORIZON]]
    if name == "gu":
        # [horizon], [horizon, block19], ..., [.., block0, input], [.., freq], all.
        return _cumulative([HORIZON, *reversed(BLOCKS), INPUT, FREQ]) + [[HORIZON, STACK, INPUT, FREQ]]
    raise ValueError(f"unknown plan {name!r}; choose from {PLANS}")


PLANS = ["sequential", "gu", "if_gu", "adaptive"]
USES_DISCRIMINATIVE_LR = {"gu", "if_gu"}


def exclusion_for(phase: List[str]) -> List[str]:
    """Freezes every parameter whose path matches none of ``phase``."""
    return [rf"^(?!.*({'|'.join(phase)})).*"] if phase else [r".*"]


# --------------------------------------------------------------------------- #
# Gradual-Unfreezing extras: slanted triangular LR + discriminative LR         #
# --------------------------------------------------------------------------- #
class SlantedTriangularSchedule(schedules.BaseSchedule):
    """ULMFiT's slanted triangular learning-rate schedule (as a multiplier)."""

    def __init__(self, total_steps: int, max_lr: float = 0.01, cut_frac: float = 0.1, ratio: float = 32.0):
        super().__init__()
        self.total_steps = float(total_steps)
        self.max_lr = float(max_lr)
        self.cut_frac = float(cut_frac)
        self.ratio = float(ratio)

    def value_at(self, step: jnp.ndarray) -> jnp.ndarray:
        step = step.astype(jnp.float32)
        cut = self.total_steps * self.cut_frac
        p = jnp.where(step < cut, step / cut, 1.0 - (step - cut) / (self.total_steps - cut))
        return self.max_lr * (1.0 + p * (self.ratio - 1.0)) / self.ratio


GU_LEARNER = dict(
    learning_rate=1e-3,
    lr_schedule=pax_fiddle.Config(
        SlantedTriangularSchedule, max_lr=0.01, cut_frac=0.1, ratio=32, total_steps=40000
    ),
)

#: Gradient multipliers of the current phase (read by the patched learner).
_layer_scales: dict = {}


def discriminative_scales(phase: List[str], base: float = 1.0, factor: float = 2.6) -> dict:
    """The i-th module of the phase gets learning rate ``base / factor**i``."""
    return {path: base / (factor ** i) for i, path in enumerate(phase)}


def _scale_tree(tree, prefix=""):
    if isinstance(tree, dict):
        return {k: _scale_tree(v, f"{prefix}/{k}" if prefix else k) for k, v in tree.items()}
    for pattern, scale in _layer_scales.items():
        if prefix.startswith(pattern):
            return tree * scale
    return tree


def install_discriminative_lr() -> None:
    """Patches PAX's ``Learner.apply_gradient`` to scale gradients per module."""
    import paxml.learners as pax_learners

    if getattr(pax_learners.Learner.apply_gradient, "_discriminative", False):
        return
    original = pax_learners.Learner.apply_gradient

    def apply_gradient(self, vars_with_opt, grads, weight_params):
        if isinstance(grads, dict):
            if "params" in grads:
                grads["params"] = _scale_tree(grads["params"])
        else:
            grads = grads.replace(params=_scale_tree(grads.params))
        return original(self, vars_with_opt, grads, weight_params)

    apply_gradient._discriminative = True
    pax_learners.Learner.apply_gradient = apply_gradient


# --------------------------------------------------------------------------- #
# Running a plan                                                               #
# --------------------------------------------------------------------------- #
def run_plan(
    plan_name: str,
    tfm,
    data,
    out_dir: str,
    start_phase: int = 0,
    best_eval_loss: float = 1e7,
    log: Callable[[str], None] = print,
):
    """Runs every phase of a plan; returns ``(best_eval_loss, best_phase)``.

    ``tfm`` always holds the weights to start the next phase from: the best
    checkpoint of the phase if it improved, otherwise its last-epoch weights
    (this mirrors the original notebooks exactly). Use ``start_phase`` and
    ``best_eval_loss`` to resume an interrupted run.
    """
    from timesfm import patched_decoder

    plan = build_plan(plan_name)
    discriminative = plan_name in USES_DISCRIMINATIVE_LR
    if discriminative:
        install_discriminative_lr()
    model_cfg = pax_fiddle.Config(
        patched_decoder.PatchedDecoderFinetuneModel,
        name="patched_decoder_finetune",
        core_layer_tpl=tfm.model_p,
    )
    best_phase = None
    for k in range(start_phase, len(plan)):
        phase = plan[k]
        log(f"===== phase {k + 1}/{len(plan)}: training {phase} =====")
        _layer_scales.clear()
        if discriminative:
            _layer_scales.update(discriminative_scales(phase))

        learner = training.build_learner(exclusion=exclusion_for(phase), **(GU_LEARNER if discriminative else {}))
        trainer = training.Trainer(training.build_task(model_cfg, learner), data.num_ts)
        states = trainer.init_states(data.sample_train_batch())
        states.mdl_vars["params"]["core_layer"] = tfm._train_state.mdl_vars["params"]

        ckpt = os.path.join(out_dir, f"phase{k}")
        replicated, best_eval_loss, improved = training.fit(
            trainer, states, data, ckpt, best_eval_loss=best_eval_loss, log=log
        )
        if improved:
            best_phase = k
            states = training.restore(states, ckpt)
        else:
            states = py_utils.maybe_unreplicate_for_fully_replicated(replicated)
        tfm._train_state.mdl_vars["params"] = states.mdl_vars["params"]["core_layer"]
        tfm.jit_decode()
        log(f"phase {k + 1} done | improved={improved} | best val loss so far {best_eval_loss:.6f}")
    return best_eval_loss, best_phase
