"""PAX training utilities shared by every fine-tuning strategy.

This is the training loop used for the paper, factored into functions:
pmap-ed train/eval steps, early stopping on the validation loss (patience 5)
and one checkpoint per run holding the best validation state.
"""

from __future__ import annotations

import dataclasses
import gc
import os
import re
from typing import Callable, Optional, Sequence

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PMAP_USE_TENSORSTORE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from paxml import checkpoint_types, checkpoints, learners, tasks_lib, trainer_lib  # noqa: E402
from praxis import optimizers, pax_fiddle, py_utils, schedules  # noqa: E402
from tqdm import tqdm  # noqa: E402

from . import config  # noqa: E402

NestedMap = py_utils.NestedMap


# --------------------------------------------------------------------------- #
# Backbone                                                                     #
# --------------------------------------------------------------------------- #
def load_pretrained_timesfm(backend: str = "gpu"):
    """Loads the pretrained TimesFM 1.0-200m forecaster (inference API)."""
    import timesfm

    tfm = timesfm.TimesFm(
        context_len=config.CONTEXT_LEN,
        horizon_len=config.HORIZON_LEN,
        input_patch_len=config.INPUT_PATCH_LEN,
        output_patch_len=config.OUTPUT_PATCH_LEN,
        num_layers=config.NUM_LAYERS,
        model_dims=config.MODEL_DIMS,
        backend=backend,
    )
    tfm.load_from_checkpoint(repo_id=config.TIMESFM_REPO_ID)
    return tfm


# --------------------------------------------------------------------------- #
# Learner / task                                                               #
# --------------------------------------------------------------------------- #
def build_learner(
    exclusion: Sequence[str] = (),
    inclusion: Sequence[str] = (),
    learning_rate: float = 1e-2,
    lr_initial: float = 1e-3,
    lr_final: float = 1e-4,
    total_steps: int = 40000,
    epsilon: float = 1e-7,
    clip_threshold: float = 1e2,
    ema_decay: float = 0.9999,
    lr_schedule=None,
):
    """Adam + cosine decay learner.

    ``exclusion`` / ``inclusion`` are regexes over parameter paths that decide
    which weights are frozen / trained (this is how every strategy is defined).
    """
    if lr_schedule is None:
        lr_schedule = pax_fiddle.Config(
            schedules.Cosine,
            initial_value=lr_initial,
            final_value=lr_final,
            total_steps=total_steps,
        )
    return pax_fiddle.Config(
        learners.Learner,
        name="learner",
        loss_name="avg_qloss",
        optimizer=pax_fiddle.Config(
            optimizers.Adam,
            epsilon=epsilon,
            clip_threshold=clip_threshold,
            learning_rate=learning_rate,
            lr_schedule=lr_schedule,
            ema_decay=ema_decay,
        ),
        bprop_variable_exclusion=list(exclusion),
        bprop_variable_inclusion=list(inclusion),
    )


def build_task(model_cfg, learner_cfg):
    """Wraps model + learner into a single-device-mesh PAX task."""
    task = tasks_lib.SingleTask(
        name="ts-learn",
        model=model_cfg,
        train=tasks_lib.SingleTask.Train(learner=learner_cfg),
    )
    task.model.ici_mesh_shape = [1, 1, 1]
    task.model.mesh_axis_names = ["replica", "data", "mdl"]
    return task


# --------------------------------------------------------------------------- #
# Batches                                                                      #
# --------------------------------------------------------------------------- #
def process_train_batch(batch, num_ts: int) -> NestedMap:
    """[B, num_ts, T] -> [B * num_ts, T] (row = window * num_ts + stock)."""
    past_ts = batch[0].reshape(len(batch[2]) * num_ts, -1)
    actual_ts = batch[3].reshape(len(batch[2]) * num_ts, -1)
    return NestedMap(input_ts=past_ts, actual_ts=actual_ts)


def process_eval_batch(batch) -> NestedMap:
    return NestedMap(input_ts=batch[0], actual_ts=batch[3])


def reshape_for_pmap(batch, num_devices: int):
    def _reshape(x):
        return jnp.reshape(x, [num_devices, x.shape[0] // num_devices] + list(x.shape[1:]))

    return jax.tree.map(_reshape, batch)


# --------------------------------------------------------------------------- #
# Trainer                                                                      #
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class Trainer:
    """pmap-ed train / eval steps for one PAX task."""

    task: object
    num_ts: int
    seed: int = config.BASE_SEED

    def __post_init__(self):
        self.num_devices = jax.local_device_count()
        self.key = jax.random.PRNGKey(seed=self.seed)
        self.key, train_key, eval_key = jax.random.split(self.key, 3)
        self.train_seed = jax.random.split(train_key, num=self.num_devices)
        self.eval_seed = jax.random.split(eval_key, num=self.num_devices)
        task = self.task
        self.p_train_step = jax.pmap(
            lambda s, k, x: trainer_lib.train_step_single_learner(task, s, k, x),
            axis_name="batch",
        )
        self.p_eval_step = jax.pmap(
            lambda s, k, x: trainer_lib.eval_step_single_learner(task, s.to_eval_state(), k, x),
            axis_name="batch",
        )

    def init_states(self, sample_batch):
        """Initialises (random) model + optimizer states with the right shapes."""
        self.key, init_key = jax.random.split(self.key)
        states, _ = trainer_lib.initialize_model_state(
            self.task,
            init_key,
            process_train_batch(sample_batch, self.num_ts),
            checkpoint_type=checkpoint_types.CheckpointType.GDA,
        )
        return states

    def train_epoch(self, states, train_batches):
        losses = []
        for batch in tqdm(train_batches.as_numpy_iterator(), desc="train"):
            batch = reshape_for_pmap(process_train_batch(batch, self.num_ts), self.num_devices)
            states, out = self.p_train_step(states, self.train_seed, batch)
            losses.append(out.loss[0])
        return states, float(np.mean(losses))

    def eval_loss(self, states, batches) -> float:
        losses = []
        for batch in batches.as_numpy_iterator():
            batch = reshape_for_pmap(process_eval_batch(batch), self.num_devices)
            _, out = self.p_eval_step(states, self.eval_seed, batch)
            losses.append(out.loss[0])
        return float(np.mean(losses))


def fit(
    trainer: Trainer,
    states,
    data,
    checkpoint_dir: str,
    num_epochs: int = config.NUM_EPOCHS,
    patience: int = config.PATIENCE,
    best_eval_loss: float = 1e7,
    on_epoch_end: Optional[Callable] = None,
    log: Callable[[str], None] = print,
):
    """Trains with early stopping; saves the best validation state.

    Returns ``(replicated_states, best_eval_loss, improved)`` where ``improved``
    tells whether any epoch beat the incoming ``best_eval_loss``.
    """
    replicated = trainer_lib.replicate_model_state(states)
    bad_epochs, improved = 0, False
    for epoch in range(num_epochs):
        replicated, train_loss = trainer.train_epoch(replicated, data.train_batches)
        val_loss = trainer.eval_loss(replicated, data.val_batches)
        log(f"epoch {epoch}: train loss {train_loss:.6f} | val loss {val_loss:.6f}")
        if on_epoch_end is not None:
            on_epoch_end(epoch, replicated)

        if val_loss < best_eval_loss or np.isnan(val_loss):
            best_eval_loss, bad_epochs, improved = val_loss, 0, True
            unreplicated = py_utils.maybe_unreplicate_for_fully_replicated(replicated)
            checkpoints.save_checkpoint(unreplicated, checkpoint_dir, overwrite=True)
            del unreplicated
            gc.collect()
        else:
            bad_epochs += 1
            log(f"patience: {bad_epochs}/{patience}")
            if bad_epochs >= patience:
                log("Early stopping.")
                break
    return replicated, best_eval_loss, improved


def restore(states, checkpoint_dir: str):
    """Restores a checkpoint saved by :func:`fit` into ``states``' structure."""
    return checkpoints.restore_checkpoint(states, checkpoint_dir)


# --------------------------------------------------------------------------- #
# Parameter counting                                                           #
# --------------------------------------------------------------------------- #
def _leaves(params, prefix=""):
    for key, value in params.items():
        path = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            yield from _leaves(value, path)
        else:
            yield path, value


def count_params(params) -> int:
    return int(sum(v.size for _, v in _leaves(params)))


def count_trainable_params(params, exclusion: Sequence[str] = (), inclusion: Sequence[str] = ()) -> int:
    """Counts weights that the learner will update (PAX include/exclude logic)."""
    total = 0
    for path, value in _leaves(params):
        included = not inclusion or any(re.match(p, path) for p in inclusion)
        excluded = any(re.match(p, path) for p in exclusion)
        if included and not excluded:
            total += value.size
    return int(total)
