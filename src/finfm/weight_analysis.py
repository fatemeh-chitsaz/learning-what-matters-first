"""Analysing how weights move during fine-tuning.

* :func:`weight_changes`   -- per-parameter change between two checkpoints.
* :func:`cross_run_similarity` -- how similar the learned updates are across
  runs (seeds) or across stock universes; used for the *stability* and
  *transferability* plots of the Dual Adaptation paper.
* :func:`normalized_tuning_progress` -- NTP of "Learning What Matters First":
  NTP_t = (delta_t . GAV) / ||GAV||^2 with GAV = theta_T - theta_0.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


def flatten(params, prefix: str = "") -> Dict[str, np.ndarray]:
    """Nested parameter dict -> {"a/b/c": array}."""
    out = {}
    for key, value in params.items():
        path = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            out.update(flatten(value, path))
        else:
            out[path] = np.asarray(value)
    return out


def weight_changes(initial, finetuned) -> pd.DataFrame:
    """Absolute / signed / normalised change of every parameter tensor."""
    initial, finetuned = flatten(initial), flatten(finetuned)
    rows = []
    for name, w0 in initial.items():
        diff = finetuned[name] - w0
        absdiff = np.abs(diff)
        rows.append({
            "layer": name,
            "shape": w0.shape,
            "abs_change": absdiff.sum(),
            "change": diff.sum(),
            "normalized_change": absdiff.sum() / w0.size,
            "relative_change": absdiff.sum() / (np.abs(w0).sum() + 1e-12),
            "max_abs_change": absdiff.max(),
            "std_change": diff.std(),
        })
    return pd.DataFrame(rows)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-12 and nb > 1e-12 else float("nan")


def cross_run_similarity(initial, runs: Sequence, prefix_filter: str = "") -> pd.DataFrame:
    """Mean pairwise cosine similarity of the updates (theta_run - theta_0).

    Higher similarity across seeds = more *stable* learned structure; across
    models trained on different stocks = more *transferable* structure.
    """
    initial = flatten(initial)
    runs = [flatten(r) for r in runs]
    rows = []
    for name, w0 in initial.items():
        if prefix_filter and prefix_filter not in name:
            continue
        deltas = [(r[name] - w0).ravel() for r in runs]
        sims = [_cosine(deltas[i], deltas[j])
                for i in range(len(deltas)) for j in range(i + 1, len(deltas))]
        rows.append({
            "param": name,
            "mean_cosine_similarity": float(np.nanmean(sims)) if sims else float("nan"),
            "mean_abs_change": float(np.mean([np.abs(d).sum() for d in deltas])),
        })
    return pd.DataFrame(rows)


def group_of(name: str) -> str:
    """Maps a parameter path to one of TimesFM's four modules."""
    for group in ("freq_emb", "input_ff_layer", "horizon_ff_layer"):
        if group in name:
            return group
    return "stacked_transformer_layer" if "stacked_transformer_layer" in name else "other"


def normalized_tuning_progress(snapshots: List, target: int = -1, groups: Iterable[str] = None) -> pd.DataFrame:
    """NTP per module and epoch.

    Args:
      snapshots: parameter dicts [theta_0, theta_1, ...] saved after every epoch.
      target: index of the target (best-validation) snapshot; default: last.
    Returns:
      DataFrame with one row per epoch t >= 1 and one column per module.
    """
    flats = [flatten(s) for s in snapshots]
    names = list(flats[0])
    gav = {n: (flats[target][n] - flats[0][n]).ravel() for n in names}
    groups = list(groups) if groups else sorted({group_of(n) for n in names})
    rows = []
    for t in range(1, len(flats)):
        row = {"epoch": t}
        for g in groups:
            members = [n for n in names if group_of(n) == g]
            delta = np.concatenate([(flats[t][n] - flats[t - 1][n]).ravel() for n in members])
            target = np.concatenate([gav[n] for n in members])
            row[g] = float(delta @ target / (target @ target + 1e-12))
        rows.append(row)
    return pd.DataFrame(rows)
