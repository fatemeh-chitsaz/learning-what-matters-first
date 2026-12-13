"""MSE in price space, averaged over all stocks (the metric of both papers).

Two ways to get forecasts, exactly as in the paper experiments:

* ``forecaster_predictions`` -- load the fine-tuned backbone into the TimesFM
  inference API and read the median (q=0.5) head. Used for every strategy that
  keeps the original architecture (full / LoRA / BitFit / LayerNorm / ...).
* ``eval_step_predictions`` -- run the PAX eval step of a model with extra
  modules (Dual Adaptation) and read the point-forecast head.
"""

from __future__ import annotations

import numpy as np
from tqdm import tqdm

from . import config
from .training import process_train_batch, reshape_for_pmap


def forecaster_predictions(batches, tfm):
    """Yields ``(actuals, forecasts)`` per batch, shape [num_ts, horizon]."""
    for batch in tqdm(batches.as_numpy_iterator(), desc="forecast"):
        past, actuals = batch[0], batch[3]
        _, full = tfm.forecast(list(past), [0] * past.shape[0])
        yield actuals, full[:, : actuals.shape[1], config.MEDIAN_QUANTILE_INDEX]


def eval_step_predictions(batches, trainer, replicated_states):
    """Yields ``(actuals, forecasts)`` using the model's own eval step."""
    for batch in tqdm(batches.as_numpy_iterator(), desc="eval"):
        batch = reshape_for_pmap(process_train_batch(batch, trainer.num_ts), trainer.num_devices)
        _, out = trainer.p_eval_step(replicated_states, trainer.eval_seed, batch)
        actuals, forecasts = out.weighted_scalars["values"]
        yield actuals[0], forecasts[0]


def _inverse(values: np.ndarray, scalers: dict) -> np.ndarray:
    values = values.reshape(-1, len(scalers))
    out = np.zeros_like(values)
    for i, scaler in enumerate(scalers.values()):
        out[:, i] = scaler.inverse_transform(values[:, i].reshape(-1, 1)).reshape(-1)
    return out


def mean_mse(predictions, scalers: dict) -> float:
    """MSE after undoing the per-stock scaling, averaged over all stocks."""
    actuals, forecasts = zip(*predictions)
    actuals = _inverse(np.array(actuals), scalers)
    forecasts = _inverse(np.array(forecasts), scalers)
    return float(np.mean(np.square(forecasts - actuals)))


def ticker_mse(predictions, scalers: dict, ticker: str = "AAPL") -> float:
    """MSE for one stock (e.g. AAPL), in price space."""
    index = list(scalers).index(ticker)
    scaler = scalers[ticker]
    errors = []
    for actuals, forecasts in predictions:
        actual = scaler.inverse_transform(actuals[index].reshape(-1, 1))[0]
        forecast = scaler.inverse_transform(forecasts[index].reshape(-1, 1))[0]
        errors.append(np.square(forecast - actual))
    return float(np.mean(errors))
