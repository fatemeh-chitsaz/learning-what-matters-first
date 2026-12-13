"""Loading, splitting and scaling daily close prices for TimesFM fine-tuning.

The expected input is a wide CSV with a ``date`` column and one close-price
column per ticker (see ``scripts/download_data.py``).
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config


@dataclasses.dataclass
class StockData:
    """Batched TF datasets plus everything needed to undo the scaling."""

    train_batches: object
    val_batches: object
    test_batches: object
    scalers: dict[str, StandardScaler]
    num_ts: int

    def sample_train_batch(self):
        """Returns one training batch (used to initialise model shapes)."""
        return next(self.train_batches.as_numpy_iterator())


def load_prices(path: str, tickers: Sequence[str]) -> pd.DataFrame:
    """Reads the price CSV and keeps ``tickers`` (in that order) plus ``date``."""
    data = pd.read_csv(path)
    data = data.drop(columns=[c for c in data.columns if c.startswith("Unnamed")])
    return data[list(tickers) + ["date"]]


def split_by_date(data: pd.DataFrame):
    """Chronological split: 2000-2021 train, 2022 validation, 2023+ test."""
    train = data[(data["date"] < config.VAL_START) & (data["date"] > config.TRAIN_START)]
    val = data[(data["date"] >= config.VAL_START) & (data["date"] < config.TEST_START)]
    test = data[data["date"] >= config.TEST_START]
    return train, val, test


def _scale(data: pd.DataFrame, scalers: dict, fit: bool) -> pd.DataFrame:
    """Per-ticker standard scaling, fitted on the non-NaN training values only."""
    scaled = data.copy().reset_index(drop=True)
    for ticker in data.drop(columns=["date"]).columns:
        values = data[[ticker]]
        if fit:
            scalers[ticker] = StandardScaler().fit(values.dropna())
        elif ticker not in scalers:
            print(f"No scaler found for ticker {ticker}; leaving it unscaled.")
            continue
        scaled[ticker] = scalers[ticker].transform(values)
    return scaled


def build_datasets(
    prices_csv: str,
    tickers: Sequence[str],
    work_csv: str = "stock_data.csv",
    context_len: int = config.CONTEXT_LEN,
    pred_len: int = config.HORIZON_LEN,
    batch_size: int = config.BATCH_SIZE,
) -> StockData:
    """Builds the TimesFM ``TimeSeriesdata`` loaders used in all experiments.

    Each training element holds one 64-day window for *every* ticker at the
    same date; ``batch_size`` such windows are stacked per training step.
    """
    from timesfm import data_loader  # heavy import, keep it local

    train, val, test = split_by_date(load_prices(prices_csv, tickers))

    valid = [
        t for t in train.columns
        if t != "date" and train[t].dropna().shape[0] >= config.MIN_TRAIN_OBSERVATIONS
    ]
    scalers: dict[str, StandardScaler] = {}
    train_scaled = _scale(train[["date"] + valid], scalers, fit=True)
    val_scaled = _scale(val[["date"] + valid], scalers, fit=False)
    test_scaled = _scale(test[["date"] + valid], scalers, fit=False)

    data = pd.concat([train_scaled, val_scaled, test_scaled]).reset_index(drop=True)
    data.to_csv(work_csv, index=False)

    ts_cols = [c for c in data.columns if c != "date"]
    n_train, n_val = len(train), len(val)
    loader = data_loader.TimeSeriesdata(
        data_path=work_csv,
        datetime_col="date",
        num_cov_cols=None,
        cat_cov_cols=None,
        ts_cols=ts_cols,
        train_range=[0, n_train],
        val_range=[n_train, n_train + n_val],
        test_range=[n_train + n_val, len(data)],
        hist_len=context_len,
        pred_len=pred_len,
        batch_size=len(ts_cols),
        freq="D",
        normalize=False,
        epoch_len=None,
        holiday=False,
        permute=False,
    )
    return StockData(
        train_batches=loader.tf_dataset(mode="train", shift=1).batch(batch_size),
        val_batches=loader.tf_dataset(mode="val", shift=pred_len),
        test_batches=loader.tf_dataset(mode="test", shift=pred_len),
        scalers=scalers,
        num_ts=len(ts_cols),
    )
