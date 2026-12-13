"""Download daily close prices (2000-2024) from Yahoo Finance into one wide CSV.

Columns: ``date`` + one column per ticker (S&P 100 and the 100 OOD stocks).
Yahoo data changes slowly over time (splits, delistings), so numbers can differ
slightly from the paper.

Example:
    python scripts/download_data.py --out data/sp500.csv
"""

import argparse
import os

import yfinance as yf

from learning_what_matters import config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/sp500.csv")
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--end", default="2025-01-01")
    args = parser.parse_args()

    tickers = config.SP100_TICKERS + config.OOD_TICKERS
    prices = yf.download(tickers, start=args.start, end=args.end, auto_adjust=False)["Close"]
    prices = prices[tickers]
    prices.index = prices.index.strftime("%Y-%m-%d")
    prices = prices.rename_axis("date").reset_index()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    prices.to_csv(args.out, index=False)
    print(f"saved {prices.shape[0]} days x {len(tickers)} tickers to {args.out}")


if __name__ == "__main__":
    main()
