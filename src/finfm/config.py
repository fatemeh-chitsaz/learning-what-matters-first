"""Shared constants: TimesFM backbone, data splits and stock universes."""

# --- TimesFM 1.0-200m backbone (JAX / PAX) -----------------------------------
TIMESFM_REPO_ID = "google/timesfm-1.0-200m"
CONTEXT_LEN = 64          # 64 trading days of history
HORIZON_LEN = 1           # one-step-ahead forecast
INPUT_PATCH_LEN = 32
OUTPUT_PATCH_LEN = 128
NUM_LAYERS = 20
MODEL_DIMS = 1280
NUM_HEADS = 16
MEDIAN_QUANTILE_INDEX = 5  # output head index of the 0.5 quantile

# --- Chronological splits -----------------------------------------------------
TRAIN_START = "2000-01-01"  # exclusive
VAL_START = "2022-01-01"
TEST_START = "2023-01-01"
MIN_TRAIN_OBSERVATIONS = 100

# --- Training defaults (identical to the paper experiments) -------------------------
BATCH_SIZE = 16
NUM_EPOCHS = 100
PATIENCE = 5
NUM_RUNS = 5
BASE_SEED = 1234

# In-domain universe: S&P 100 constituents used for training / model selection.
SP100_TICKERS = [
    "AAPL", "ABBV", "ABT", "ACN", "ADBE", "AIG", "AMD", "AMGN", "AMT", "AMZN",
    "AVGO", "AXP", "BA", "BAC", "BK", "BKNG", "BLK", "BMY", "C", "CAT",
    "CHTR", "CL", "CMCSA", "COF", "COP", "COST", "CRM", "CSCO", "CVS", "CVX",
    "DE", "DHR", "DIS", "DOW", "DUK", "EMR", "F", "FDX", "GD", "GE",
    "GILD", "GM", "GOOG", "GOOGL", "GS", "HD", "HON", "IBM", "INTC", "INTU",
    "JNJ", "JPM", "KHC", "KO", "LIN", "LLY", "LMT", "LOW", "MA", "MCD",
    "MDLZ", "MDT", "MET", "META", "MMM", "MO", "MRK", "MS", "MSFT", "NEE",
    "NFLX", "NKE", "NVDA", "ORCL", "PEP", "PFE", "PG", "PM", "PYPL", "QCOM",
    "RTX", "SBUX", "SCHW", "SO", "SPG", "T", "TGT", "TMO", "TMUS", "TSLA",
    "TXN", "UNH", "UNP", "UPS", "USB", "V", "VZ", "WFC", "WMT", "XOM",
]

# Out-of-domain universe: 100 S&P 500 stocks that are NOT in the S&P 100.
# Used only for testing (2023-2024); never seen during training or validation.
OOD_TICKERS = [
    "OXY", "TRMB", "IEX", "LUV", "SNA", "AVY", "CTAS", "PAYC", "ALGN", "MMC",
    "WBD", "RVTY", "RMD", "ALLE", "MNST", "PTC", "TYL", "EBAY", "LNT", "AFL",
    "AIZ", "EOG", "MOS", "FIS", "CMG", "PNR", "DELL", "HOLX", "PGR", "FRT",
    "ISRG", "CFG", "HLT", "NRG", "FAST", "PNC", "WAB", "WY", "GWW", "MKTX",
    "PHM", "MPWR", "PEG", "OKE", "STT", "MTD", "PAYX", "ALL", "JNPR", "BSX",
    "L", "MKC", "NSC", "GDDY", "WAT", "VMC", "BXP", "CSX", "BR", "DLR",
    "MSI", "J", "D", "CZR", "DRI", "INVH", "SWK", "PPL", "MGM", "IDXX",
    "RL", "TFC", "APH", "MHK", "FCX", "HUM", "CTVA", "HAL", "MAS", "KEY",
    "UHS", "HII", "IPG", "DOV", "NWS", "EQIX", "JCI", "SPGI", "OMC", "NUE",
    "URI", "ETR", "KEYS", "VRTX", "EPAM", "ULTA", "PPG", "CCL", "TDY", "ECL",
]
