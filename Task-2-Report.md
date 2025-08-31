Task 2 — Data loader with multi-feature processing (C2)
Overview

This task implements a reusable function to load and process market data with multiple features, covering:

choose date range (start/end)

handle NaN properly

support three split modes for train/test: by ratio, by date, or random (reproducible)

optional local caching (CSV) to avoid repeated downloads

optional per-feature scaling with saved scalers for future reuse

All of this is implemented in c2_data.py and validated by test_c2.py.

Files in this repo
c2_data.py     # main loader: load_and_process(...)
test_c2.py     # quick test to validate shapes/splitting/caching
requirements.txt
data/          # cache folder (CSV is written here)


Note: keep an empty file data/.gitkeep so that Git tracks the data/ folder.

Function signature
# c2_data.py
def load_and_process(
    ticker: str = "AAPL",
    start_date: str = "2020-01-01",
    end_date: str = "2025-01-01",
    feature_cols = ("open", "high", "low", "close", "volume"),
    label_col: str = "close",
    cache_dir: str = "data",
    use_cache: bool = True,
    split_method: str = "date",    # "ratio" | "date" | "random"
    split_date: str = "2024-01-01",
    test_size: float = 0.2,
    scale: bool = True
) -> dict:
    """
    Returns {
        "df": DataFrame (cleaned & optionally scaled),
        "feature_columns": list[str],
        "label_col": str,
        "X_train": np.ndarray [n_train, n_features],
        "X_test" : np.ndarray [n_test,  n_features],
        "y_train": np.ndarray [n_train],
        "y_test" : np.ndarray [n_test],
        "scalers": dict[str, MinMaxScaler] | None,
        "split_info": {
          "method": str, "test_size": float, "split_date": str|None,
          "n_total": int, "n_train": int, "n_test": int
        },
        "cache_file": str
    }
    """

How each requirement (a–e) is satisfied

a) Start & end date

yfinance.download(ticker, start=..., end=..., auto_adjust=True)

b) NaN handling

non-numeric values coerced to NaN, then ffill/bfill to keep time-series continuity:

for c in feature_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df[feature_cols] = df[feature_cols].ffill().bfill()


c) Different split methods (ratio/date/random)

ratio: last test_size fraction → test

date: date < split_date → train; date >= split_date → test

random: permutation with fixed seed (default_rng(314)) for reproducibility

d) Store & load locally (cache)

CSV path: data/{ticker}.csv

If use_cache=True and CSV exists → load; otherwise download then save

e) Optionally scale features & keep scalers

per-feature MinMaxScaler() (better than one global scaler)

scalers returned in out["scalers"] for later reuse / inverse transform

How to run
1) Create & activate virtualenv
python -m venv .venv
.\.venv\Scripts\activate

2) Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

3) Run the test
python .\test_c2.py


 console output :

<img width="564" height="109" alt="image" src="https://github.com/user-attachments/assets/0cd59bf4-3589-4ccb-8b7a-ab32222e24ad" />



If you change start_date/end_date later, delete the cached CSV so the next run re-downloads.

Notes on important/less-obvious lines (what I researched)

auto_adjust=True in yfinance.download(...) avoids price discontinuities due to splits/dividends.

Column normalization:

df.columns = [c.lower().replace(" ", "") for c in df.columns]


keeps the code robust across sources.

NaN policy ffill/bfill chosen to preserve contiguous windows (preferred for time-series) rather than dropping rows.

Three split modes:

# ratio
n_test = int(round(n * test_size)); split_at = n - n_test
# date
train = df[df["date"] < split_date]; test = df[df["date"] >= split_date]
# random (reproducible)
rng = np.random.default_rng(314)


Per-feature MinMaxScaler kept in a dict so we can reproduce scaling / inverse-transform later.

Design choices & trade-offs

Loader agnostic du modèle : il retourne des matrices quotidiennes (n, n_features).
Les fenêtres LSTM (samples, n_steps, n_features) seront créées en phase modelling, ce qui rend le loader réutilisable pour LR/MLP/RF/LSTM.

ffill/bfill au lieu de dropna() pour ne pas briser les séquences.

Scalers par feature (les échelles volume ≫ close).

What to improve next (planned)

Fit the scalers on train only, then apply transform on test (remove any leakage).

Optional n_steps parameter to output LSTM-ready windows when needed.

Smarter cache invalidation (include date range in filename or hash of parameters).

Screenshots (drop your images here)

Terminal output showing the dictionary split_info and array shapes





Appendix — Quick test code (for the assessor)
# test_c2.py
from c2_data import load_and_process

out = load_and_process(
    ticker="AAPL",
    start_date="2020-01-01",
    end_date="2025-01-01",
    feature_cols=("open","high","low","close","volume"),
    cache_dir="data",
    use_cache=True,
    split_method="date",          # "ratio" | "date" | "random"
    split_date="2024-01-01",      # used if split_method == "date"
    test_size=0.2,
    scale=True
)

print("Features:", out["feature_columns"])
print("Label   :", out["label_col"])
print("Split   :", out["split_info"])
print("X_train/X_test:", out["X_train"].shape, out["X_test"].shape)
print("y_train/y_test:", out["y_train"].shape, out["y_test"].shape)
print("Cache CSV:", out["cache_file"])

