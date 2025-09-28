
[Task 5 Report · Pierre-gfp_Option-C-Intelligent-System-Pierre Wiki.pdf](https://github.com/user-attachments/files/22579569/Task.5.Report.Pierre-gfp_Option-C-Intelligent-System-Pierre.Wiki.pdf)




Task C.5 — Multistep & Multivariate Forecasting
What I tried and why

The goal of C.5 was to move beyond the single-step, single-feature setup and test three scenarios:

Univariate multi-step: predict the next k closes directly from the past closes.

Multivariate single-step: use OHLCAV features (Open, High, Low, Close, Adjusted Close, Volume) to predict the next close (k=1).

Multivariate multi-step: combine both ideas, i.e., use OHLCAV windows to predict the next k closes.

I kept the data split and training budget the same across runs so that differences are due to the model/task, not the setup. The idea is to get honest baselines before doing any heavy tuning.

Data and preprocessing (short)

Ticker: CBA.AX (daily).

Date range I used in code: 2020-01-01 to 2024-12-31.

For each experiment I build sliding windows of length lookback=60 days.

For multi-step, the label is a vector of the next k=5 closes.

Features are scaled to [0,1] using MinMaxScaler. For reporting, I also invert the scaling to show MAE/RMSE in dollars (raw scale).

Splits are date-ordered: ~70% train, 15% validation, 15% test (no shuffling across time).

Data loading note: yfinance sometimes returns a MultiIndex for columns; I flattened/standardized the columns so the rest of the pipeline doesn’t break.

Models and training

I reused a tiny “model factory” to define the recurrent stacks succinctly:

A — Univariate multi-step: GRU(64) → GRU(32) then Dense(k)

B — Multivariate single-step: LSTM(64) → LSTM(32) then Dense(1)

C — Multivariate multi-step: LSTM(64) → GRU(32) then Dense(k)

Common setup for all: epochs=8, batch=32, loss = MSE, optimizer = Adam, and Dropout 0.2 between recurrent layers. I deliberately kept this short and symmetric to compare apples to apples.

Results 

The script writes a CSV at outputs/c5_results.csv. My run produced:

A — Univariate multi-step (GRU→GRU)
Overall MAE ≈ $4.21, RMSE ≈ $4.99 (scaled MAE ≈ 0.0375).
Step-wise MAE grows with the horizon (expected):
step1 ≈ $2.63 → step5 ≈ $4.54.

B — Multivariate single-step (LSTM→LSTM)
Overall MAE ≈ $7.09, RMSE ≈ $8.10.
No per-step metrics because this is single-step by design.

C — Multivariate multi-step (LSTM→GRU)
Overall MAE ≈ $9.88, RMSE ≈ $11.10.
Step-wise MAE again increases with the horizon.



What I learned

Multi-step gets harder the further out you look.
The per-step errors make this obvious: step-1 errors are the smallest; step-5 is the largest. This is the classic behaviour of direct multi-horizon regression.

More features didn’t automatically help under this small budget.
In this run, the close-only GRU (A) beat both multivariate versions (B, C). That doesn’t mean OHLCAV is useless; it means with 8 epochs and no feature engineering, the added inputs didn’t translate into lower error yet.

GRU vs LSTM
The GRU stack behaved slightly better (or at least more data-efficient) for the univariate task. With more epochs or early stopping, the gap could change.

Limitations (and how I’d fix them)

Short training: 8 epochs is intentionally small. I’d add EarlyStopping(patience=2, restore_best_weights=True) and maybe go to 30–50 epochs.

Targets: predicting returns instead of price levels often stabilizes learning; then cumulate + invert.

Features: add simple technical indicators (e.g., MA10/MA20 crossover, RSI), log-volume, and calendar dummies (weekday, month).

Lookback/horizon sensitivity: check lookback ∈ {30, 60, 90} and k ∈ {3, 5, 10}.

Evaluation visuals: plotting “actual vs predicted” per experiment helps spot bias (I can add a tiny plotting snippet later if needed).

How to reproduce

From the repo root:

python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

python test_c5.py
# Results: outputs/c5_results.csv


Code files: c5_data.py (dataset builders) and test_c5.py (experiments + metrics).

Final take

For this baseline, A (GRU, univariate multi-step) is the most convincing result. It keeps the model simple, gives the lowest errors in this setting, and behaves predictably across horizons. The multivariate versions are promising directions but likely need either more training or better features to pay off.