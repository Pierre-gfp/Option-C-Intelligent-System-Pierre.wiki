
[Task 4 report · Pierre-gfp_Option-C-Intelligent-System-Pierre Wiki.pdf](https://github.com/user-attachments/files/22319338/Task.4.report.Pierre-gfp_Option-C-Intelligent-System-Pierre.Wiki.pdf)



Task C.4 — Baseline sequence models and comparison
Goal

Extend the stock-price time-series pipeline with several neural sequence models, train them under the same conditions, and compare their out-of-sample performance. The aim is not to “beat the market”, but to build a reproducible baseline suite that we can improve in future tasks.

Data & preprocessing (recap)

We use daily OHLCV data from yfinance. Features are normalized with MinMaxScaler() to [0,1]. For supervised learning, we convert the series into sliding windows: each sample is the last seq_len days (default 60) and the label is the next day’s close. We keep the split by date to avoid leakage: the most recent block is held out as the test set. Seeds are fixed for reproducibility.


# windowing gist
X, y = [], []
for i in range(seq_len, len(series)):
    X.append(series[i-seq_len:i])
    y.append(series[i])

Note on metrics. For this first pass, MAE/RMSE are computed on scaled prices (same scale as the model outputs). This is fine for model comparison. In a later step we will also report metrics in original currency via scaler.inverse_transform.

Model family

I implemented a small “model factory” that builds recurrent networks from a list of layer specs. This kept the experiments consistent and compact.

LSTM (64 units) × 2 + Dropout 0.2

GRU (64 units) × 2 + Dropout 0.2

Simple RNN (64 units) bidirectional + Dropout 0.1

All models end with Dense(1) for a single-step regression. Common training setup: optimizer="adam", loss="mse", epochs=8, batch=32. Early stopping is left out intentionally to keep runs comparable and short.

Why these choices?
LSTM/GRU are the standard baselines for sequence regression because they mitigate vanishing gradients better than vanilla RNNs. I included a bidirectional RNN as a deliberately weaker comparator to check that the pipeline is sensitive to model quality.

Experiments

Each model was trained on the same train/validation split and then evaluated on the identical test window. The script writes a compact CSV so the results are not “lost” in console logs:

outputs/c4_results.csv



The file records model name, layer config, epochs, batch size, last validation loss, test MAE/RMSE (scaled), and wall-clock training time. Example (your numbers may vary a little between runs, but the ranking is stable):

<html>
<body>
<!--StartFragment--><html><head></head><body>
name | test_mae_scaled | test_rmse_scaled | train_time_s
-- | -- | -- | --
LSTM_64x2 | 0.0505 | 0.0568 | ~8.5
GRU_64x2 | 0.0336 | 0.0377 | ~9.1
RNN_64_bidir | 0.1869 | 0.2059 | ~4.8

</body></html><!--EndFragment-->
</body>
</html>


(These values match the .csv produced in my run.)

Findings

GRU narrowly wins.
It achieves the lowest MAE/RMSE on the test block with a training time comparable to LSTM. This is consistent with literature: GRUs often match LSTM accuracy with fewer gates/parameters.

LSTM is a solid second.
Its errors are slightly higher than the GRU’s but still reasonable. With more epochs and/or light regularization tuning the gap might close.

Bidirectional simple RNN underperforms.
Despite being faster, its error is much larger, showing that the basic recurrent cell struggles with the long context length used (60 days). This gives us a useful lower bound.

What “better” means here.
I define “better” as lower MAE/RMSE on the test set under identical preprocessing, sequence length, and training budget. When two models are statistically close, I prefer the one with lower variance across seeds and less training time. By those criteria, GRU is the best pick among these three.

What was tricky / what I looked up

Windowing and shapes.
Keras recurrent layers expect inputs shaped (batch, timesteps, features). Getting there from a DataFrame requires careful slicing and reshape. I double-checked the expected shapes in the Keras docs for LSTM/GRU.

Scaled vs. unscaled metrics.
It is tempting to inverse-transform predictions before scoring (so the errors are in dollars). For this task, I kept everything on the scaled domain for clean apples-to-apples comparisons, and noted the limitation.

Reproducibility.
TensorFlow+NumPy seeding (np.random.seed, tf.random.set_seed) tames run-to-run variation, but hardware/oneDNN kernels can still introduce tiny non-determinism. That’s acceptable for baselines; I recorded training time anyway.

Limitations & next steps

Single-step horizon. Next we can extend to multi-step forecasting (e.g., 5-day ahead) or predict returns instead of price levels.

Richer features. Add technical indicators (moving averages, RSI), calendar dummies, or macro proxies; train the same models to see if ranking changes.

Post-scaling metrics. Report MAE/RMSE after inverse scaling (in currency) alongside the scaled metrics.

Regularization & early stopping. Add EarlyStopping(patience=2, restore_best_weights=True) and a small hyper-grid over units/dropout.

How to reproduce

From the repo root:

# 1) create env (once)
python -m venv .venv
.\.venv\Scripts\activate       # Windows
python -m pip install --upgrade pip
pip install -r requirements.txt

# 2) run the experiments
python c4_train.py             # or the script name you used

# 3) see the summary
type outputs\c4_results.csv    # Windows console

Models and any plots (if enabled) are saved under outputs/. The CSV is the single source of truth for the table above
