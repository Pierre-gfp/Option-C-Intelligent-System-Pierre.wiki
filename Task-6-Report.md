
[Task 6 Report · Pierre-gfp_Option-C-Intelligent-System-Pierre Wiki.pdf](https://github.com/user-attachments/files/22868348/Task.6.Report.Pierre-gfp_Option-C-Intelligent-System-Pierre.Wiki.pdf)


Task C.6 — Machine Learning 3 (Classical + DL Ensembling)
1) Goal of the task

The aim of C6 was to build and evaluate an ensemble forecaster that combines a classical time-series model (ARIMA/SARIMAX) with a deep learning model (LSTM/GRU), then learn a stacking layer (a small linear regressor) on a validation set to blend both predictions. I focused on daily close prices for a single ticker.

2) Repository structure (what I implemented)

c6_ensemble.py
Self-contained module with:

data loading (load_series) that returns a clean, business-day series,

a simple chronological split (train_val_test_split),

an ARIMA forecaster (fit_forecast_arima),

an LSTM/GRU forecaster (fit_forecast_lstm),

a linear stacking function (stacking_linear),

a small metrics helper (MAE/RMSE) that safely aligns indices.

test_c6.py
Script that runs an experiment for one ticker, prints MAE/RMSE for ARIMA, LSTM, and the stacked model, and writes a small CSV summary to outputs/ (the folder is ignored by Git).

3) Data, cleaning and why I did it this way

Ticker: AAPL (Apple)
Date range for the run shown below: start 2018-01-01 to “today” (test split at the most recent part of the history).

Loader (load_series)

Downloaded with yfinance.

Kept only the Close series.

Ensured a proper business-day frequency with asfreq("B").ffill(). This does two things:

it removes the “no frequency” warnings from statsmodels,

it aligns the time grid so ARIMA forecasts and LSTM inputs share the same calendar.

Dropped duplicate timestamps if any.

Why the forward-fill (ffill)? Markets are closed on weekends/holidays, but many models expect a regular grid. Forward-filling repeats the last close to keep spacing regular without inventing trends.

Split (train_val_test_split)
I split chronologically as: 70% train, 15% validation, 15% test (ratios are configurable). No shuffling, since this is time-series.

4) Models and training details
4.1 ARIMA (via statsmodels SARIMAX)

I used a simple non-seasonal configuration ARIMA(1,0,0) (order is configurable).

Fitted on the train segment only, then produced h-step ahead dynamic forecasts to cover validation and test horizons.

I enforced stationarity/invertibility in the SARIMAX call to keep the optimizer stable.

What I learned / challenge
Picking ARIMA orders by hand is a trade-off between parsimony and fit. I started with (1,0,0) because it’s a common baseline and keeps runtime short; automatic order search is possible (AIC grid search), but I prioritized building the end-to-end ensemble first.

4.2 LSTM (Keras/TensorFlow)

Lookback window: 60 days (configurable).

Architecture: two recurrent layers (either LSTM or GRU) with units (64 → 32), dropout 0.2, then a dense output of size 1.

Scaling: I fit a MinMaxScaler on the train close prices only; sequences for validation/test are created by stitching the last lookback train points with the new segment, then transforming with the same scaler.

Training: modest settings to keep runtime reasonable, e.g., 8 epochs, batch size 32, optimizer="adam", loss="mse".

What I learned / challenge
The important trick is building validation/test sequences without data leakage: for each segment, I always prepend the last lookback points from the previous segment to build the sliding windows correctly. Also, I had to invert the scaling on predictions before computing metrics.

4.3 Linear Stacking (blending ARIMA + LSTM)

On the validation set, I aligned indices and trained a LinearRegression with features [ARIMA_pred, LSTM_pred] to predict the actual close.

Then I applied the learned weights to the aligned test predictions to get a stacked forecast.

I aligned everything by index (join="inner") to avoid any shape mismatch.

What I learned / challenge
Two pitfalls I had to fix:

Index alignment: ARIMA and LSTM can produce arrays with slightly different dates if you’re not careful. I explicitly aligned by index at every step.

Shapes: scikit-learn returns 2D arrays; pandas.Series expects 1D for construction. I flattened predictions with .ravel() before making a Series.

5) Metrics and how I interpret them

I report MAE (mean absolute error) and RMSE (root mean squared error) on the original price scale (USD).

MAE tells me the average absolute deviation (easy to understand in dollars).

RMSE penalizes larger errors more (helpful to see volatility-sensitive mistakes).

I compute metrics on the validation segment to train/tune the stacker and on the test segment for final evaluation.

6) Results (one full run on AAPL)
=== Results for AAPL (start=2018-01-01) ===
  VAL_ARIMA  MAE=12.9192  RMSE=18.4895
   VAL_LSTM  MAE=4.9600   RMSE=6.4151

 TEST_ARIMA  MAE=17.1256  RMSE=21.1659
  TEST_LSTM  MAE=9.6362   RMSE=11.5745
 TEST_STACK  MAE=19.2160  RMSE=20.4881

Discussion of the numbers

On both validation and test, the LSTM clearly beats ARIMA (lower MAE and RMSE). That suggests the recurrent model is capturing short-term dynamics in the last years of AAPL more effectively than a simple AR(1).

The stacked model (linear blend) did not beat the best base model in this run; in fact, it came out worse than LSTM on test. This can happen when:

The base models are not complementary (e.g., ARIMA adds little information beyond what LSTM already captures).

The validation set used to train the stack weights isn’t fully representative of the test regime (distribution shift).

The stacking learner is too simple (linear) or under-tuned (no regularization), so it overfits the validation segment.

Takeaway

For this dataset and settings, LSTM alone was the “better” predictor by my criteria (lower MAE and RMSE on test). The ensemble did not help, which is an important negative result to report.

7) Reproducibility notes (how to run)

From the project root in a virtual environment:

# (venv) pip install -r requirements.txt
# Then:
(venv) python test_c6.py


The script prints the metrics and saves a small summary CSV to outputs/c6_summary.csv (the folder is ignored by Git).

8) What I found tricky (and how I solved it)

Statsmodels warnings about frequency

Symptom: endless “no supported index / no frequency” messages.

Fix: set a business-day frequency with .asfreq("B") and forward-fill missing days.

Shape/Index mismatches

Symptom: ValueError: Data must be 1-dimensional or align() errors.

Fix: always align by index (join="inner") before computing metrics or stacking; make sure to flatten arrays (.ravel()) before constructing a Series.

Scaling and leakage

Symptom: unrealistically good validation metrics or poor test transfer.

Fix: fit the scaler only on train; when building sequences for val/test, stitch the last lookback points of the previous segment and transform with the same scaler.

TensorFlow/Protobuf warnings

Symptom: many warnings about protobuf runtime/gencode or oneDNN.

Fix: not fatal; I noted them, kept default settings. They didn’t affect numerical results for this task.

9) What “better” means (my definition)

I define “better” as lower error on the held-out test set, primarily MAE (easier to interpret in dollars) and secondarily RMSE (penalizes large deviations). I prefer models that:

Generalize: keep their advantage from validation to test,

Are stable across several re-runs (not just lucky on one split),

Are simple enough to maintain unless the extra complexity consistently pays off.

By that definition, LSTM > ARIMA, and LSTM > Stacking (in this experiment).

10) Limitations and future improvements

ARIMA order selection: I used a fixed (1,0,0). A small AIC-based grid search (e.g., p,d,q in 0–2) might give a stronger classical baseline.

Stacking learner: A ridge/lasso or a small meta-MLP could learn non-linear blends more robustly than plain OLS.

Regularization/Early stopping for LSTM: I kept training short; adding callbacks and a patience-based early stop on the validation set might improve generalization.

Exogenous features: I used close-only. Multivariate inputs (returns, OHLC, technical features, macro factors) could help the LSTM and also increase complementarity with ARIMA, which would make stacking more useful.

Multiple tickers / rolling evaluation: Repeating the experiment across several tickers and with rolling windows would give stronger evidence.

11) References I consulted

Hyndman & Athanasopoulos, Forecasting: Principles and Practice — ARIMA intuition and evaluation.

statsmodels.tsa.statespace.SARIMAX documentation — fitting and forecasting details.

Keras/TensorFlow guide on Recurrent Neural Networks (LSTM/GRU).

yfinance and pandas docs — data loading, resampling, business-day frequency handling.

(I used official library docs and common forecasting references; exact links are standard and easy to find for each library mentioned.)

12) Conclusion

I successfully implemented an end-to-end ARIMA + LSTM + linear stacking pipeline. On AAPL (2018→now), LSTM alone delivered the lowest test MAE/RMSE, while the simple stacked model under-performed—likely due to weak complementarity and the simplicity of the blender. The exercise was still valuable: I now have a clean template for combining classical and deep models, with careful indexing, leakage-free scaling, and reproducible splits, ready to extend in Task C.7.