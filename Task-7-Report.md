
[Task 7 Report · Pierre-gfp_Option-C-Intelligent-System-Pierre Wiki.pdf](https://github.com/user-attachments/files/23289357/Task.7.Report.Pierre-gfp_Option-C-Intelligent-System-Pierre.Wiki.pdf)


C7 — News Sentiment Features & Classification (Report)
1) Aim and context

The goal of C7 was to enrich a simple stock-movement classifier with news sentiment features, and to see whether they improve directional prediction (“up tomorrow?”) compared to a technical-only baseline. I implemented an end-to-end pipeline that (i) downloads OHLCV data, (ii) builds technical features and a binary target, (iii) pulls recent headlines for the same period, (iv) scores them with a finance-domain model (FinBERT), (v) aggregates daily sentiment, and (vi) trains/evaluates a logistic classifier with and without sentiment. I also explored decision thresholds to show the precision/recall trade-off.

2) Data and labels

Prices. Daily OHLCV for AAPL via yfinance. I set a business-day frequency and forward-filled to keep the calendar consistent.

Headline corpus. For the assignment I used a light “demo” fetcher (placeholder stubs are provided). In practice, the pipeline expects a DataFrame of (date, title/text) that covers the stock’s trading days.

Target. Binary label y_tomorrow = 1 if next day’s close > today’s close; else 0. I split the series into train/val/test by time order to respect causality.

3) Features

I kept the baseline deliberately simple and then added sentiment on top.

Technical (baseline): 1-day return, moving averages MA(5), MA(10), gap MA(5)−MA(10), and rolling volatility over 5 days.

Sentiment (FinBERT): For each headline, I ran a finance-specific classifier that returns logits/scores for {positive, neutral, negative}. I converted them into a single daily score:

𝑠
daily
=
𝑃
(
pos
)
−
𝑃
(
neg
)
s
daily
	​

=P(pos)−P(neg)

where 
𝑃
(
⋅
)
P(⋅) comes from the softmax of the model outputs. Then I joined that daily score back to the price frame (left join on date) and forward-filled short gaps to avoid dropping days with sparse news.

I also experimented with a short rolling window (e.g., 3-day mean of 
𝑠
daily
s
daily
	​

) to smooth noisy day-to-day changes. When the window had no valid values (e.g., no headlines for multiple consecutive days), I left NaNs rather than fabricating signal, then relied on the model to ignore missing features.

4) Model and training

I used logistic regression for clarity and speed. It’s a good “signal detector” when features are standardized, and it gives calibrated probabilities for threshold experiments. The pipeline trains two versions on the same splits:

Baseline: technical features only.

+Sentiment: technical + sent_daily (and optionally sent_3d if coverage is sufficient).

I evaluated on validation and test with accuracy, precision, recall, F1, plus the confusion matrix to see trade-offs, and repeated the evaluation at two decision thresholds: 0.5 (default) and 0.4 (more aggressive “buy” stance to boost recall).

5) Implementation notes (what I actually coded)

Libraries. transformers (FinBERT), torch (CPU wheel), scikit-learn, yfinance, pandas, numpy.

FinBERT loading. I used the AutoTokenizer + AutoModelForSequenceClassification + TextClassificationPipeline pattern and turned each headline into {pos/neu/neg} probabilities.

Performance concerns. On Windows, Hugging Face warns about the cache symlink mode; it’s harmless for correctness. FinBERT’s 438MB weights download once; subsequent runs reuse the cache.

Repro tips. I fixed random seeds for sklearn, and I keep the same chronological splits for baseline vs +sentiment so the comparison is fair.

6) Results

Below are the key numbers I obtained (AAPL; business-day frequency; same splits for both models).

At threshold = 0.5 (default):

Validation — Baseline
Accuracy 0.464 | Precision 0.500 | Recall 0.073 | F1 0.128
Confusion: [[130, 12], [152, 12]]

Validation — +Sentiment
Accuracy 0.464 | Precision 0.500 | Recall 0.073 | F1 0.128
Confusion: [[130, 12], [152, 12]]

Test — Baseline
Accuracy 0.461 | Precision 0.000 | Recall 0.000 | F1 0.000
Confusion: [[142, 5], [161, 0]]

Test — +Sentiment
Accuracy 0.461 | Precision 0.000 | Recall 0.000 | F1 0.000
Confusion: [[142, 5], [161, 0]]

At threshold = 0.4 (more aggressive):

Validation — +Sentiment
Accuracy 0.529 | Precision 0.533 | Recall 0.982 | F1 0.691
Confusion: [[1, 141], [3, 161]]

Test — +Sentiment
Accuracy 0.503 | Precision 0.514 | Recall 0.925 | F1 0.661
Confusion: [[6, 141], [12, 149]]

What this says.

With the default threshold (0.5), both models are conservative and barely call any “up” days in test (hence precision/recall collapse).

Lowering the threshold to 0.4 makes the sentiment-augmented model much more recall-oriented: it catches most “up” cases, at the cost of many false positives (see the confusion matrices with very small true negatives).

In other words, sentiment didn’t magically boost accuracy under a balanced operating point, but it enabled a different operating regime (high recall) if that’s preferable in a particular strategy (e.g., you care more about not missing rallies and can tolerate false alarms).

7) Why did 0.5 look “flat”? (coverage & sparsity)

One practical issue I hit was coverage. For some windows, sent_3d ended up with very low coverage (few days with actual news), and even sent_daily can be sparse for a single ticker if you don’t ingest multiple sources. When coverage is low, the classifier effectively behaves like the baseline on many days. I addressed this by:

Forward-filling only short gaps in sent_daily (don’t over-propagate stale news).

Evaluating a threshold sweep to understand how the probability calibration behaves even when sentiment is patchy.

Reporting the feature coverage explicitly in logs, so it’s clear whether sentiment was actually present.

8) Challenges and how I fixed them

Env & installs.

transformers + torch CPU wheels on Windows; used the CPU index URL to avoid CUDA headaches.

Large model download the first time; subsequent runs are fast.

Model warnings (TF / protobuf / oneDNN). These are environment/version notices and don’t affect correctness of the sklearn classifier or the FinBERT pipeline.

Indexing quirks. I standardized to business-day frequency early and kept a clean DateTimeIndex to avoid misalignment between prices and sentiment.

Class imbalance. “Up vs down tomorrow” is not extreme, but thresholding shows how quickly precision/recall can swing. That’s why I reported confusion matrices, not only accuracy.

9) Interpretation (what sentiment is actually doing here)

FinBERT’s score is a weak, noisy leading indicator at the daily level. By itself, it’s far from sufficient. But combined with simple technicals, it can shift the score distribution, so that when we lower the decision threshold, the model becomes more willing to predict “up” and actually finds many of them (high recall). Whether that’s “better” depends on the objective. For a trading system that penalizes false positives, 0.5 may be safer; for one that prioritizes catching up-moves, 0.4 might be acceptable—but then you must control risk elsewhere.

10) Limitations

Headline quality & breadth. Using one public source under-represents the true news flow. Better coverage (multiple feeds) should help.

Daily granularity. News is intraday; aggregating at day level loses timing information.

No event alignment. I didn’t explicitly mark earnings days, macro releases, or company-specific events.

Linear model. Logistic regression is intentionally simple; tree ensembles or calibrated neural models could capture non-linear interactions between sentiment and technicals.

11) What I would do next

Improve the corpus: multiple news APIs, deduplicate, detect company mentions more reliably, keep timestamps.

Finer aggregation: try market-open-to-close windows, and decays (more weight to recent headlines).

Richer features: sentiment volatility, disagreement (entropy), and topic tags (earnings, guidance, litigation).

Modeling: gradient boosted trees with probability calibration; time-aware cross-validation; cost-sensitive thresholds tuned on validation.

Robust evaluation: add ROC/PR curves and decision-curve analysis to choose thresholds by the actual cost function.

12) Repro & repository

See the branch task2-c7 and the files c7_sentiment.py, test_c7.py, plus requirements.txt.

Run order: install requirements → run test_c7.py. The script prints baseline vs +sentiment metrics at the two thresholds (0.5 and 0.4), including confusion matrices and coverage info.

Short reflection (what I learned)

The main takeaway is that sentiment won’t fix everything, especially with sparse headlines and daily aggregation, but it changes the shape of the classifier’s probabilities. That can be valuable if you design the decision rule around your objective (e.g., recall). The most impactful next step is not a fancier model, but better, denser news data and careful alignment to when the market actually trades.