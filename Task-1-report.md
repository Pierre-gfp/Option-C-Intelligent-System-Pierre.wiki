# Task C.1 – Setup Report

## Environment
- OS: Windows
- Python: 3.9
- Virtual env: `.venv` (excluded from repo)
- Install steps:

# In the project root
py -3.9 -m venv .venv
[Task 1 report · Pierre-gfp_Option-C-Intelligent-System-Pierre Wiki.pdf](https://github.com/user-attachments/files/21949236/Task.1.report.Pierre-gfp_Option-C-Intelligent-System-Pierre.Wiki.pdf)

.\.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt


## v0.1 – Test
- Command:
- Result: training runs (25/25) + prediction/plot.
- Screenshots:

-  <img width="556" height="178" alt="image" src="https://github.com/user-attachments/assets/87d1605b-0343-4006-ad06-fb935c75c5db" />

-  <img width="473" height="404" alt="image" src="https://github.com/user-attachments/assets/f907fbdb-9996-4ff8-b409-0423ee1f46b2" />


## P1 – Test
- Note: uses `yfinance.download(auto_adjust=True)`; column names normalized. LSTM pipeline unchanged.
- Command:

- Output: prints MAE/RMSE + saves `outputs/p1_predictions.png`
- Screenshots:
-  <img width="569" height="175" alt="image" src="https://github.com/user-attachments/assets/4bb2b817-61db-43ba-a807-f3f6a3632b4c" />

- <img width="743" height="418" alt="image" src="https://github.com/user-attachments/assets/720d4b83-2166-4778-abbf-5811830a0bbe" />


## Evaluation & Comparison 

### What we look at (visual criteria)
- **Trend alignment:** does the prediction follow the up/down moves?
- **Turning points:** does it catch local peaks/troughs?
- **Amplitude:** are swings similar in size to the actual series?
- **Level:** does the prediction sit systematically above/below the actual?
- **Smoothness/stability:** is the curve stable without excessive noise?

P1 on AAPL (MAE ≈ 29.15, RMSE ≈ 30.16)
- **Trend:** follows the overall direction of the series.
- **Turning points:** major turns are present, with a **smooth** transition between them.
- **Amplitude:** **more conservative** (smaller swings than the actual), yielding a stable line.
- **Level:** the line sits **slightly below** the actual at several segments, which is consistent with a conservative baseline.
- **Smoothness:** **high** (low variance). This makes the curve **stable and readable**, useful as a baseline.

 v0.1 on CBA.AX (visual example)
- **Trend:** the prediction **tracks the actual trend closely** on this dataset.
- **Turning points:** several local peaks/troughs are **well synchronized** with the actual series.
- **Amplitude:** **closer to the actual swings**; the predicted curve expands and contracts with the market moves.
- **Level:** visually **centered** around the actual line, without an obvious systematic offset.
- **Smoothness:** slightly less smooth than P1 (because it follows amplitude more), but that reflects the underlying movement in this example.

### Side-by-side visual takeaway (for these two figures)
- **P1 (AAPL)** shows a **stable, conservative** prediction that captures direction while keeping the curve smooth and easy to interpret.
- **v0.1 (CBA.AX)** shows a **tighter visual fit** to the shown dataset (trend + amplitude + turning points).


### How we will state “better” in the report
- **Definition:** on the **same test set**, the model with **lower MAE/RMSE** is “better” (primary criteria).  
- **Visual support:** when metrics are similar, we also report visual alignment (trend, turning points, amplitude) for context.

**Current status:** P1 on AAPL reports **MAE ≈ 29.15 / RMSE ≈ 30.16** (figure title). The v0.1 plot demonstrates good visual tracking on CBA.AX. We will complete the side-by-side metric table once both are run on the **same data**.


### How we define “better”

**Scope:** We only compare on the **same test set** (same ticker, dates, split, features, seeds).

**Primary metric**
- **MAE (Mean Absolute Error)** — lower is better. This is our main criterion.

**Secondary metric**
- **RMSE (Root Mean Squared Error)** — lower is better; highlights large mistakes.

**Optional context**
- **MAPE (%)** — lower is better; scale-free percentage error.
- **Directional Accuracy (%)** — higher is better; % of correct up/down moves.

**Decision rule**
1) If **MAE** is lower for one model (and **RMSE** is not worse), that model is **better**.  
2) If metrics conflict or are very close, we call them **comparable** and use **visual support** (trend following, turning points, amplitude) to describe behavior rather than declare a winner.  
3) A **material improvement** is typically ≥ **5% relative** reduction in both MAE and RMSE on the same test set.




