Task 3 Report — Data Visualisation & “Tricky” Code Explained


[Task 3 Report · Pierre-gfp_Option-C-Intelligent-System-Pierre Wiki.pdf](https://github.com/user-attachments/files/22195363/Task.3.Report.Pierre-gfp_Option-C-Intelligent-System-Pierre.Wiki.pdf)



Scope: This report summarises what I implemented for Task C.3 (visualisation), explains the less-straightforward lines of code (with references), and records the main issues I hit and how I fixed them.

1) What I built (quick overview)

Files

c3_viz.py — reusable plotting helpers:

plot_candlestick(...)

plot_resampled_ma(...)

plot_boxplot_moving_window(...)

test_c3.py — a short script that downloads a ticker with yfinance, calls the plotting helpers, and saves/opens the figures.

Key capabilities

Works with single-ticker yfinance DataFrames and also with the MultiIndex variant (e.g., when using group_by='ticker' or a list of tickers).

Normalises column names to expected OHLCV keys (open/high/low/close/adjclose/volume) before plotting.

Provides three complementary visualisations:

Candlesticks (with optional moving averages).

Time-resampled close + moving average (weekly/monthly/…).

Rolling boxplots over a moving window (e.g., 20 trading days).

2) Less-straightforward lines (and why)

Below I quote/condense the specific lines that required digging and explain what they do and why they are written that way.

2.1 Handling yfinance MultiIndex columns
def _normalise_columns_to_lower(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        # Example from yf with multiple tickers:
        # [('Adj Close','AAPL'), ('Close','AAPL'), ...]
        df = df.copy()
        df.columns = [tuple(str(x).lower() for x in col) for col in df.columns]
    else:
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
    return df


Why? yfinance can return a MultiIndex header (tuples like ('Close','AAPL')). Directly calling .lower() on a tuple raises the classic error we actually hit: AttributeError: 'tuple' object has no attribute 'lower'.

Fix: Detect MultiIndex and lowercase each element inside each tuple. For a simple Index, lowercase the strings as usual.

Reference: Pandas MultiIndex basics — https://pandas.pydata.org/docs/user_guide/advanced.html#multiindex-advanced-indexing

2.2 Guaranteeing an OHLC view before plotting
def _ensure_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    df = _normalise_columns_to_lower(df)

    # Accept 'close' or 'adj close' as the plotting close; map keys that mplfinance expects
    candidates = {
        'open':   ['open'],
        'high':   ['high'],
        'low':    ['low'],
        'close':  ['close', 'adj close', 'adjclose'],
        'volume': ['volume'],
    }

    # Map whichever existing column name matches one of the aliases above
    out = {}
    for key, aliases in candidates.items():
        # Works with single-index: 'close'
        # Works with multi-index: ('close','aapl') -> we pick the first match
        match = [c for c in df.columns if (
            (isinstance(c, tuple) and any(a in c[0] for a in aliases)) or
            (isinstance(c, str)   and c in aliases)
        )]
        if not match:
            raise KeyError(f"Missing required columns for '{key}'. Available columns: {list(df.columns)}")
        out[key] = df[match[0]]

    ohlc = pd.DataFrame(out)
    ohlc.index.name = 'Date'
    return ohlc


Why? Plotting libraries (e.g. mplfinance) expect exactly the OHLC schema. Real-world DataFrames often have adjacent naming variants (Adj Close, AdjClose, etc.).

Fix: Create a tolerant mapping that looks for a small set of aliases and builds a clean OHLC frame.

References:

mplfinance data requirements — https://github.com/matplotlib/mplfinance

Pandas DataFrame column selection — https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html

2.3 Feeding mplfinance the right shape
def plot_candlestick(df, n=1, mav=(10, 20), title=None, savepath=None):
    import mplfinance as mpf
    ohlc = _ensure_ohlc(df)

    # mplfinance expects columns named exactly: Open High Low Close Volume
    ohlc = ohlc.rename(columns=str.capitalize)

    style = mpf.make_mpf_style(base_mpf_style='yahoo')
    mpf.plot(
        ohlc,
        type='candle',
        mav=mav,
        volume=True,
        title=title or 'Candlesticks',
        style=style,
        savefig=savepath
    )


Why? mplfinance.plot requires specific column names and a DatetimeIndex. Lower/upper-case also matters.

Fix: Capitalise to Open/High/Low/Close/Volume and ensure the index is a DatetimeIndex.

Reference: mplfinance.plot examples — https://github.com/matplotlib/mplfinance#quickstart

2.4 Time resampling and moving averages
def plot_resampled_ma(df, rule='W', ma_window=20, title=None, savepath=None):
    ohlc = _ensure_ohlc(df)
    close = ohlc['close']

    # 'W' = weekly, 'M' = month-end, etc.
    resampled = close.resample(rule).last()
    ma = resampled.rolling(window=ma_window, min_periods=max(1, ma_window//2)).mean()


Why? Resampling condenses daily data into weekly/monthly snapshots. Rolling MA on resampled data provides a clean, higher-level trend.

Trickiness: rolling(..., min_periods=...) prevents a long initial run of NaNs while still keeping MA meaningful.

Reference: Pandas resample and rolling —
https://pandas.pydata.org/docs/reference/api/pandas.Series.resample.html

https://pandas.pydata.org/docs/reference/api/pandas.Series.rolling.html

2.5 Rolling window boxplots (distribution, not just the mean)
def plot_boxplot_moving_window(df, window=20, step=5, title=None, savepath=None):
    ohlc = _ensure_ohlc(df)
    close = ohlc['close']

    # Build a list of windows (each is a Series) at regular steps
    boxes = []
    xticks = []
    for i in range(0, len(close) - window + 1, step):
        segment = close.iloc[i:i+window]
        boxes.append(segment.values)     # boxplot consumes raw arrays
        xticks.append(segment.index[-1]) # last date of the window (for the x tick)

    fig, ax = plt.subplots(...)
    ax.boxplot(boxes, positions=range(len(boxes)), patch_artist=True)
    ax.set_xticks(range(len(boxes)))
    ax.set_xticklabels([d.strftime('%Y-%m-%d') for d in xticks], rotation=45, ha='right')


Why? A moving boxplot reveals volatility and distribution (median, IQR, outliers) over time — something a line chart hides.

Trickiness: Boxplots require arrays per box and categorical-like x positions; we map them manually with positions and place readable date labels.

Reference: Matplotlib boxplots — https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.boxplot.html

3) How to run
# Activate venv, install deps
python -m pip install -U pip
pip install yfinance pandas matplotlib mplfinance

# Run the test script (example)
python test_c3.py


In test_c3.py (example configuration):

TICKER = "AAPL"
START  = "2022-01-01"
END    = "2024-12-31"

viz.plot_candlestick(df, mav=(10, 20), title=f"{TICKER} — Daily", savepath=None)
viz.plot_resampled_ma(df, rule='W', ma_window=20, title=f"{TICKER} — Weekly Close & 20W MA")
viz.plot_boxplot_moving_window(df, window=20, step=5, title=f"{TICKER} — Boxplots (20-day window, step 5)")

4) Main challenges & how I resolved them

tuple has no attribute 'lower' (MultiIndex from yfinance)

Symptom: When I downloaded data with certain yfinance options, the DataFrame columns were tuples, e.g. ('Close','AAPL').

Fix: Detect MultiIndex and lowercase each element (_normalise_columns_to_lower). Also, build a tolerant mapping in _ensure_ohlc to pick the right columns for OHLC.

mplfinance input requirements

Symptom: Blank plots or errors if column names/Index types did not match exactly.

Fix: Rename columns to Open/High/Low/Close/Volume, ensure a proper DatetimeIndex. Use a known style ('yahoo') for readability.

Rolling windows for boxplots

Symptom: Passing a single Series to plt.boxplot draws only one box.

Fix: Build a list of arrays, one per window, supply explicit positions and custom date tick labels.

Resampling & MA edge effects

Symptom: Long streaks of NaN at the start of the MA curve.

Fix: Use min_periods to show partial MAs early without distorting the later curve.

Plot readability with many boxes

Symptom: Date tick labels overlap or clutter.

Fix: Rotate labels, step the windows (e.g., step=5), and use lighter gridlines.

5) What I would improve next

Parameterisation: Make step, window, mav, and resampling rule CLI arguments in test_c3.py.

Multi-ticker overlays: For comparing peer stocks, add a routine that overlays normalised close series.

Export: Add savepath everywhere, write figures to outputs/ with timestamped filenames.

Unit tests: Basic tests for _ensure_ohlc and _normalise_columns_to_lower to keep the data path robust if we change sources.

6) References (the ones I actually used)

Pandas

MultiIndex & advanced indexing: https://pandas.pydata.org/docs/user_guide/advanced.html#multiindex-advanced-indexing

resample: https://pandas.pydata.org/docs/reference/api/pandas.Series.resample.html

rolling: https://pandas.pydata.org/docs/reference/api/pandas.Series.rolling.html

yfinance

Project docs & examples: https://github.com/ranaroussi/yfinance

mplfinance

Quickstart and API: https://github.com/matplotlib/mplfinance

Matplotlib

Boxplots: https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.boxplot.html

7) Short reflection

The hardest part was making the plotting functions robust to column shapes so they accept both single-index and multi-index frames from yfinance.

The most useful outcome is a small, reusable visualisation toolkit (c3_viz.py) that we can call from anywhere in the project to quickly inspect price levels, trends (MAs), and distribution (boxplots).

These visuals will help us sanity-check the data before training models, spot regime changes, and choose meaningful windows/resampling rules.