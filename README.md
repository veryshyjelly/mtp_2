# Regime-aware trading experiments

Research code comparing a regime-aware, multi-task trading agent (`RSMT2OAgent`) with a single-task ASMG baseline on historical stock data.

## What it explores

- Market regimes inferred from rolling volatility, with hysteresis to reduce switching.
- Trading policies with adapted parameter means and covariances.
- Transfer of updates between regime-specific agents.
- Transaction costs, slippage, and a band of inaction.
- Batch experiments, ablation studies, and performance plots.

## Project map

- `main.py` — a historical-data experiment; the current example uses AAPL data from 2020–2024.
- `market_env.py` — data loading, market states, regimes, and reward calculation.
- `agents.py` — policies and single-task / multi-task agents.
- `batch_experiment.py` — batch runs and figure generation.
- `ablation_study.py` — component comparisons.
- `metrics.py` — performance evaluation.

Originally named `mtp_2`. This is an archived research experiment; its results have not been independently validated for live trading.
