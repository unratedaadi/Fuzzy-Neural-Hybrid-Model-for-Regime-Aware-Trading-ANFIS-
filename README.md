# Fuzzy-Neural Hybrid Model for Regime-Aware Trading (ANFIS)

Adaptive Neuro-Fuzzy Inference System that classifies **Bull / Bear / Sideways** regimes from
**Volatility (VIX), Momentum (RSI), Trend (SMA200 distance)** and dynamically sizes positions —
vs a **single static XGBoost** model with fixed sizing.

**Deliverable:** drawdown comparison during high-volatility crashes (COVID 2020, 2022 bear)
against the static model. Full report: [`results/report.html`](results/report.html).

## Headline results (test 2020–2024, SPY, long-only, 5 bps)

| Strategy | Total | Sharpe | Max DD | Exposure |
|---|---|---|---|---|
| Buy & Hold | +95.2% | 0.74 | −33.7% | 100% |
| Static XGBoost (fixed) | +47.8% | 0.52 | −28.3% | 44% |
| **ANFIS Regime-Aware** | **+64.6%** | **0.93** | **−18.4%** | 73% |

- **COVID crash (19 Feb–23 Mar 2020):** ANFIS −10.2% vs Static −24.7% vs BH −33.7% (**18.1 pp drawdown improvement**)
- **2022 bear:** ANFIS −15.0% vs Static −16.8% vs BH −24.5%
- Regime accuracy (walk-forward): **87.9%** · Static XGBoost 5-day direction: train 97.5% → test **49.5%** (overfit)

ANFIS earns more than static with half the volatility — at the cost of trailing Buy & Hold in bulls
(it sits in cash in Bear/Sideways). Risk-adjusted win, not a free lunch.

## Architecture

5-layer Sugeno ANFIS (Jang 1993), implemented from scratch in NumPy (`anfis.py`):
1. Fuzzification — Gaussian MFs, 3/input (Low/Med/High)
2. Rule firing — product, 27 rules
3. Normalisation
4. Consequent — linear Sugeno
5. Aggregation → regime score ∈ [−1, +1] → sizing = clip(0.5+0.5·score, 0, 1)

Hybrid learning: consequent by ridge least-squares (forward), premise by Adam backprop (backward).
Walk-forward annual retraining (adaptive) vs static XGBoost trained once (never retrained).

## Run it

```bash
pip install yfinance xgboost scikit-learn pandas numpy matplotlib
python run.py
```

Outputs in `results/`: `report.html`, 9 PNG charts, `metrics_summary.csv`,
`crash_windows.csv`, `daily_backtest.csv`, `ANFIS_vs_Static_Workbook.xlsx`, `anfis_params.npz`.

## Files

| File | What |
|---|---|
| `anfis.py` | ANFIS class (hybrid LSE + Adam) |
| `features.py` | Indicators, regime labels, feature sets |
| `backtest.py` | Backtest engine + metrics |
| `run.py` | Walk-forward experiment (final, V2) |
| `run_v1.py` | V1 archive (single-split, forward-return labels — superseded) |
| `make_report.py` | Builds `report.html` + Excel workbook |
| `results/` | Charts, CSVs, report, workbook |

## Design choices (and why)

- **Contemporaneous regime labels** (trend + VIX), not forward returns — regime is a slow state.
- **Fixed domain scaling** for ANFIS inputs (VIX 10→0, 40→1 etc.) — no train min/max leakage, COVID-proof.
- **Smoothed inputs + sizing** (5-day) — regimes move slowly; daily RSI/VIX whipsaw otherwise.
- **No lookahead:** walk-forward folds use only past data; positions shift 1 day; costs included.

See `results/report.html` for full methodology, charts, interpretation, and limitations.
# Fuzzy-Neural-Hybrid-Model-for-Regime-Aware-Trading-ANFIS-
# Sentiment-Driven-Robust-Portfolio-Optimization
