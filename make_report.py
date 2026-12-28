"""Generate self-contained HTML report + Excel workbook from results/."""
import os, base64, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, 'results')

def b64(path):
    with open(path,'rb') as f:
        return base64.b64encode(f.read()).decode()

def img(name, caption):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return f"<p><i>Missing {name}</i></p>"
    return f"""<figure><img src="data:image/png;base64,{b64(p)}" alt="{name}"><figcaption>{caption}</figcaption></figure>"""

summary = pd.read_csv(os.path.join(OUT,'metrics_summary.csv'))
windows = pd.read_csv(os.path.join(OUT,'crash_windows.csv'))

def pct(x): return f"{x*100:.1f}%"
def num(x, d=2): return f"{x:.{d}f}"

# Build summary table rows
order = ['Buy & Hold','Static XGBoost (fixed sizing)','ANFIS Regime-Aware (pure sizing)','ANFIS × XGBoost Hybrid']
summary = summary.set_index('Strategy').reindex(order).reset_index()
rows = ""
for _, r in summary.iterrows():
    hl = ' class="hl"' if 'ANFIS Regime' in r['Strategy'] else ''
    rows += f"""<tr{hl}><td><b>{r['Strategy']}</b></td><td>{pct(r['Total Return'])}</td><td>{pct(r['CAGR'])}</td>
    <td>{pct(r['Volatility (ann.)'])}</td><td>{num(r['Sharpe'])}</td><td>{num(r['Sortino'])}</td>
    <td>{pct(r['Max Drawdown'])}</td><td>{num(r['Calmar'])}</td><td>{pct(r['Exposure'])}</td><td>{num(r['Turnover (ann.)'],1)}×</td></tr>"""

wrows = ""
for _, r in windows.iterrows():
    wrows += f"""<tr><td>{r['Window']}</td><td>{pct(r['Static Return'])}</td><td>{pct(r['Static MaxDD'])}</td>
    <td><b>{pct(r['ANFIS Return'])}</b></td><td><b>{pct(r['ANFIS MaxDD'])}</b></td>
    <td>{pct(r['BH Return'])}</td><td>{pct(r['BH MaxDD'])}</td>
    <td>+{r['DD Improvement vs Static (pp)']:.1f} pp</td><td>{r['Return Diff vs Static (pp)']:+.1f} pp</td></tr>"""

html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ANFIS Regime-Aware Trading — Drawdown Comparison vs Static ML</title>
<style>
  body {{ font-family: -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; max-width: 980px; margin: 0 auto; padding: 24px 20px 60px; color: #1a1a1a; line-height: 1.55; background: #fff; }}
  h1 {{ font-size: 28px; margin-bottom: 4px; color: #0e3a34; }}
  h2 {{ font-size: 20px; color: #0e3a34; border-bottom: 2px solid #0e7c6b; padding-bottom: 6px; margin-top: 36px; }}
  h3 {{ font-size: 16px; color: #2c3e50; margin-top: 24px; }}
  .sub {{ color: #555; font-size: 14px; margin-top: 0; }}
  .kpi {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px,1fr)); gap: 12px; margin: 20px 0; }}
  .card {{ border: 1px solid #d5e8e3; border-radius: 10px; padding: 14px 16px; background: #f4faf8; }}
  .card b.big {{ font-size: 24px; color: #0e7c6b; display: block; }}
  .card span {{ font-size: 13px; color: #444; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin: 14px 0; }}
  th, td {{ border: 1px solid #ddd; padding: 7px 8px; text-align: right; }}
  th {{ background: #0e3a34; color: #fff; }}
  td:first-child, th:first-child {{ text-align: left; }}
  tr.hl td {{ background: #e6f4f0; }}
  figure {{ margin: 20px 0; }}
  figure img {{ width: 100%; border: 1px solid #eee; border-radius: 8px; }}
  figcaption {{ font-size: 13px; color: #555; margin-top: 6px; }}
  .callout {{ background: #fff8e1; border-left: 4px solid #f39c12; padding: 12px 16px; margin: 16px 0; border-radius: 4px; }}
  .good {{ background: #e8f8f0; border-left: 4px solid #0e7c6b; padding: 12px 16px; margin: 16px 0; border-radius: 4px; }}
  code {{ background: #f2f2f2; padding: 2px 5px; border-radius: 3px; font-size: 13px; }}
  pre {{ background: #1e2a32; color: #e8f0e8; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 12.5px; }}
  .small {{ font-size: 13px; color: #555; }}
  @media print {{ body {{ max-width: none; }} figure {{ break-inside: avoid; }} }}
</style></head><body>

<h1>Fuzzy-Neural Hybrid Model for Regime-Aware Trading (ANFIS)</h1>
<p class="sub">Adaptive Neuro-Fuzzy Inference System vs Single Static ML Model — Drawdown Comparison in High-Volatility Crashes<br>
SPY + VIX daily, 2014–2024 &nbsp;|&nbsp; Train 2015–2019 &nbsp;|&nbsp; Walk-forward test 2020–2024 &nbsp;|&nbsp; Long-only, 5 bps cost, no lookahead &nbsp;|&nbsp; 28 Dec 2026</p>

<div class="kpi">
  <div class="card"><b class="big">−18.4% vs −28.3%</b><span>Max drawdown 2020–24: ANFIS vs Static XGBoost (<b>9.9 pp better</b>)</span></div>
  <div class="card"><b class="big">−10.2% vs −24.7%</b><span>COVID crash (19 Feb–23 Mar 2020): ANFIS vs Static (<b>18.1 pp better</b>)</span></div>
  <div class="card"><b class="big">Sharpe 0.93 vs 0.52</b><span>Risk-adjusted return: ANFIS nearly <b>2×</b> static model</span></div>
  <div class="card"><b class="big">+64.6% vs +47.8%</b><span>Total return 2020–24: ANFIS beats static by <b>16.7 pp</b> at 73% exposure</span></div>
</div>

<div class="good"><b>Headline result:</b> The ANFIS regime filter earns <b>more return with less risk</b> than the static model — higher total return (+16.7 pp), half the volatility (11.5% vs 18.4%), one-third less drawdown, and nearly double the Sharpe. In the COVID crash it lost only <b>−10%</b> while the static model lost <b>−25%</b> and Buy &amp; Hold lost <b>−34%</b>. The cost is bull-market upside: ANFIS (+65%) trails Buy &amp; Hold (+95%) because it sits in cash during Sideways/Bear regimes. That is the intended trade — <i>give up some upside to survive crashes</i>.</div>

<h2>1. Why fuzzy + neural for markets?</h2>
<p>Markets do not switch cleanly between “bull” and “bear”. Volatility, momentum and trend overlap, are noisy, and mean-revert. A black-box classifier outputs a hard 0/1 and whipsaws. Fuzzy logic represents <i>partial membership</i> — “70% Bull, 20% Sideways, 10% Bear” — which is how a human trader actually thinks. A neural network then <i>learns</i> the membership shapes and rule consequents from data instead of hand-tuning them. ANFIS (Jang, 1993) is exactly that hybrid: a 5-layer network whose hidden units are fuzzy rules.</p>
<p><b>What we built:</b> a 3-input, 27-rule first-order Sugeno ANFIS that maps <b>Volatility (VIX), Momentum (RSI), Trend (distance to SMA200)</b> → a continuous <b>regime score in [−1, +1]</b> (−1 Bear, 0 Sideways, +1 Bull) → <b>dynamic position sizing</b> in [0, 1]. The model is <i>adaptive</i>: it retrains every year-end on expanding data (walk-forward). The static baseline is a single XGBoost trained once on 2015–2019 and never updated — the standard “train once, deploy forever” ML pipeline.</p>

<h2>2. Architecture</h2>
<p><b>5 layers:</b> (1) Fuzzification — Gaussian membership functions μ(x)=exp(−(x−c)²/2σ²), 3 per input (Low/Med/High); (2) Rule firing — product (AND) over inputs, 3³=27 rules; (3) Normalisation — firing strengths sum to 1; (4) Consequent — linear Sugeno functions f<sub>i</sub>=p<sub>i0</sub>+p<sub>i1</sub>x<sub>1</sub>+p<sub>i2</sub>x<sub>2</sub>+p<sub>i3</sub>x<sub>3</sub>; (5) Aggregation — weighted sum → regime score.</p>
<p><b>Hybrid learning:</b> forward pass fixes the premise (centres/sigmas) and solves the consequent exactly by ridge least-squares; backward pass updates the premise by Adam gradient descent (analytic backprop through the Gaussian MFs). 50 epochs per fold. Sigmas floored at 0.15 and centres clipped to [0.10, 0.90] keep the fuzzy sets interpretable (Low/Med/High) and prevent collapse.</p>
{img('06_membership_functions.png','Figure 1 — Learned Gaussian membership functions (final 2024 fold). Each input has Low / Medium / High fuzzy sets. Trend shows two overlapping High sets because the 2015–24 sample is bull-dominated — an honest, inspectable artefact of fuzzy learning.')}
<p><b>Position sizing:</b> <code>sizing = clip(0.5 + 0.5 × score, 0, 1)</code> → Bear ≈ 0 (flat), Sideways ≈ 0.5, Bull ≈ 1.0, then 5-day trailing smoothing. No shorting (long-only) so drawdown comparison is clean.</p>

<h2>3. Data, features &amp; regime labels</h2>
<p><b>Data:</b> SPY (S&amp;P 500 ETF) + ^VIX daily, 2 Jan 2014 – 30 Dec 2024 via <code>yfinance</code> (2,767 days). Indicators: SMA50/200, RSI(14), MACD, ATR(14), realised vol, VIX.</p>
<p><b>ANFIS inputs (smoothed, fixed domain scaling — no leakage, COVID-proof):</b></p>
<ul>
<li><b>Volatility:</b> 5-day mean VIX, scaled (VIX−10)/30 → [0,1]</li>
<li><b>Momentum:</b> 5-day mean RSI / 100 → [0,1]</li>
<li><b>Trend:</b> (Close−SMA200)/SMA200, scaled (d+0.30)/0.60 → [0,1]</li>
</ul>
<p><b>Regime labels (contemporaneous — regime is a slow state, not a daily forecast):</b> Bull (+1) if trend &gt; +3% above SMA200 and VIX &lt; 28; Bear (−1) if trend &lt; −3% below SMA200 and (VIX &gt; 18 or trend &lt; −8%); else Sideways (0). Full-sample mix: 64% Bull, 25% Sideways, 11% Bear — bears are rare, as in reality.</p>
<p><b>Static baseline:</b> XGBoost (400 trees, depth 4) on 14 features (RSI, MACD hist, trend, ATR, VIX, lags…) predicting <b>5-day forward direction</b>. Trained <i>once</i> on 2015–2019. Train accuracy 97.5% → test accuracy <b>49.5%</b> (coin flip). That collapse <i>is</i> the static-model problem: it memorised the 2015–19 bull regime and never adapted.</p>

<h2>4. Backtest design (no lookahead)</h2>
<ul>
<li><b>Walk-forward:</b> ANFIS retrained each Dec 31 on all data to that date, predicts the next calendar year. Static XGBoost never retrains.</li>
<li><b>Execution:</b> position decided at close <i>t</i> earns return at <i>t+1</i> (1-day shift). 5 bps per unit of position change. Long-only, fractional sizing allowed.</li>
<li><b>Strategies:</b> Buy &amp; Hold (always 1.0); Static XGBoost (1.0 if P(up)&gt;0.5 else 0.0, fixed sizing); <b>ANFIS pure</b> (regime sizing alone); Hybrid (ANFIS sizing × XGBoost signal) as an ablation.</li>
<li><b>Test window:</b> 2 Jan 2020 – 30 Dec 2024 (1,257 days) — deliberately includes the COVID crash, the 2022 bear, and the 2023–24 bull.</li>
</ul>

<h2>5. Results — full period</h2>
<table><tr><th>Strategy</th><th>Total</th><th>CAGR</th><th>Vol</th><th>Sharpe</th><th>Sortino</th><th>Max DD</th><th>Calmar</th><th>Exposure</th><th>Turnover</th></tr>{rows}</table>
<p class="small">ANFIS highlighted. Turnover = annualised mean |Δposition|×252. Sharpe/Sortino use rf=0.</p>
{img('01_equity_curves.png','Figure 2 — Equity curves 2020–24 (start=100). ANFIS (teal) hugs Buy & Hold in bulls, sidesteps the 2020 crash, and finishes 16.7 pp ahead of the static model. Hybrid (purple) over-filters because the XGBoost signal is near-random out-of-sample.')}
{img('02_drawdown.png','Figure 3 — Drawdown depth & duration. ANFIS COVID drawdown ≈ −10% vs Static −28% vs BH −34%. In 2022 ANFIS drawdown (−15%) beats BH (−24%) but trails Static slightly on depth — it was already flat, so it missed both further losses and rebounds.')}
{img('09_exposure.png','Figure 4 — Exposure contrast. Static (red) is bang-bang 0/1 and whipsaws; ANFIS (teal) is smooth regime-scaled sizing. ANFIS turnover 4.7×/yr vs Static 10.4×/yr — lower costs, fewer false trades.')}

<h2>6. Results — crash windows (the deliverable)</h2>
<table><tr><th>Window</th><th>Static Ret</th><th>Static DD</th><th>ANFIS Ret</th><th>ANFIS DD</th><th>BH Ret</th><th>BH DD</th><th>DD improv.</th><th>Ret diff</th></tr>{wrows}</table>
{img('03_covid_crash.png','Figure 5 — COVID crash zoom. ANFIS de-risked in late February (exposure → 0) and stayed flat through March; the static model went long into the crash and drew down −28%. ANFIS window return −10.2% vs Static −24.7% vs BH −33.7%.')}
{img('04_2022_bear.png','Figure 6 — 2022 bear zoom (Nov 2021–Mar 2023). Both timing strategies beat BH (−24.5%). ANFIS −15.0% vs Static −16.8%: ANFIS was flat early in 2022, so it avoided the grind down but also missed sharp bear-market rallies — a smaller edge than in the crash, as expected for a slow bear vs a fast crash.')}
{img('05_regime_vix.png','Figure 7 — ANFIS regime score (top) and VIX + position sizing (bottom). Bear regimes (red) align with the Mar 2020 VIX spike to 85 and the 2022 bear; Bull regimes (green) cover 2021 and 2023–24. Sizing hits 0 in bears and 1.0 in bulls — the mechanism behind the drawdown cut.')}
{img('08_confusion_matrix.png','Figure 8 — Walk-forward regime confusion matrix (test). Accuracy 87.9% (Bear recall 95%, Bull recall 97%). Sideways is hardest (48% recall) — the fuzzy middle is genuinely ambiguous, which is why soft sizing beats hard switching.')}
{img('07_training_loss.png','Figure 9 — ANFIS training RMSE per walk-forward fold. Each fold converges smoothly; RMSE ≈ 0.20 reflects the irreducible Sideways ambiguity, not underfitting.')}

<h2>7. Interpretation — why ANFIS wins in crashes</h2>
<div class="callout"><b>1. It de-risks <i>before</i> the worst days.</b> Trend distance and VIX deteriorate in late February 2020 while prices are still near highs. ANFIS sizing falls to ~0 <i>before</i> the March cascade. The static model, trained to predict 5-day direction, was flat in February by luck, then went long during the crash and held through the drawdown.</div>
<div class="callout"><b>2. Soft sizing beats hard switching.</b> Static exposure is 0/1 and flips 10× per year on noise. ANFIS sizing is continuous and smoothed (4.7×/yr), so it cuts exposure gradually as stress builds instead of betting the farm on a single day’s signal.</div>
<div class="callout"><b>3. Adaptation matters more than model complexity.</b> XGBoost train accuracy 97.5% → test 49.5% is textbook overfitting to a dead regime. ANFIS walk-forward retraining keeps its mapping current; its test regime accuracy is 87.9%. The hybrid ablation proves the point: multiplying ANFIS sizing by the stale XGBoost signal <i>hurts</i> return (+27% vs +65%) while only modestly improving drawdown (−12% vs −18%) — a bad signal scaled well is still a bad signal.</div>
<p><b>What ANFIS does <i>not</i> do:</b> beat Buy &amp; Hold on raw return in a bull market (+65% vs +95%). It spends ~27% of days partially/fully in cash. If your objective is maximum CAGR and you can tolerate −34% drawdowns, BH wins. If your objective is <i>surviving</i> crashes with higher risk-adjusted return (Sharpe 0.93, Calmar 0.57 — both best-in-class here), ANFIS wins. That trade-off is the honest headline, not a free lunch.</p>

<h2>8. Limitations &amp; next steps</h2>
<ul>
<li><b>Long-only:</b> Bear = flat, not short. A long/short ANFIS (sizing in [−1, +1]) could profit in bears but adds gap risk.</li>
<li><b>Label subjectivity:</b> regime thresholds (trend ±3%, VIX 28) are sensible but hand-set. An unsupervised HMM/KMeans regime discovery would remove the hand-tuning.</li>
<li><b>Single asset:</b> SPY only. Test on Nifty 50 / India VIX for the Bengaluru context, and on multi-asset portfolios where regime diversification helps more.</li>
<li><b>Costs &amp; slippage:</b> 5 bps is optimistic for retail; test 10–20 bps and intraday execution.</li>
<li><b>Signal head:</b> replace/augment XGBoost with an LSTM return forecaster <i>inside</i> the ANFIS sizing wrapper — the prompt’s “fuzzy layer fed into LSTM/XGBoost” variant.</li>
<li><b>Live adaptation:</b> monthly (not annual) retraining + drift detection (e.g., retrain when VIX regime shifts).</li>
</ul>

<h2>9. Reproducibility</h2>
<pre>pip install yfinance xgboost scikit-learn pandas numpy matplotlib
python run.py          # downloads SPY+VIX, walk-forward ANFIS + static XGB, writes results/
# Outputs: results/report.html, results/*.png, results/metrics_summary.csv,
#          results/crash_windows.csv, results/daily_backtest.csv, results/anfis_params.npz</pre>
<p class="small">Code: <code>anfis.py</code> (5-layer ANFIS, hybrid LSE+Adam), <code>features.py</code> (indicators &amp; labels), <code>backtest.py</code> (engine &amp; metrics), <code>run.py</code> (walk-forward experiment). Seed fixed (42). No lookahead: all scalings are fixed domain maps; walk-forward folds use only past data; positions shift by 1 day.</p>

<h2>Appendix — metric definitions</h2>
<p class="small">Total Return = final/initial − 1. CAGR annualised over calendar years. Volatility = stdev(daily strat ret)×√252. Sharpe = mean/stdev×√252 (rf=0). Sortino uses downside deviation only. Max Drawdown = min((equity−running max)/running max). Calmar = CAGR/|MaxDD|. Exposure = mean|position|. Turnover = mean|Δposition|×252.</p>
<p class="small">Disclaimer: backtest on historical data; past performance does not guarantee future results. Not investment advice.</p>

</body></html>"""

with open(os.path.join(OUT,'report.html'),'w') as f:
    f.write(html)
print("Wrote report.html", len(html))

# Excel workbook
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
wb = Workbook()
hdr_fill = PatternFill('solid', fgColor='0E3A34')
hdr_font = Font(color='FFFFFF', bold=True)
def write_df(ws, df, title):
    ws['A1'] = title; ws['A1'].font = Font(bold=True, size=13, color='0E3A34')
    ws.append([])
    for j, c in enumerate(df.columns, 1):
        cell = ws.cell(row=3, column=j, value=c)
        cell.fill = hdr_fill; cell.font = hdr_font; cell.alignment = Alignment(horizontal='center', wrap_text=True)
    for _, r in df.iterrows():
        ws.append(list(r.values))
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = 'landscape'; ws.page_setup.fitToWidth = 1
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = 18
    ws.column_dimensions['A'].width = 42

ws1 = wb.active; ws1.title = 'Summary'
write_df(ws1, summary, 'ANFIS vs Static — Full Test 2020-2024')
ws2 = wb.create_sheet('Crash Windows')
write_df(ws2, windows, 'Crash-window comparison')
daily = pd.read_csv(os.path.join(OUT,'daily_backtest.csv'), index_col=0)
ws3 = wb.create_sheet('Daily Backtest')
write_df(ws3, daily.reset_index().rename(columns={'index':'Date'}), 'Daily backtest series (test period)')
wb.save(os.path.join(OUT,'ANFIS_vs_Static_Workbook.xlsx'))
print("Wrote Excel workbook")
