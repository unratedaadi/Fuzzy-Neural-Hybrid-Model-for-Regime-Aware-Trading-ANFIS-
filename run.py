"""
V2 — Improved ANFIS Regime-Aware Trading
Fixes from V1:
  - Smoothed inputs (5d) + fixed domain scaling (no train min/max leakage, COVID-proof)
  - Contemporaneous regime labels (trend + VIX) — regime is a slow state, not a daily forecast
  - Constrained premise: sigma floor 0.15, centres clipped, low LR -> interpretable Low/Med/High MFs
  - Walk-forward annual retraining (ANFIS is *adaptive*; static model never retrains)
  - Smoothed position sizing (5d trailing mean) -> turnover ↓, costs ↓
  - XGBoost target = 5-day forward direction (less noise than next-day)
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anfis import ANFIS
from features import compute_indicators, xgb_features
from backtest import run_backtest, metrics, window_metrics

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.grid': True, 'grid.alpha': 0.25, 'grid.linestyle': '--',
    'font.family': 'sans-serif', 'font.size': 10,
    'axes.titlesize': 13, 'axes.titleweight': 'bold',
    'axes.labelsize': 10, 'legend.fontsize': 9,
})
C_ANFIS = '#0e7c6b'; C_STATIC = '#c0392b'; C_BH = '#7f8c8d'

print("="*70); print("ANFIS V2 — downloading SPY + VIX"); print("="*70)
spy = yf.download("SPY", start="2014-01-01", end="2024-12-31", progress=False, auto_adjust=True)
vix = yf.download("^VIX", start="2014-01-01", end="2024-12-31", progress=False, auto_adjust=True)
if isinstance(spy.columns, pd.MultiIndex): spy.columns = spy.columns.get_level_values(0)
if isinstance(vix.columns, pd.MultiIndex): vix.columns = vix.columns.get_level_values(0)
df = spy[['Open','High','Low','Close','Volume']].copy()
df['VIX'] = vix['Close']
df = df.dropna()
df = compute_indicators(df)

# --- Smoothed, fixed-scaled ANFIS inputs (domain scaling, no leakage) ---
df['VIX_s'] = df['VIX'].rolling(5).mean()
df['RSI_s'] = df['RSI'].rolling(5).mean()
def fixed_scale():
    vol = np.clip((df['VIX_s'] - 10) / 30.0, 0, 1)          # VIX 10->0, 40->1
    mom = np.clip(df['RSI_s'] / 100.0, 0, 1)                # RSI 0-100
    trd = np.clip((df['trend_dist'] + 0.30) / 0.60, 0, 1)   # -30%->0, +30%->1
    return np.column_stack([vol.values, mom.values, trd.values])
X_all = fixed_scale()
df['x_vol'], df['x_mom'], df['x_trd'] = X_all[:,0], X_all[:,1], X_all[:,2]

# --- Contemporaneous regime label (slow state) ---
def regime_label(row):
    td, v = row['trend_dist'], row['VIX_s']
    if td > 0.03 and v < 28: return 1.0    # Bull: above long trend, calm
    if td < -0.03 and (v > 18 or td < -0.08): return -1.0  # Bear: below trend + stress
    return 0.0
df['regime_target'] = df.apply(regime_label, axis=1)
print("Regime distribution (full):")
print(df['regime_target'].value_counts(normalize=True).sort_index())
print("  -1 Bear, 0 Sideways, +1 Bull")

df = df.dropna(subset=['SMA200','RSI_s','VIX_s','ret_lag5']).copy()
X_all = fixed_scale()  # recompute aligned to dropped df
print(f"Rows after indicators: {len(df)}  {df.index[0].date()}..{df.index[-1].date()}")

# Patch ANFIS sigma floor for V2 (wider, smoother MFs)
orig_adam = ANFIS._adam_update
def patched_adam(self, grad_c, grad_s, beta1=0.9, beta2=0.999, eps=1e-8):
    orig_adam(self, grad_c, grad_s, beta1, beta2, eps)
    self.sigmas = np.clip(self.sigmas, 0.15, 0.45)
    self.centres = np.clip(self.centres, 0.10, 0.90)
ANFIS._adam_update = patched_adam

# ---------------- Walk-forward ANFIS ----------------
print("\n" + "="*70); print("Walk-forward ANFIS (retrain each year-end, predict next year)"); print("="*70)
test_years = [2020, 2021, 2022, 2023, 2024]
pred_all = np.full(len(df), np.nan)
sizing_all = np.full(len(df), np.nan)
idx_map = {d:i for i,d in enumerate(df.index)}
final_anfis = None
histories = {}
for yr in test_years:
    train_mask = df.index < f'{yr}-01-01'
    test_mask = (df.index >= f'{yr}-01-01') & (df.index < f'{yr+1}-01-01')
    Xtr = X_all[np.asarray(train_mask)]; ytr = df.loc[train_mask,'regime_target'].values
    Xte = X_all[np.asarray(test_mask)]; yte = df.loc[test_mask,'regime_target'].values
    print(f"\n--- Fold {yr}: train {train_mask.sum()} rows -> predict {test_mask.sum()} rows ---")
    anfis = ANFIS(n_inputs=3, n_mf=3, lr=0.01, ridge=1e-2, seed=42)
    # wider init
    anfis.sigmas[:] = 0.22
    anfis.fit(Xtr, ytr, epochs=50, verbose=False)
    rmse = np.sqrt(np.mean((anfis.predict(Xtr)-ytr)**2))
    print(f"  train RMSE={rmse:.4f}  final centres=\n{np.round(anfis.centres,2)}  sigmas=\n{np.round(anfis.sigmas,2)}")
    p = anfis.predict(Xte)
    pred_all[np.asarray(test_mask)] = p
    sizing_all[np.asarray(test_mask)] = anfis.position_sizing(p)
    histories[yr] = anfis.history_['rmse']
    final_anfis = anfis  # last fold's model for MF plot

df['anfis_pred'] = pred_all
df['anfis_sizing_raw'] = sizing_all
# Smooth sizing: 5d trailing mean (no lookahead)
df['anfis_sizing'] = df['anfis_sizing_raw'].rolling(5).mean()
# Also smooth pred for plotting
df['anfis_pred_s'] = df['anfis_pred'].rolling(5).mean()

test = df[df.index >= '2020-01-01'].copy()
def to_class(y):
    c = np.zeros_like(y, dtype=int); c[y>0.33]=1; c[y<-0.33]=-1; return c
yte = test['regime_target'].values; pte = test['anfis_pred'].fillna(0).values
acc = accuracy_score(to_class(yte), to_class(pte))
print(f"\nWalk-forward regime accuracy (test 2020-24) = {acc:.3f}")
print(classification_report(to_class(yte), to_class(pte), target_names=['Bear','Sideways','Bull'], zero_division=0))
cm = confusion_matrix(to_class(yte), to_class(pte), labels=[-1,0,1])
print("Confusion:\n", cm)

# ---------------- Static XGBoost (trained ONCE, never retrained) ----------------
print("\n" + "="*70); print("Static XGBoost — trained once on 2015-2019, 5-day direction"); print("="*70)
from xgboost import XGBClassifier
train_df = df[(df.index >= '2015-01-01') & (df.index <= '2019-12-31')].copy()
Xtr_x, cols = xgb_features(train_df)
# 5-day forward target
fwd5 = train_df['Close'].shift(-5) / train_df['Close'] - 1
ytr_x = (fwd5 > 0).astype(int).values
mask = ~np.isnan(ytr_x)
Xtr_x = Xtr_x[mask].fillna(0); ytr_x = ytr_x[mask]
xgb = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.04,
                    subsample=0.9, colsample_bytree=0.9, reg_lambda=2.0,
                    eval_metric='logloss', random_state=42, n_jobs=4)
xgb.fit(Xtr_x, ytr_x)
print(f"XGB train acc (5d dir) = {accuracy_score(ytr_x, xgb.predict(Xtr_x)):.3f}")
print("Importances:", sorted(zip(cols, xgb.feature_importances_), key=lambda x:-x[1])[:6])

Xte_x, _ = xgb_features(test)
Xte_x = Xte_x.fillna(0)
proba = xgb.predict_proba(Xte_x)[:,1]
# Smooth proba 5d to reduce whipsaw (still static model, just signal smoothing)
proba_s = pd.Series(proba, index=test.index).rolling(5).mean().values
signal_static = (proba_s > 0.5).astype(float)
# Test accuracy for 5d
fwd5_te = (test['Close'].shift(-5)/test['Close']-1 > 0).astype(int).values
valid = ~np.isnan(fwd5_te)
print(f"XGB test acc (5d dir) = {accuracy_score(fwd5_te[valid], (proba[valid]>0.5).astype(int)):.3f}")

# ---------------- Backtest ----------------
print("\n" + "="*70); print("Backtest V2 (5 bps, long-only, positions shifted 1 day)"); print("="*70)
spy_ret = test['ret'].values; dates = test.index
sizing = test['anfis_sizing'].fillna(0.5).values
def shift(p):
    o = np.empty_like(p, dtype=float); o[0]=0.0; o[1:]=p[:-1]; return o
pos_static = shift(signal_static)
pos_anfis_pure = shift(sizing)
pos_hybrid = shift(sizing * signal_static)
pos_bh = shift(np.ones_like(spy_ret))
eq_s, ret_s, dd_s = run_backtest(dates, spy_ret, pos_static)
eq_a, ret_a, dd_a = run_backtest(dates, spy_ret, pos_anfis_pure)
eq_h, ret_h, dd_h = run_backtest(dates, spy_ret, pos_hybrid)
eq_b, ret_b, dd_b = run_backtest(dates, spy_ret, pos_bh)
m_s = metrics(dates, eq_s, ret_s, spy_ret, pos_static)
m_a = metrics(dates, eq_a, ret_a, spy_ret, pos_anfis_pure)
m_h = metrics(dates, eq_h, ret_h, spy_ret, pos_hybrid)
m_b = metrics(dates, eq_b, ret_b, spy_ret, pos_bh)
summary = pd.DataFrame([
    {'Strategy':'Buy & Hold', **m_b},
    {'Strategy':'Static XGBoost (fixed sizing)', **m_s},
    {'Strategy':'ANFIS Regime-Aware (pure sizing)', **m_a},
    {'Strategy':'ANFIS × XGBoost Hybrid', **m_h},
])
summary.to_csv(os.path.join(OUT,'metrics_summary.csv'), index=False)
print(summary[['Strategy','Total Return','CAGR','Volatility (ann.)','Sharpe','Sortino','Max Drawdown','Calmar','Exposure','Turnover (ann.)']].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

windows = {
    'COVID Crash (19 Feb - 23 Mar 2020)': ('2020-02-19','2020-03-23'),
    'COVID Crash + Recovery (19 Feb - 31 Dec 2020)': ('2020-02-19','2020-12-31'),
    '2022 Bear Market (03 Jan - 12 Oct 2022)': ('2022-01-03','2022-10-12'),
    'Full Test 2020-2024': ('2020-01-01','2024-12-31'),
}
rows=[]
for name,(s,e) in windows.items():
    ws = window_metrics(dates, eq_s, ret_s, spy_ret, pos_static, s, e)
    wa = window_metrics(dates, eq_a, ret_a, spy_ret, pos_anfis_pure, s, e)
    wh = window_metrics(dates, eq_h, ret_h, spy_ret, pos_hybrid, s, e)
    wb = window_metrics(dates, eq_b, ret_b, spy_ret, pos_bh, s, e)
    if ws and wa and wb:
        rows.append({'Window':name,
            'Static Return':ws['Window Return'],'Static MaxDD':ws['Window Max Drawdown'],
            'ANFIS Return':wa['Window Return'],'ANFIS MaxDD':wa['Window Max Drawdown'],
            'Hybrid Return':wh['Window Return'],'Hybrid MaxDD':wh['Window Max Drawdown'],
            'BH Return':wb['Window Return'],'BH MaxDD':wb['Window Max Drawdown'],
            'DD Improvement vs Static (pp)':(wa['Window Max Drawdown']-ws['Window Max Drawdown'])*100,
            'Return Diff vs Static (pp)':(wa['Window Return']-ws['Window Return'])*100})
win_df = pd.DataFrame(rows)
win_df.to_csv(os.path.join(OUT,'crash_windows.csv'), index=False)
print("\n"+win_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

daily = pd.DataFrame({'SPY_Close':test['Close'].values,'VIX':test['VIX'].values,'spy_ret':spy_ret,
    'anfis_pred':pte,'anfis_sizing':sizing,'xgb_proba':proba,'xgb_proba_s':proba_s,
    'pos_static':pos_static,'pos_anfis':pos_anfis_pure,'pos_hybrid':pos_hybrid,'pos_bh':pos_bh,
    'eq_static':eq_s,'eq_anfis':eq_a,'eq_hybrid':eq_h,'eq_bh':eq_b,
    'dd_static':dd_s,'dd_anfis':dd_a,'dd_hybrid':dd_h,'dd_bh':dd_b,'regime_true':yte}, index=dates)
daily.to_csv(os.path.join(OUT,'daily_backtest.csv'))
np.savez(os.path.join(OUT,'anfis_params.npz'), centres=final_anfis.centres, sigmas=final_anfis.sigmas,
         theta=final_anfis.theta, rules=final_anfis.rules)

# ---------------- Plots V2 ----------------
print("\nGenerating plots...")
def save(fig,name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT,name), dpi=200, bbox_inches='tight'); plt.close(fig); print(f"  {name}")

fig, ax = plt.subplots(figsize=(12,5))
ax.plot(dates, eq_b, label='Buy & Hold', color=C_BH, lw=1.4, ls='--')
ax.plot(dates, eq_s, label='Static XGBoost (fixed sizing)', color=C_STATIC, lw=1.6)
ax.plot(dates, eq_a, label='ANFIS Regime-Aware (pure)', color=C_ANFIS, lw=2.2)
ax.plot(dates, eq_h, label='ANFIS × XGBoost Hybrid', color='#8e44ad', lw=1.4, ls='-.')
ax.set_title('Equity Curves — Test Period 2020–2024 (start = 100)'); ax.set_ylabel('Equity'); ax.legend(loc='upper left'); ax.set_xlabel('Date')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m')); save(fig,'01_equity_curves.png')

fig, ax = plt.subplots(figsize=(12,4.5))
ax.fill_between(dates, dd_b*100, 0, color=C_BH, alpha=0.25, label='Buy & Hold')
ax.plot(dates, dd_s*100, color=C_STATIC, lw=1.4, label='Static XGBoost')
ax.plot(dates, dd_a*100, color=C_ANFIS, lw=1.8, label='ANFIS Regime-Aware')
ax.set_title('Drawdown (%) — ANFIS cuts depth & duration vs static model'); ax.set_ylabel('Drawdown %'); ax.legend(loc='lower left'); ax.set_xlabel('Date')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m')); save(fig,'02_drawdown.png')

for label, (s,e), fname in [
    ('COVID Crash Zoom — 15 Jan to 30 Jun 2020', ('2020-01-15','2020-06-30'), '03_covid_crash.png'),
    ('2022 Bear Market Zoom — Nov 2021 to Mar 2023', ('2021-11-01','2023-03-31'), '04_2022_bear.png')]:
    mask = (dates >= s) & (dates <= e)
    fig, (ax1, ax2) = plt.subplots(2,1, figsize=(12,6), sharex=True, gridspec_kw={'height_ratios':[2,1]})
    ax1.plot(dates[mask], eq_b[mask], label='Buy & Hold', color=C_BH, ls='--', lw=1.4)
    ax1.plot(dates[mask], eq_s[mask], label='Static XGBoost', color=C_STATIC, lw=1.6)
    ax1.plot(dates[mask], eq_a[mask], label='ANFIS Regime-Aware', color=C_ANFIS, lw=2.2)
    ax1.set_title(label); ax1.set_ylabel('Equity'); ax1.legend()
    ax2.fill_between(dates[mask], dd_a[mask]*100, 0, color=C_ANFIS, alpha=0.3)
    ax2.plot(dates[mask], dd_s[mask]*100, color=C_STATIC, lw=1.4, label='Static')
    ax2.plot(dates[mask], dd_a[mask]*100, color=C_ANFIS, lw=1.6, label='ANFIS')
    ax2.set_ylabel('Drawdown %'); ax2.legend(); ax2.set_xlabel('Date'); save(fig,fname)

fig, (ax1, ax2) = plt.subplots(2,1, figsize=(12,6), sharex=True, gridspec_kw={'height_ratios':[2,1]})
ax1.plot(dates, test['anfis_pred_s'].values, color=C_ANFIS, lw=1.4, label='ANFIS regime score (5d smoothed)')
ax1.axhline(0.33, color='green', ls=':', lw=1); ax1.axhline(-0.33, color='red', ls=':', lw=1); ax1.axhline(0, color='grey', lw=0.8)
ax1.fill_between(dates, test['anfis_pred_s'].values, 0.33, where=(test['anfis_pred_s'].values>0.33), color='green', alpha=0.15)
ax1.fill_between(dates, test['anfis_pred_s'].values, -0.33, where=(test['anfis_pred_s'].values<-0.33), color='red', alpha=0.15)
ax1.set_title('ANFIS Regime Score over Time (walk-forward, smoothed)'); ax1.set_ylabel('Regime score'); ax1.set_ylim(-1.2,1.2); ax1.legend(loc='upper left')
ax2.plot(dates, test['VIX'].values, color='#e67e22', lw=1.2, label='VIX')
ax2b = ax2.twinx(); ax2b.plot(dates, sizing, color=C_ANFIS, lw=1.6, label='ANFIS position sizing')
ax2b.set_ylabel('Position sizing (0–1)', color=C_ANFIS); ax2b.set_ylim(0,1.05); ax2.set_ylabel('VIX'); ax2.legend(loc='upper left'); ax2.set_xlabel('Date')
save(fig,'05_regime_vix.png')

fig, axes = plt.subplots(1,3, figsize=(13,4), sharey=True)
names = ['Volatility (VIX, 5d)', 'Momentum (RSI, 5d)', 'Trend (dist to SMA200)']
xgrid = np.linspace(0,1,200)
for i, ax in enumerate(axes):
    for m in range(final_anfis.n_mf):
        c = final_anfis.centres[i,m]; s_ = final_anfis.sigmas[i,m]
        mu = np.exp(-(xgrid-c)**2/(2*s_**2))
        ax.plot(xgrid, mu, lw=2, label=f'MF{m+1} (c={c:.2f}, σ={s_:.2f})')
    ax.set_title(names[i]); ax.set_xlabel('Normalised input [0,1]'); ax.set_ylim(0,1.05); ax.legend(fontsize=8)
axes[0].set_ylabel('Membership μ(x)')
fig.suptitle('ANFIS Gaussian Membership Functions (final walk-forward fold, 2024)', fontweight='bold', fontsize=13)
save(fig,'06_membership_functions.png')

fig, ax = plt.subplots(figsize=(9,4))
for yr, h in histories.items():
    ax.plot(range(1,len(h)+1), h, lw=1.4, label=f'Fold {yr}')
ax.set_title('ANFIS Training RMSE per Walk-Forward Fold'); ax.set_xlabel('Epoch'); ax.set_ylabel('RMSE'); ax.legend()
save(fig,'07_training_loss.png')

fig, ax = plt.subplots(figsize=(5,4.5))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks([0,1,2]); ax.set_yticks([0,1,2]); ax.set_xticklabels(['Bear','Sideways','Bull']); ax.set_yticklabels(['Bear','Sideways','Bull'])
ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title('Regime Confusion Matrix (test, walk-forward)')
for i in range(3):
    for j in range(3):
        ax.text(j,i,str(cm[i,j]), ha='center', va='center', fontsize=13, color='white' if cm[i,j]>cm.max()/2 else 'black', fontweight='bold')
fig.colorbar(im, ax=ax, shrink=0.9); save(fig,'08_confusion_matrix.png')

fig, ax = plt.subplots(figsize=(12,4))
ax.plot(dates, pos_static, color=C_STATIC, lw=1.2, label='Static exposure (0/1)')
ax.plot(dates, pos_anfis_pure, color=C_ANFIS, lw=1.8, label='ANFIS exposure (regime-scaled)')
ax.set_title('Market Exposure over Time — ANFIS de-risks in Bear regimes'); ax.set_ylabel('Position'); ax.set_ylim(-0.05,1.05); ax.legend(); ax.set_xlabel('Date')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m')); save(fig,'09_exposure.png')

print(f"\nHEADLINE V2: Static MaxDD={m_s['Max Drawdown']*100:.1f}% Sharpe={m_s['Sharpe']:.2f} Total={m_s['Total Return']*100:.1f}%")
print(f"HEADLINE V2: ANFIS  MaxDD={m_a['Max Drawdown']*100:.1f}% Sharpe={m_a['Sharpe']:.2f} Total={m_a['Total Return']*100:.1f}%")
print(f"HEADLINE V2: BH     MaxDD={m_b['Max Drawdown']*100:.1f}% Sharpe={m_b['Sharpe']:.2f} Total={m_b['Total Return']*100:.1f}%")
print("Done V2.")
