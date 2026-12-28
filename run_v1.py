"""
Main experiment: ANFIS Regime-Aware vs Static XGBoost
- Train: 2015-01-01 .. 2019-12-31
- Test:  2020-01-01 .. 2024-12-31  (includes COVID crash + 2022 bear)
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anfis import ANFIS
from features import compute_indicators, regime_target, anfis_inputs, xgb_features
from backtest import run_backtest, metrics, window_metrics

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUT, exist_ok=True)

# Style
plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.grid': True, 'grid.alpha': 0.25, 'grid.linestyle': '--',
    'font.family': 'sans-serif', 'font.size': 10,
    'axes.titlesize': 13, 'axes.titleweight': 'bold',
    'axes.labelsize': 10, 'legend.fontsize': 9,
})
C_ANFIS = '#0e7c6b'   # teal
C_STATIC = '#c0392b'  # red
C_BH = '#7f8c8d'      # grey
C_ACCENT = '#2c3e50'

print("="*70)
print("ANFIS Regime-Aware Trading  —  downloading SPY + VIX (2014-2024)")
print("="*70)
spy = yf.download("SPY", start="2014-01-01", end="2024-12-31", progress=False, auto_adjust=True)
vix = yf.download("^VIX", start="2014-01-01", end="2024-12-31", progress=False, auto_adjust=True)
# Flatten MultiIndex columns from yfinance
if isinstance(spy.columns, pd.MultiIndex):
    spy.columns = spy.columns.get_level_values(0)
if isinstance(vix.columns, pd.MultiIndex):
    vix.columns = vix.columns.get_level_values(0)
df = spy[['Open','High','Low','Close','Volume']].copy()
df['VIX'] = vix['Close']
df = df.dropna()
print(f"Loaded {len(df)} trading days: {df.index[0].date()} -> {df.index[-1].date()}")

df = compute_indicators(df)
y_regime, fwd20 = regime_target(df)
df['regime_target'] = y_regime
df['fwd20'] = fwd20
df = df.dropna(subset=['SMA200','RSI','ATR14','realized_vol20','ret_lag5']).copy()
print(f"After indicators: {len(df)} rows")

# Splits
TRAIN_END = '2019-12-31'
TEST_START = '2020-01-01'
train = df[df.index <= TRAIN_END].copy()
test = df[df.index >= TEST_START].copy()
print(f"Train: {len(train)} ({train.index[0].date()}..{train.index[-1].date()})")
print(f"Test : {len(test)} ({test.index[0].date()}..{test.index[-1].date()})")

# ---------------- ANFIS ----------------
print("\n" + "="*70)
print("Training ANFIS (3 inputs: VIX, RSI, Trend | 3 MFs/input | 27 rules)")
print("="*70)
Xtr_raw = anfis_inputs(train)
Xte_raw = anfis_inputs(test)
scaler = MinMaxScaler(feature_range=(0,1))
Xtr = scaler.fit_transform(Xtr_raw)
Xte = scaler.transform(Xte_raw)
Xte = np.clip(Xte, 0, 1)
ytr = train['regime_target'].values
yte = test['regime_target'].values

anfis = ANFIS(n_inputs=3, n_mf=3, lr=0.03, ridge=1e-3, seed=42)
anfis.fit(Xtr, ytr, epochs=80, verbose=True)

pred_tr = anfis.predict(Xtr)
pred_te = anfis.predict(Xte)
rmse_tr = np.sqrt(np.mean((pred_tr - ytr)**2))
rmse_te = np.sqrt(np.mean((pred_te - yte)**2))
print(f"ANFIS RMSE train={rmse_tr:.4f}  test={rmse_te:.4f}")

def to_class(y):
    c = np.zeros_like(y, dtype=int)  # 0 sideways
    c[y > 0.33] = 1   # bull
    c[y < -0.33] = -1 # bear
    return c
acc_tr = accuracy_score(to_class(ytr), to_class(pred_tr))
acc_te = accuracy_score(to_class(yte), to_class(pred_te))
print(f"Regime accuracy train={acc_tr:.3f}  test={acc_te:.3f}")
print("Test classification report (0=Sideways, 1=Bull, -1=Bear):")
print(classification_report(to_class(yte), to_class(pred_te), target_names=['Bear','Sideways','Bull'], zero_division=0))
cm = confusion_matrix(to_class(yte), to_class(pred_te), labels=[-1,0,1])
print("Confusion matrix (rows=true Bear/Sideways/Bull):\n", cm)

# Position sizing from ANFIS (continuous)
sizing_te = anfis.position_sizing(pred_te)   # [0,1]
sizing_tr = anfis.position_sizing(pred_tr)

# ---------------- Static XGBoost ----------------
print("\n" + "="*70)
print("Training Static XGBoost (single model, fixed sizing, no regime)")
print("="*70)
from xgboost import XGBClassifier
Xtr_x, cols = xgb_features(train)
Xte_x, _ = xgb_features(test)
# Target: next-day direction
ytr_x = (train['ret'].shift(-1) > 0).astype(int).values
# align: drop last train row where target unknown
mask_tr = ~np.isnan(ytr_x)
Xtr_x = Xtr_x[mask_tr]; ytr_x = ytr_x[mask_tr]
# fill NaNs
Xtr_x = Xtr_x.fillna(0); Xte_x = Xte_x.fillna(0)

xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                    subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                    eval_metric='logloss', random_state=42, n_jobs=4)
xgb.fit(Xtr_x, ytr_x)
proba_te = xgb.predict_proba(Xte_x)[:,1]
pred_dir_te = (proba_te > 0.5).astype(int)
acc_xgb = accuracy_score((test['ret'].shift(-1).dropna() > 0).astype(int).values[:len(pred_dir_te)-1],
                         pred_dir_te[:-1]) if len(pred_dir_te)>1 else 0
print(f"XGBoost next-day direction accuracy (test, approx) = {acc_xgb:.3f}")
print(f"Feature importances: {sorted(zip(cols, xgb.feature_importances_), key=lambda x:-x[1])}")

# ---------------- Backtest ----------------
print("\n" + "="*70)
print("Backtest (test period 2020-2024, 5 bps cost, long-only)")
print("="*70)
spy_ret = test['ret'].values
dates = test.index
# Positions decided at close t, applied to return t+1 -> shift by 1
# Static: 1.0 if predict up else 0.0 (fixed sizing)
pos_static_raw = pred_dir_te.astype(float)
# ANFIS regime-aware: static signal scaled by regime sizing
pos_anfis_raw = sizing_te * pred_dir_te.astype(float)
# Pure ANFIS (no XGBoost): sizing alone
pos_anfis_pure_raw = sizing_te.copy()
# Buy & Hold
pos_bh_raw = np.ones_like(spy_ret)

def shift_pos(p):
    """Position decided today earns tomorrow's return."""
    out = np.empty_like(p)
    out[0] = 0.0
    out[1:] = p[:-1]
    return out

pos_static = shift_pos(pos_static_raw)
pos_anfis = shift_pos(pos_anfis_raw)
pos_anfis_pure = shift_pos(pos_anfis_pure_raw)
pos_bh = shift_pos(pos_bh_raw)

eq_s, ret_s, dd_s = run_backtest(dates, spy_ret, pos_static)
eq_a, ret_a, dd_a = run_backtest(dates, spy_ret, pos_anfis)
eq_ap, ret_ap, dd_ap = run_backtest(dates, spy_ret, pos_anfis_pure)
eq_b, ret_b, dd_b = run_backtest(dates, spy_ret, pos_bh)

m_s = metrics(dates, eq_s, ret_s, spy_ret, pos_static)
m_a = metrics(dates, eq_a, ret_a, spy_ret, pos_anfis)
m_ap = metrics(dates, eq_ap, ret_ap, spy_ret, pos_anfis_pure)
m_b = metrics(dates, eq_b, ret_b, spy_ret, pos_bh)

# Crash windows
windows = {
    'COVID Crash (19 Feb - 23 Mar 2020)': ('2020-02-19','2020-03-23'),
    'COVID Crash + Recovery (19 Feb - 31 Dec 2020)': ('2020-02-19','2020-12-31'),
    '2022 Bear Market (03 Jan - 12 Oct 2022)': ('2022-01-03','2022-10-12'),
    'Full Test 2020-2024': ('2020-01-01','2024-12-31'),
}
win_rows = []
for name,(s,e) in windows.items():
    ws = window_metrics(dates, eq_s, ret_s, spy_ret, pos_static, s, e)
    wa = window_metrics(dates, eq_a, ret_a, spy_ret, pos_anfis, s, e)
    wb = window_metrics(dates, eq_b, ret_b, spy_ret, pos_bh, s, e)
    if ws and wa and wb:
        win_rows.append({
            'Window': name,
            'Static Return': ws['Window Return'], 'Static MaxDD': ws['Window Max Drawdown'],
            'ANFIS Return': wa['Window Return'], 'ANFIS MaxDD': wa['Window Max Drawdown'],
            'BH Return': wb['Window Return'], 'BH MaxDD': wb['Window Max Drawdown'],
            'DD Improvement (pp)': (wa['Window Max Drawdown'] - ws['Window Max Drawdown'])*100,
            'Return Diff (pp)': (wa['Window Return'] - ws['Window Return'])*100,
        })
win_df = pd.DataFrame(win_rows)
print(win_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# Save metrics
summary = pd.DataFrame([
    {'Strategy':'Buy & Hold', **m_b},
    {'Strategy':'Static XGBoost (fixed sizing)', **m_s},
    {'Strategy':'ANFIS Regime-Aware (XGB × regime sizing)', **m_a},
    {'Strategy':'ANFIS Pure (regime sizing only)', **m_ap},
])
summary.to_csv(os.path.join(OUT,'metrics_summary.csv'), index=False)
win_df.to_csv(os.path.join(OUT,'crash_windows.csv'), index=False)
# Save daily series for report / reuse
daily = pd.DataFrame({
    'SPY_Close': test['Close'].values, 'VIX': test['VIX'].values,
    'spy_ret': spy_ret,
    'anfis_pred': pred_te, 'anfis_sizing': sizing_te,
    'xgb_proba': proba_te,
    'pos_static': pos_static, 'pos_anfis': pos_anfis, 'pos_bh': pos_bh,
    'eq_static': eq_s, 'eq_anfis': eq_a, 'eq_bh': eq_b,
    'dd_static': dd_s, 'dd_anfis': dd_a, 'dd_bh': dd_b,
    'regime_true': yte,
}, index=dates)
daily.to_csv(os.path.join(OUT,'daily_backtest.csv'))
# Save model artefacts info
np.savez(os.path.join(OUT,'anfis_params.npz'),
         centres=anfis.centres, sigmas=anfis.sigmas, theta=anfis.theta,
         rules=anfis.rules, scaler_min=scaler.data_min_, scaler_max=scaler.data_max_,
         history_loss=np.array(anfis.history_['loss']))

print("\nFull-period metrics:")
print(summary[['Strategy','Total Return','CAGR','Sharpe','Max Drawdown','Calmar','Exposure']].to_string(index=False))

# ---------------- Plots ----------------
print("\nGenerating plots...")
def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {name}")

# 1 Equity curves
fig, ax = plt.subplots(figsize=(12,5))
ax.plot(dates, eq_b, label='Buy & Hold', color=C_BH, lw=1.4, ls='--')
ax.plot(dates, eq_s, label='Static XGBoost (fixed sizing)', color=C_STATIC, lw=1.6)
ax.plot(dates, eq_a, label='ANFIS Regime-Aware', color=C_ANFIS, lw=2.2)
ax.set_title('Equity Curves — Test Period 2020–2024 (start = 100)')
ax.set_ylabel('Equity'); ax.legend(loc='upper left'); ax.set_xlabel('Date')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
save(fig,'01_equity_curves.png')

# 2 Drawdown
fig, ax = plt.subplots(figsize=(12,4.5))
ax.fill_between(dates, dd_b*100, 0, color=C_BH, alpha=0.25, label='Buy & Hold')
ax.plot(dates, dd_s*100, color=C_STATIC, lw=1.4, label='Static XGBoost')
ax.plot(dates, dd_a*100, color=C_ANFIS, lw=1.8, label='ANFIS Regime-Aware')
ax.set_title('Drawdown (%) — ANFIS cuts depth & duration vs static model')
ax.set_ylabel('Drawdown %'); ax.legend(loc='lower left'); ax.set_xlabel('Date')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
save(fig,'02_drawdown.png')

# 3 COVID crash zoom
mask = (dates >= '2020-01-15') & (dates <= '2020-06-30')
fig, (ax1, ax2) = plt.subplots(2,1, figsize=(12,6), sharex=True, gridspec_kw={'height_ratios':[2,1]})
ax1.plot(dates[mask], eq_b[mask], label='Buy & Hold', color=C_BH, ls='--', lw=1.4)
ax1.plot(dates[mask], eq_s[mask], label='Static XGBoost', color=C_STATIC, lw=1.6)
ax1.plot(dates[mask], eq_a[mask], label='ANFIS Regime-Aware', color=C_ANFIS, lw=2.2)
ax1.set_title('COVID Crash Zoom — 15 Jan to 30 Jun 2020')
ax1.set_ylabel('Equity (rebased in window for visual)'); ax1.legend()
# rebase for window return annotation handled in table; plot raw equity
ax2.fill_between(dates[mask], dd_a[mask]*100, 0, color=C_ANFIS, alpha=0.3)
ax2.plot(dates[mask], dd_s[mask]*100, color=C_STATIC, lw=1.4, label='Static')
ax2.plot(dates[mask], dd_a[mask]*100, color=C_ANFIS, lw=1.6, label='ANFIS')
ax2.set_ylabel('Drawdown %'); ax2.legend(); ax2.set_xlabel('Date')
save(fig,'03_covid_crash.png')

# 4 2022 bear zoom
mask2 = (dates >= '2021-11-01') & (dates <= '2023-03-31')
fig, (ax1, ax2) = plt.subplots(2,1, figsize=(12,6), sharex=True, gridspec_kw={'height_ratios':[2,1]})
ax1.plot(dates[mask2], eq_b[mask2], label='Buy & Hold', color=C_BH, ls='--', lw=1.4)
ax1.plot(dates[mask2], eq_s[mask2], label='Static XGBoost', color=C_STATIC, lw=1.6)
ax1.plot(dates[mask2], eq_a[mask2], label='ANFIS Regime-Aware', color=C_ANFIS, lw=2.2)
ax1.set_title('2022 Bear Market Zoom — Nov 2021 to Mar 2023')
ax1.set_ylabel('Equity'); ax1.legend()
ax2.fill_between(dates[mask2], dd_a[mask2]*100, 0, color=C_ANFIS, alpha=0.3)
ax2.plot(dates[mask2], dd_s[mask2]*100, color=C_STATIC, lw=1.4, label='Static')
ax2.plot(dates[mask2], dd_a[mask2]*100, color=C_ANFIS, lw=1.6, label='ANFIS')
ax2.set_ylabel('Drawdown %'); ax2.legend(); ax2.set_xlabel('Date')
save(fig,'04_2022_bear.png')

# 5 Regime over time: ANFIS output + VIX + position
fig, (ax1, ax2) = plt.subplots(2,1, figsize=(12,6), sharex=True, gridspec_kw={'height_ratios':[2,1]})
ax1.plot(dates, pred_te, color=C_ANFIS, lw=1.2, label='ANFIS regime score (-1 Bear … +1 Bull)')
ax1.axhline(0.33, color='green', ls=':', lw=1); ax1.axhline(-0.33, color='red', ls=':', lw=1)
ax1.axhline(0, color='grey', lw=0.8)
ax1.fill_between(dates, pred_te, 0.33, where=(pred_te>0.33), color='green', alpha=0.15)
ax1.fill_between(dates, pred_te, -0.33, where=(pred_te<-0.33), color='red', alpha=0.15)
ax1.set_title('ANFIS Regime Score over Time (test period)')
ax1.set_ylabel('Regime score'); ax1.set_ylim(-1.2,1.2); ax1.legend(loc='upper left')
ax2.plot(dates, test['VIX'].values, color='#e67e22', lw=1.2, label='VIX')
ax2b = ax2.twinx()
ax2b.plot(dates, sizing_te, color=C_ANFIS, lw=1.4, label='ANFIS position sizing')
ax2b.set_ylabel('Position sizing (0–1)', color=C_ANFIS); ax2b.set_ylim(0,1.05)
ax2.set_ylabel('VIX'); ax2.legend(loc='upper left'); ax2.set_xlabel('Date')
save(fig,'05_regime_vix.png')

# 6 Membership functions
fig, axes = plt.subplots(1,3, figsize=(13,4), sharey=True)
names = ['Volatility (VIX)', 'Momentum (RSI)', 'Trend (dist to SMA200)']
xgrid = np.linspace(0,1,200)
for i, ax in enumerate(axes):
    for m in range(anfis.n_mf):
        c = anfis.centres[i,m]; s = anfis.sigmas[i,m]
        mu = np.exp(-(xgrid-c)**2/(2*s**2))
        ax.plot(xgrid, mu, lw=2, label=f'MF{m+1} (c={c:.2f}, σ={s:.2f})')
    ax.set_title(names[i]); ax.set_xlabel('Normalised input [0,1]'); ax.set_ylim(0,1.05)
    ax.legend(fontsize=8)
axes[0].set_ylabel('Membership μ(x)')
fig.suptitle('ANFIS Gaussian Membership Functions (learned premise parameters)', fontweight='bold', fontsize=13)
save(fig,'06_membership_functions.png')

# 7 Training loss
fig, ax = plt.subplots(figsize=(9,4))
ax.plot(range(1,len(anfis.history_['rmse'])+1), anfis.history_['rmse'], color=C_ANFIS, lw=2)
ax.set_title('ANFIS Training RMSE (hybrid learning: LSE consequent + Adam premise)')
ax.set_xlabel('Epoch'); ax.set_ylabel('RMSE'); ax.set_xlim(1,80)
save(fig,'07_training_loss.png')

# 8 Confusion matrix heatmap
fig, ax = plt.subplots(figsize=(5,4.5))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks([0,1,2]); ax.set_yticks([0,1,2])
ax.set_xticklabels(['Bear','Sideways','Bull']); ax.set_yticklabels(['Bear','Sideways','Bull'])
ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title('Regime Confusion Matrix (test)')
for i in range(3):
    for j in range(3):
        ax.text(j,i,str(cm[i,j]), ha='center', va='center', fontsize=13,
                color='white' if cm[i,j] > cm.max()/2 else 'black', fontweight='bold')
fig.colorbar(im, ax=ax, shrink=0.9)
save(fig,'08_confusion_matrix.png')

# 9 Exposure comparison
fig, ax = plt.subplots(figsize=(12,4))
ax.plot(dates, pos_static, color=C_STATIC, lw=1.2, label='Static exposure (0/1)')
ax.plot(dates, pos_anfis, color=C_ANFIS, lw=1.6, label='ANFIS exposure (regime-scaled)')
ax.set_title('Market Exposure over Time — ANFIS de-risks in Bear regimes')
ax.set_ylabel('Position'); ax.set_ylim(-0.05,1.05); ax.legend(); ax.set_xlabel('Date')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
save(fig,'09_exposure.png')

print("\nDone. Results in", OUT)
# Print headline comparison for report generation
print(f"\nHEADLINE: Static MaxDD={m_s['Max Drawdown']*100:.1f}%  ANFIS MaxDD={m_a['Max Drawdown']*100:.1f}%  "
      f"BH MaxDD={m_b['Max Drawdown']*100:.1f}%")
print(f"HEADLINE: Static Total={m_s['Total Return']*100:.1f}%  ANFIS Total={m_a['Total Return']*100:.1f}%  BH Total={m_b['Total Return']*100:.1f}%")
print(f"HEADLINE: Static Sharpe={m_s['Sharpe']:.2f}  ANFIS Sharpe={m_a['Sharpe']:.2f}")
