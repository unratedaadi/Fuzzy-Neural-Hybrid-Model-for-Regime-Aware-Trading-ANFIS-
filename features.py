"""Feature engineering for SPY + VIX."""
import numpy as np
import pandas as pd

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """df must have columns: Close, High, Low, Open, Volume, VIX"""
    d = df.copy()
    close = d['Close']
    # Returns
    d['ret'] = close.pct_change()
    d['ret_5d'] = close.pct_change(5)
    d['ret_20d'] = close.pct_change(20)
    # Trend
    d['SMA50'] = close.rolling(50).mean()
    d['SMA200'] = close.rolling(200).mean()
    d['trend_dist'] = (close - d['SMA200']) / d['SMA200']          # distance from long trend
    d['sma_ratio'] = d['SMA50'] / d['SMA200']
    # Momentum: RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rs = gain / loss
    d['RSI'] = 100 - (100 / (1 + rs))
    d['RSI'] = d['RSI'].fillna(50)
    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    d['MACD'] = ema12 - ema26
    d['MACD_signal'] = d['MACD'].ewm(span=9, adjust=False).mean()
    d['MACD_hist'] = d['MACD'] - d['MACD_signal']
    # Volatility: ATR(14) + realised vol + VIX
    high, low = d['High'], d['Low']
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    d['ATR14'] = tr.rolling(14).mean()
    d['ATR_ratio'] = d['ATR14'] / close
    d['realized_vol20'] = d['ret'].rolling(20).std() * np.sqrt(252)
    d['VIX'] = d['VIX']
    d['VIX_chg5'] = d['VIX'].pct_change(5)
    # Lags for XGBoost
    for lag in [1, 2, 3, 5]:
        d[f'ret_lag{lag}'] = d['ret'].shift(lag)
    d['vol_ratio'] = d['Volume'] / d['Volume'].rolling(20).mean()
    return d

def regime_target(d: pd.DataFrame, fwd_days: int = 20, thresh: float = 0.02):
    """
    Supervised regime label from forward return + trend (used ONLY for training ANFIS).
    +1 Bull: strong forward gain & above long trend
    -1 Bear: strong forward loss & below long trend
     0 Sideways: otherwise
    """
    fwd = d['Close'].shift(-fwd_days) / d['Close'] - 1
    y = np.zeros(len(d))
    bull = (fwd > thresh) & (d['trend_dist'] > 0)
    bear = (fwd < -thresh) & (d['trend_dist'] < 0)
    y[bull.fillna(False).values] = 1.0
    y[bear.fillna(False).values] = -1.0
    return y, fwd

def anfis_inputs(d: pd.DataFrame):
    """
    The 3 interpretable ANFIS inputs (raw, unscaled):
      1. Volatility  -> VIX level
      2. Momentum    -> RSI(14)
      3. Trend       -> (Close - SMA200)/SMA200
    """
    X = np.column_stack([
        d['VIX'].values,
        d['RSI'].values,
        d['trend_dist'].values,
    ])
    return X

def xgb_features(d: pd.DataFrame):
    cols = ['RSI', 'MACD_hist', 'trend_dist', 'sma_ratio', 'ATR_ratio',
            'realized_vol20', 'VIX', 'VIX_chg5', 'ret_lag1', 'ret_lag2',
            'ret_lag3', 'ret_lag5', 'ret_5d', 'vol_ratio']
    return d[cols], cols
