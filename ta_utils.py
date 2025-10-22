
import pandas as pd, numpy as np
def rsi(series: pd.Series, period: int = 14):
    delta = series.diff()
    up, down = delta.clip(lower=0), -delta.clip(upper=0)
    ma_up = up.ewm(com=period-1, adjust=False).mean()
    ma_down = down.ewm(com=period-1, adjust=False).mean()
    rs = ma_up / (ma_down + 1e-12)
    return 100 - (100/(1+rs))
def macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_val = ema_fast - ema_slow
    signal_line = macd_val.ewm(span=signal, adjust=False).mean()
    return macd_val, signal_line, macd_val - signal_line
def add_ta(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ret"] = out["Close"].pct_change()
    out["ma5"] = out["Close"].rolling(5).mean()
    out["ma20"] = out["Close"].rolling(20).mean()
    out["vol21"] = out["ret"].rolling(21).std()
    out["rsi14"] = rsi(out["Close"], 14)
    m, s, h = macd(out["Close"])
    out["macd"] = m; out["macd_sig"] = s; out["macd_hist"] = h
    return out
