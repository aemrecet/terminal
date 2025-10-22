
import os, requests, pandas as pd, yfinance as yf
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()
FH_KEY = os.getenv("FINNHUB_API_KEY")

def _yf_symbol(sym: str) -> str:
    s = (sym or "").strip().upper()
    if s.startswith("BIST:"): s = s.split("BIST:")[1] + ".IS"
    return s

def fetch_history(symbol, start='2018-01-01', end=None, interval='1d'):
    ys = _yf_symbol(symbol)
    try:
        df = yf.download(ys, start=start, end=end, interval=interval, progress=False, threads=False, auto_adjust=False)
        if df is not None and not df.empty:
            df.index = pd.to_datetime(df.index)
            return df.rename(columns={'Adj Close':'AdjClose'})
    except Exception:
        pass
    return pd.DataFrame()

def fetch_company_news(symbol, days=3):
    if not FH_KEY: return pd.DataFrame()
    from finnhub import Client
    client = Client(api_key=FH_KEY)
    to_date = datetime.utcnow().date()
    from_date = to_date - pd.Timedelta(days=days)
    s = symbol.upper()
    if s.endswith(".IS"): s = f"BIST:{s[:-3]}"
    try:
        news = client.company_news(s, _from=from_date.strftime('%Y-%m-%d'), to=to_date.strftime('%Y-%m-%d'))
        df = pd.DataFrame(news)
        if not df.empty and 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'], unit='s', utc=True)
        return df
    except Exception:
        return pd.DataFrame()

def get_bist_all():
    if not FH_KEY:
        return pd.DataFrame([
            {"symbol":"BIST:THYAO","name":"Turkish Airlines","sector":"BIST"},
            {"symbol":"BIST:GARAN","name":"Garanti BBVA","sector":"BIST"},
            {"symbol":"BIST:AKBNK","name":"Akbank","sector":"BIST"},
            {"symbol":"BIST:ASELS","name":"Aselsan","sector":"BIST"},
            {"symbol":"BIST:BIMAS","name":"BIM","sector":"BIST"},
            {"symbol":"BIST:KCHOL","name":"Koç Holding","sector":"BIST"},
            {"symbol":"BIST:EREGL","name":"Ereğli Demir Çelik","sector":"BIST"},
            {"symbol":"BIST:TCELL","name":"Turkcell","sector":"BIST"},
            {"symbol":"BIST:TUPRS","name":"Tüpraş","sector":"BIST"},
            {"symbol":"BIST:SISE","name":"Şişecam","sector":"BIST"},
        ])
    try:
        from finnhub import Client
        c = Client(api_key=FH_KEY)
        data = c.stock_symbols('BIST')
        rows = []
        for d in data:
            sym = (d.get('symbol') or '').strip()
            name = (d.get('description') or '').strip()
            typ = (d.get('type') or '').lower()
            if typ in ("common stock","equity","") and sym:
                rows.append({"symbol": f"BIST:{sym.replace('.IS','')}", "name": name, "sector":"BIST"})
        return pd.DataFrame(rows).drop_duplicates("symbol")
    except Exception:
        return pd.DataFrame()

def get_nasdaq_100():
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    try:
        tables = pd.read_html(url)
        for t in tables:
            if "Ticker" in t.columns or "Ticker symbol" in t.columns or "Symbol" in t.columns:
                cands = [c for c in t.columns if "Ticker" in c or "Symbol" in c]
                sym_col = cands[0]
                name_cols = [c for c in t.columns if "Company" in c or "Name" in c or "Security" in c]
                sect_cols = [c for c in t.columns if "GICS" in c and "Sector" in c]
                name_col = name_cols[0] if name_cols else sym_col
                df = t[[sym_col, name_col]].copy()
                df.columns = ["symbol","name"]
                df["symbol"] = df["symbol"].astype(str).str.upper()
                if sect_cols:
                    df["sector"] = t[sect_cols[0]].astype(str)
                else:
                    df["sector"] = "NDX"
                return df.dropna()
    except Exception:
        pass
    return pd.DataFrame()

def get_sp500():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        tables = pd.read_html(url)
        df = tables[0].copy()
        sym_col = [c for c in df.columns if "Symbol" in c][0]
        name_col = [c for c in df.columns if "Security" in c or "Company" in c][0]
        sect_col = [c for c in df.columns if "GICS" in c and "Sector" in c][0]
        out = df[[sym_col, name_col, sect_col]].copy()
        out.columns = ["symbol","name","sector"]
        out["symbol"] = out["symbol"].astype(str).str.upper()
        return out.dropna()
    except Exception:
        return pd.DataFrame()

def get_top_crypto(limit=500, vs="usd"):
    out, page = [], 1
    while len(out) < limit and page <= 5:
        url = f"https://api.coingecko.com/api/v3/coins/markets?vs_currency={vs}&order=market_cap_desc&per_page=250&page={page}&sparkline=false"
        try:
            j = requests.get(url, timeout=20, headers={"User-Agent":"mini-terminal/1.0"}).json()
            if isinstance(j, list):
                out.extend(j)
            else: break
        except Exception:
            break
        page += 1
    if not out: return pd.DataFrame()
    df = pd.DataFrame(out)[["id","symbol","name","current_price","market_cap","price_change_percentage_24h"]]
    df["symbol"] = df["symbol"].astype(str).str.upper()
    return df.head(limit)
