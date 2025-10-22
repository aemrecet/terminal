
import streamlit as st, pandas as pd, numpy as np
from pathlib import Path
import plotly.graph_objects as go

from data_fetcher import (
    fetch_history, fetch_company_news,
    get_bist_all, get_nasdaq_100, get_sp500, get_top_crypto
)
from model_trainer import make_features, train_symbol, load_ensemble, predict_proba_ensemble

st.set_page_config(layout="centered", page_title="Mini‑Terminal Mobile PLUS v2", page_icon="📈")

css_path = Path("assets/mobile.css")
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.markdown("<h1>📱 Mini‑Terminal • Mobile PLUS v2</h1>", unsafe_allow_html=True)
section = st.selectbox("Bölüm", ["Grafik","Tahmin","Haber","Alarmlar"], index=0)

def tv_widget(symbol: str, height=520):
    html = f'''
    <div class="tradingview-widget-container">
      <div id="tradingview_chart"></div>
      <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
      <script type="text/javascript">
        new TradingView.widget({{
          "width": "100%",
          "height": {int(height)},
          "symbol": "{symbol}",
          "interval": "D",
          "timezone": "Etc/UTC",
          "theme": "dark",
          "style": "1",
          "locale": "en",
          "allow_symbol_change": true,
          "container_id": "tradingview_chart"
        }});
      </script>
    </div>
    '''
    st.components.v1.html(html, height=height+20, scrolling=False)

def tv_map(market, display_symbol):
    if market=="BIST":
        s = display_symbol.upper()
        if s.startswith("BIST:"): return s
        if s.endswith(".IS"): s = s[:-3]
        return f"BIST:{s}"
    elif market=="NASDAQ100":
        return f"NASDAQ:{display_symbol.upper()}"
    elif market=="SP500":
        return f"NYSE:{display_symbol.upper()}"
    elif market=="CRYPTO":
        base = display_symbol.upper()
        if not base.endswith("USDT"): base += "USDT"
        return f"BINANCE:{base}"
    return display_symbol

def yahoo_map(market, display_symbol):
    if market=="BIST":
        s = display_symbol.upper()
        if s.startswith("BIST:"): s = s.split("BIST:")[1]
        return f"{s}.IS"
    elif market in ("NASDAQ100","SP500"):
        return display_symbol.upper()
    elif market=="CRYPTO":
        base = display_symbol.upper().replace("USDT","")
        return f"{base}-USD"
    return display_symbol

def yahoo_chart(yahoo_symbol: str, start="2018-01-01"):
    df = fetch_history(yahoo_symbol, start=start)
    if df is None or df.empty:
        return None
    fig = go.Figure(data=[go.Candlestick(
        x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close']
    )])
    fig.update_layout(margin=dict(l=0,r=0,t=10,b=0), height=520)
    return fig

def ensure_universe(name):
    key = f"{name}_df"
    if key in st.session_state and not st.session_state[key].empty:
        return st.session_state[key]
    if name=="bist":
        st.session_state[key] = get_bist_all()
    elif name=="ndx":
        st.session_state[key] = get_nasdaq_100()
    elif name=="spx":
        st.session_state[key] = get_sp500()
    elif name=="cg":
        st.session_state[key] = get_top_crypto(limit=500)
    else:
        st.session_state[key] = pd.DataFrame()
    return st.session_state[key]

def sector_filter_ui(df, default_label="Tümü"):
    if "sector" in df.columns:
        sectors = [default_label] + sorted([s for s in df["sector"].dropna().astype(str).unique() if s])
        sec = st.selectbox("Sektör", sectors, index=0)
        if sec != default_label:
            df = df[df["sector"].astype(str)==sec]
    return df

# ---------- Grafik ----------
if section=="Grafik":
    market = st.radio("Piyasa", ["BIST","NASDAQ100","SP500","CRYPTO"], horizontal=True)
    engine = st.selectbox("Motor", ["Yerel (Yahoo)","TradingView"], index=0)

    if market=="BIST":
        df = ensure_universe("bist")
    elif market=="NASDAQ100":
        df = ensure_universe("ndx")
    elif market=="SP500":
        df = ensure_universe("spx")
    else:
        df = ensure_universe("cg")

    if df is None or df.empty:
        st.error("Liste alınamadı.")
    else:
        df = sector_filter_ui(df)
        sym = st.selectbox("Sembol", sorted(df["symbol"].astype(str).unique()))
        tvs = tv_map(market, sym)
        ysym = yahoo_map(market, sym)

        if market=="BIST":
            engine = st.selectbox("Motor", ["Yerel (Yahoo)","TradingView"], index=0)

        if engine=="TradingView":
            tv_widget(tvs)
            if market=="BIST":
                st.info("TradingView BIST hisselerinde lisans kısıtı gösterebilir. Görünmüyorsa 'Yerel (Yahoo)' seç.")
        else:
            fig = yahoo_chart(ysym, start="2018-01-01")
            if fig is None:
                st.error("Yahoo Finance verisi alınamadı.")
            else:
                st.plotly_chart(fig, use_container_width=True)

# ---------- Tahmin ----------
elif section=="Tahmin":
    market = st.radio("Piyasa", ["BIST","NASDAQ100","SP500","CRYPTO"], horizontal=True)
    if market=="BIST":
        df = ensure_universe("bist")
    elif market=="NASDAQ100":
        df = ensure_universe("ndx")
    elif market=="SP500":
        df = ensure_universe("spx")
    else:
        df = ensure_universe("cg")

    if df is None or df.empty:
        st.error("Liste alınamadı.")
    else:
        df = sector_filter_ui(df)
        sym = st.selectbox("Sembol", sorted(df["symbol"].astype(str).unique()))
        ysym = yahoo_map(market, sym)
        data = fetch_history(ysym, start="2018-01-01")
        c1, c2 = st.columns([2,1])
        with c2:
            if st.button("Eğit"):
                try:
                    path = train_symbol(ysym, data)
                    st.success(f"Model: {path}")
                except Exception as e:
                    st.error(f"Eğitim hatası: {e}")
        models = load_ensemble()
        if data is None or data.empty:
            st.error("Veri alınamadı.")
        else:
            feat = make_features(data).dropna()
            if feat.empty:
                st.warning("Özellik üretilemedi.")
            else:
                X = feat[["ret","ma5","ma20","vol21","rsi14","macd","macd_sig"]].iloc[-1:]
                if not models:
                    st.info("Önce 'Eğit' butonuna bas.")
                else:
                    p = predict_proba_ensemble(models, X)
                    label = "YUKARI" if (p is not None and p >= 0.5) else "AŞAĞI"
                    st.markdown(f"<div class='card big-metric'><b>Tahmin:</b> {label} &nbsp;•&nbsp; Güven: {p:.2f if p is not None else 0}</div>", unsafe_allow_html=True)

# ---------- Haber ----------
elif section=="Haber":
    st.write("Finnhub anahtarı eklediysen manşetler.")
    src = st.radio("Kaynak", ["BIST/NASDAQ/SP500","Serbest"], horizontal=True, index=0)
    if src == "Serbest":
        sym_news = st.text_input("Sembol", value="AAPL")
    else:
        market = st.radio("Piyasa", ["BIST","NASDAQ100","SP500"], horizontal=True)
        if market=="BIST":
            df = ensure_universe("bist")
            sym = st.selectbox("BIST Sembol", sorted(df["symbol"].astype(str).unique()))
            sym_news = sym.replace("BIST:","") + ".IS"
        elif market=="NASDAQ100":
            df = ensure_universe("ndx")
            sym = st.selectbox("NASDAQ100 Sembol", sorted(df["symbol"].astype(str).unique()))
            sym_news = sym
        else:
            df = ensure_universe("spx")
            sym = st.selectbox("SP500 Sembol", sorted(df["symbol"].astype(str).unique()))
            sym_news = sym

    df_news = fetch_company_news(sym_news, days=3)
    if df_news is None or df_news.empty:
        st.info("Haber bulunamadı ya da API anahtarı yok.")
    else:
        cols = [c for c in ["datetime","headline","source","url"] if c in df_news.columns]
        st.dataframe(df_news[cols])

# ---------- Alarmlar ----------
else:
    st.write("Sinyal kur → 'Şimdi Kontrol Et' ile tetikle (otomatik yenileme yok).")
    market = st.radio("Piyasa", ["BIST","NASDAQ100","SP500","CRYPTO"], horizontal=True)
    if market=="BIST":
        df = ensure_universe("bist")
    elif market=="NASDAQ100":
        df = ensure_universe("ndx")
    elif market=="SP500":
        df = ensure_universe("spx")
    else:
        df = ensure_universe("cg")

    if df is None or df.empty:
        st.error("Liste alınamadı.")
    else:
        df = sector_filter_ui(df)
        sym = st.selectbox("Sembol", sorted(df["symbol"].astype(str).unique()))
        ysym = yahoo_map(market, sym)

        st.markdown("**Koşullar**")
        c1, c2 = st.columns(2)
        with c1:
            use_ma = st.checkbox("Fiyat > MA20", value=True)
            use_rsi = st.checkbox("RSI aralığı", value=False)
            rsi_low = st.number_input("RSI alt", 0, 100, 30, 1)
            rsi_high = st.number_input("RSI üst", 0, 100, 70, 1)
        with c2:
            use_chg = st.checkbox("Günlük değişim %", value=False)
            chg_up = st.number_input("≥", -50.0, 50.0, 3.0, 0.5)
            chg_dn = st.number_input("≤", -50.0, 50.0, -3.0, 0.5)

        if st.button("Şimdi Kontrol Et"):
            data = fetch_history(ysym, start="2018-01-01")
            if data is None or data.empty:
                st.error("Veri alınamadı.")
            else:
                close = float(data["Close"].iloc[-1])
                ma20 = float(data["Close"].rolling(20).mean().iloc[-1])
                ret1 = float(data["Close"].pct_change().iloc[-1] * 100.0)
                from ta_utils import rsi as rsi_func
                r = rsi_func(data["Close"], 14).iloc[-1]
                ok, notes = True, []
                if use_ma:
                    cond = close > ma20; ok = ok and cond
                    notes.append(f"Fiyat({close:.2f}) > MA20({ma20:.2f}) = {'OK' if cond else 'HAYIR'}")
                if use_rsi:
                    cond = (r >= rsi_low) and (r <= rsi_high); ok = ok and cond
                    notes.append(f"RSI({r:.1f}) ∈ [{rsi_low},{rsi_high}] = {'OK' if cond else 'HAYIR'}")
                if use_chg:
                    cond = (ret1 >= chg_up) or (ret1 <= chg_dn); ok = ok and cond
                    notes.append(f"Günlük değişim {ret1:.2f}% şartı = {'OK' if cond else 'HAYIR'}")
                st.markdown(f"<div class='card'><b>Alarm sonucu:</b> {'✅ ŞARTLAR SAĞLANDI' if ok else '❌ HENÜZ DEĞİL'}</div>", unsafe_allow_html=True)
                st.write("Detay:", " · ".join(notes))
