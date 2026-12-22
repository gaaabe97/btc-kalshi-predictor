import math
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="BTC 15-Minute Predictor", page_icon="₿", layout="wide")

BINANCE_BASES = ["https://data-api.binance.vision", "https://api.binance.com"]
KALSHI_BASE = "https://external-api.kalshi.com/trade-api/v2"
SYMBOL = "BTCUSDT"
FEATURES = ["ret_1", "ret_3", "ret_5", "ret_15", "rsi_14", "ema_spread", "volatility_15", "volume_ratio"]

st.title("₿ BTC 15-Minute Prediction Dashboard")
st.caption("Research / paper-trading tool • BTC only • No orders are placed")

with st.sidebar:
    st.header("Settings")
    st.caption("The live panel refreshes approximately every 15 seconds. Data/API availability may vary by region.")
    st.divider()
    st.subheader("Kalshi market lookup")
    market_search = st.text_input("Search open markets", value="Bitcoin 15 minute")
    manual_ticker = st.text_input("Or enter exact Kalshi market ticker", value="")
    st.caption("Always inspect the market's own settlement rules and reference price before interpreting a signal.")
    if st.button("Clear cached data"):
        st.cache_data.clear()
        st.rerun()


def get_json(url, params=None, timeout=10):
    r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": "BTC-15m-Research-Dashboard/1.0"})
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_klines(limit=5000):
    last_error = None
    for base in BINANCE_BASES:
        try:
            # Pull up to five days of 1-minute candles in 1,000-row pages.
            # This is more useful for model fitting than training on only the latest 16 hours.
            all_rows = []
            start_ms = int(time.time() * 1000) - limit * 60_000
            remaining = limit
            while remaining > 0:
                batch_size = min(1000, remaining)
                raw = get_json(base + "/api/v3/klines", {
                    "symbol": SYMBOL, "interval": "1m", "limit": batch_size,
                    "startTime": start_ms
                })
                if not raw:
                    break
                all_rows.extend(raw)
                start_ms = int(raw[-1][0]) + 60_000
                remaining -= len(raw)
                if len(raw) < batch_size:
                    break
            if not all_rows:
                raise RuntimeError("Binance returned no candle data")
            # Remove any duplicate bars and retain the newest requested number.
            deduped = {int(row[0]): row for row in all_rows}
            raw = [deduped[k] for k in sorted(deduped)][-limit:]
            df = pd.DataFrame(raw, columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"])
            for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
            return df
        except Exception as e:
            last_error = e
    raise RuntimeError(f"Could not retrieve Binance candles: {last_error}")


@st.cache_data(ttl=8, show_spinner=False)
def fetch_btc_price():
    last_error = None
    for base in BINANCE_BASES:
        try:
            data = get_json(base + "/api/v3/ticker/price", {"symbol": SYMBOL})
            return float(data["price"])
        except Exception as e:
            last_error = e
    raise RuntimeError(f"Could not retrieve BTC spot price: {last_error}")


@st.cache_data(ttl=25, show_spinner=False)
def fetch_kalshi_open_markets():
    data = get_json(KALSHI_BASE + "/markets", {"status": "open", "limit": 1000})
    return data.get("markets", [])


@st.cache_data(ttl=8, show_spinner=False)
def fetch_kalshi_market(ticker):
    return get_json(KALSHI_BASE + f"/markets/{ticker}").get("market", {})


@st.cache_data(ttl=8, show_spinner=False)
def fetch_kalshi_orderbook(ticker):
    return get_json(KALSHI_BASE + f"/markets/{ticker}/orderbook", {"depth": 10}).get("orderbook", {})


def make_features(df):
    x = df.copy()
    close = x["close"]
    x["ret_1"] = close.pct_change(1)
    x["ret_3"] = close.pct_change(3)
    x["ret_5"] = close.pct_change(5)
    x["ret_15"] = close.pct_change(15)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi_14"] = 100 - (100 / (1 + rs))
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    x["ema_spread"] = (ema9 - ema21) / close
    x["volatility_15"] = x["ret_1"].rolling(15).std()
    vol_avg = x["volume"].rolling(30).mean()
    x["volume_ratio"] = x["volume"] / vol_avg.replace(0, np.nan)
    return x.replace([np.inf, -np.inf], np.nan)


def fit_predict(df):
    feat = make_features(df)
    # Target: whether the close 15 one-minute bars later is above this bar's close.
    future_close = feat["close"].shift(-15)
    feat["target"] = np.where(future_close.notna(), (future_close > feat["close"]).astype(float), np.nan)
    train = feat.dropna(subset=FEATURES + ["target"]).copy()
    live = feat.dropna(subset=FEATURES).iloc[[-1]].copy()
    if len(train) < 180 or live.empty:
        raise RuntimeError("Not enough clean candles to train the model yet. Try again shortly.")
    X = train[FEATURES].astype(float)
    y = train["target"].astype(int)
    if y.nunique() < 2:
        raise RuntimeError("Recent data contains only one outcome class; a reliable model cannot be fit.")

    # Chronological holdout to avoid reporting training-set accuracy as performance.
    split = max(100, int(len(train) * 0.8))
    split = min(split, len(train) - 30)
    # Purge the 15 bars immediately before the holdout boundary because their forward labels overlap it.
    eval_model = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    eval_model.fit(X.iloc[:max(1, split - 15)], y.iloc[:max(1, split - 15)])
    holdout_prob = eval_model.predict_proba(X.iloc[split:])[:, 1]
    holdout_pred = (holdout_prob >= 0.5).astype(int)
    accuracy = accuracy_score(y.iloc[split:], holdout_pred)
    brier = brier_score_loss(y.iloc[split:], holdout_prob)

    model = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    model.fit(X, y)
    model_prob = float(model.predict_proba(live[FEATURES].astype(float))[:, 1][0])
    return feat, live.iloc[0], model_prob, accuracy, brier, len(train)


def clamp01(v):
    return float(max(0.01, min(0.99, v)))


def agent_signals(row, model_prob):
    # These are transparent, rule-based signal agents, not independent AI models.
    rsi = float(row["rsi_14"])
    ema = float(row["ema_spread"])
    technical = clamp01(0.5 + np.tanh(ema * 1200 + (50 - rsi) / 70) * 0.22)

    mom_raw = (float(row["ret_1"]) * 0.2 + float(row["ret_3"]) * 0.3 + float(row["ret_5"]) * 0.5)
    momentum = clamp01(0.5 + np.tanh(mom_raw * 180) * 0.30)

    vol_ratio = float(row["volume_ratio"])
    vol_direction = np.sign(float(row["ret_5"]))
    volume = clamp01(0.5 + np.tanh((vol_ratio - 1) * vol_direction * 0.55) * 0.22)

    # Logistic regression trained on prior 15-minute forward outcomes.
    statistical = clamp01(model_prob)
    combined = clamp01(0.55 * statistical + 0.20 * technical + 0.15 * momentum + 0.10 * volume)
    return {
        "Technical agent": technical,
        "Momentum agent": momentum,
        "Volume agent": volume,
        "Statistical agent": statistical,
    }, combined


def money_price(market, key_dollars, key_cents):
    val = market.get(key_dollars)
    if val is not None:
        try:
            return float(val) * 100
        except Exception:
            pass
    val = market.get(key_cents)
    try:
        return float(val) if val is not None else None
    except Exception:
        return None


def fmt_cents(v):
    return "—" if v is None else f"{v:.1f}¢"


@st.fragment(run_every=15)
def live_dashboard():
    try:
        candles = fetch_klines()
        spot = fetch_btc_price()
        feat, latest, model_prob, accuracy, brier, n_train = fit_predict(candles)
        agents, probability = agent_signals(latest, model_prob)
        last_candle_time = candles.iloc[-1]["close_time"]
        age = (datetime.now(timezone.utc) - candles.iloc[-1]["open_time"].to_pydatetime()).total_seconds()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("BTC spot (Binance)", f"${spot:,.2f}")
        c2.metric("15-minute UP probability", f"{probability*100:.1f}%")
        c3.metric("15-minute DOWN probability", f"{(1-probability)*100:.1f}%")
        c4.metric("Latest candle age", f"{max(0, age):.0f}s")

        if age > 120:
            st.warning("Market data looks stale. Do not rely on this signal until the feed recovers.")

        if probability >= 0.55:
            direction, color, strength = "UP", "🟢", "Bullish"
        elif probability <= 0.45:
            direction, color, strength = "DOWN", "🔴", "Bearish"
        else:
            direction, color, strength = "NEUTRAL", "🟡", "No clear edge"

        left, right = st.columns([1.05, 1])
        with left:
            st.subheader("Model forecast")
            st.markdown(f"# {color} {direction}")
            st.progress(probability)
            st.caption(f"Estimated probability that BTC is higher in 15 minutes than at the latest observation. Signal: {strength}.")
            st.info("This is a directional forecast from the current BTC price. It is not automatically the probability of YES on a Kalshi contract with a different strike or settlement reference.")
        with right:
            st.subheader("Agent readings")
            for name, p in agents.items():
                st.write(f"**{name}** — {p*100:.1f}% UP")
                st.progress(p)
            agreement = sum(1 for p in agents.values() if (p >= 0.5) == (probability >= 0.5))
            st.caption(f"{agreement} of 4 agents agree with the statistical model's direction.")

        st.subheader("Recent BTC price")
        chart = candles.tail(120).set_index("open_time")[["close"]].rename(columns={"close": "BTC / USDT"})
        st.line_chart(chart, height=230)

        st.subheader("Model validation (chronological holdout)")
        m1, m2, m3 = st.columns(3)
        m1.metric("Holdout directional accuracy", f"{accuracy*100:.1f}%")
        m2.metric("Holdout Brier score", f"{brier:.3f}")
        m3.metric("Training examples", f"{n_train:,}")
        st.caption("Accuracy and Brier score are calculated on a recent time-ordered holdout. They are not proof of future profitability; this small rolling sample can change significantly.")

        st.subheader("Latest indicators")
        i1, i2, i3, i4 = st.columns(4)
        i1.metric("RSI (14)", f"{latest['rsi_14']:.1f}")
        i2.metric("EMA 9 / 21 spread", f"{latest['ema_spread']*100:.3f}%")
        i3.metric("5-min return", f"{latest['ret_5']*100:.3f}%")
        i4.metric("Volume vs 30-min avg", f"{latest['volume_ratio']:.2f}x")

        # Kalshi market display: optional market lookup; never submit an order.
        ticker = st.session_state.get("selected_kalshi_ticker", "").strip()
        if ticker:
            st.subheader("Kalshi contract reference")
            try:
                market = fetch_kalshi_market(ticker)
                title = market.get("title") or market.get("subtitle") or ticker
                st.write(f"**{title}** (`{ticker}`)")
                rules = market.get("rules_primary") or market.get("rules") or "No settlement rules were returned by the API. Open the market on Kalshi and verify its rules."
                with st.expander("Settlement rules / market details", expanded=True):
                    st.write(rules)
                yes_bid = money_price(market, "yes_bid_dollars", "yes_bid")
                yes_ask = money_price(market, "yes_ask_dollars", "yes_ask")
                no_bid = money_price(market, "no_bid_dollars", "no_bid")
                k1, k2, k3 = st.columns(3)
                k1.metric("YES bid", fmt_cents(yes_bid))
                k2.metric("YES ask", fmt_cents(yes_ask))
                k3.metric("NO bid", fmt_cents(no_bid))
                st.warning("Compare the contract's exact strike, expiry, and settlement index with the model's target before interpreting UP probability. This dashboard deliberately does not label a Kalshi YES/NO trade or calculate an edge from a mismatched contract.")
            except Exception as e:
                st.error(f"Could not load Kalshi market {ticker}: {e}")

        st.caption(f"Last dashboard calculation: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} local time • Source: Binance BTCUSDT 1-minute candles and spot ticker.")
    except Exception as e:
        st.error(str(e))
        st.info("Check your internet connection and try Clear cached data. Binance market data may be unavailable from some networks or regions.")


# Search for matching open Kalshi markets. Public endpoint; no credentials required.
try:
    markets = fetch_kalshi_open_markets()
    terms = [t.lower() for t in market_search.split() if t.strip()]
    matches = []
    for m in markets:
        blob = " ".join(str(m.get(k, "")) for k in ["ticker", "title", "subtitle", "event_ticker"]).lower()
        if terms and all(t in blob for t in terms):
            matches.append(m)
    matches = matches[:50]
    if matches:
        options = {f"{m.get('title') or m.get('subtitle') or m.get('ticker')} — {m.get('ticker')}": m.get("ticker") for m in matches}
        chosen = st.sidebar.selectbox("Matching open Kalshi markets", list(options.keys()))
        if st.sidebar.button("Use selected Kalshi market"):
            st.session_state["selected_kalshi_ticker"] = options[chosen]
            st.rerun()
    else:
        st.sidebar.caption("No open markets matched all search words. Try 'Bitcoin' or enter an exact ticker.")
except Exception as e:
    st.sidebar.caption(f"Kalshi market search unavailable: {e}")

if manual_ticker.strip():
    if st.sidebar.button("Load entered ticker"):
        st.session_state["selected_kalshi_ticker"] = manual_ticker.strip()
        st.rerun()

live_dashboard()

st.divider()
st.caption("Educational software only. No Kalshi account connection, private keys, order placement, or financial advice. The model may be wrong; verify contract rules and test with paper records before risking money.")
