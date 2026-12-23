import math
import re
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

st.set_page_config(page_title="BTC 15-Minute Kalshi Predictor", page_icon="₿", layout="wide")

BINANCE_BASES = ["https://data-api.binance.vision", "https://api.binance.com"]
KALSHI_BASE = "https://external-api.kalshi.com/trade-api/v2"
KALSHI_SERIES = "KXBTC15M"
SYMBOL = "BTCUSDT"
FEATURES = ["ret_1", "ret_3", "ret_5", "ret_15", "rsi_14", "ema_spread", "volatility_15", "volume_ratio"]

st.title("₿ BTC 15-Minute Prediction Dashboard")
st.caption("Research / paper-trading tool • BTC only • Automatic Kalshi market discovery • No orders are placed")


def get_json(url, params=None, timeout=12):
    response = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": "BTC-15m-Research-Dashboard/2.0"})
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_klines(limit=5000):
    last_error = None
    for base in BINANCE_BASES:
        try:
            all_rows = []
            start_ms = int(time.time() * 1000) - limit * 60_000
            remaining = limit
            while remaining > 0:
                batch_size = min(1000, remaining)
                raw = get_json(base + "/api/v3/klines", {
                    "symbol": SYMBOL, "interval": "1m", "limit": batch_size, "startTime": start_ms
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
            deduped = {int(row[0]): row for row in all_rows}
            raw = [deduped[k] for k in sorted(deduped)][-limit:]
            df = pd.DataFrame(raw, columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"])
            for col in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
            return df
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Could not retrieve Binance candles: {last_error}")


@st.cache_data(ttl=8, show_spinner=False)
def fetch_btc_price():
    last_error = None
    for base in BINANCE_BASES:
        try:
            data = get_json(base + "/api/v3/ticker/price", {"symbol": SYMBOL})
            return float(data["price"])
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Could not retrieve BTC spot price: {last_error}")


@st.cache_data(ttl=15, show_spinner=False)
def fetch_kalshi_btc15m_markets():
    """Discover open markets from Kalshi's BTC 15-minute series, without API credentials."""
    data = get_json(KALSHI_BASE + "/markets", {"series_ticker": KALSHI_SERIES, "status": "open", "limit": 1000})
    return data.get("markets", [])


@st.cache_data(ttl=8, show_spinner=False)
def fetch_kalshi_market(ticker):
    data = get_json(KALSHI_BASE + f"/markets/{ticker}")
    return data.get("market", {})


@st.cache_data(ttl=8, show_spinner=False)
def fetch_kalshi_orderbook(ticker):
    data = get_json(KALSHI_BASE + f"/markets/{ticker}/orderbook", {"depth": 10})
    return data.get("orderbook_fp") or data.get("orderbook") or {}


def parse_time(value):
    if not value:
        return None
    try:
        dt = pd.Timestamp(value)
        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")
        return dt.to_pydatetime().astimezone(timezone.utc)
    except Exception:
        return None


def market_expiry(market):
    for key in ["close_time", "expected_expiration_time", "expiration_time", "latest_expiration_time"]:
        parsed = parse_time(market.get(key))
        if parsed:
            return parsed
    return None


def choose_current_market(markets):
    now = datetime.now(timezone.utc)
    candidates = []
    for market in markets:
        ticker = str(market.get("ticker", ""))
        if not ticker.startswith(KALSHI_SERIES + "-"):
            continue
        expiry = market_expiry(market)
        status = str(market.get("status", "")).lower()
        if expiry and expiry >= now and status not in {"closed", "settled", "finalized", "determined"}:
            candidates.append((expiry, market))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def make_features(df):
    x = df.copy()
    close = x["close"]
    x["ret_1"] = close.pct_change(1)
    x["ret_3"] = close.pct_change(3)
    x["ret_5"] = close.pct_change(5)
    x["ret_15"] = close.pct_change(15)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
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
    future_close = feat["close"].shift(-15)
    feat["target"] = np.where(future_close.notna(), (future_close > feat["close"]).astype(float), np.nan)
    train = feat.dropna(subset=FEATURES + ["target"]).copy()
    live = feat.dropna(subset=FEATURES).iloc[[-1]].copy()
    if len(train) < 180 or live.empty:
        raise RuntimeError("Not enough clean candles to train the model yet. Try again shortly.")
    X = train[FEATURES].astype(float)
    y = train["target"].astype(int)
    if y.nunique() < 2:
        raise RuntimeError("Recent data contains only one outcome class; a model cannot be fit.")
    split = max(100, int(len(train) * 0.8))
    split = min(split, len(train) - 30)
    eval_end = max(1, split - 15)
    eval_model = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    eval_model.fit(X.iloc[:eval_end], y.iloc[:eval_end])
    holdout_prob = eval_model.predict_proba(X.iloc[split:])[:, 1]
    holdout_pred = (holdout_prob >= 0.5).astype(int)
    accuracy = accuracy_score(y.iloc[split:], holdout_pred)
    brier = brier_score_loss(y.iloc[split:], holdout_prob)
    model = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    model.fit(X, y)
    model_prob = float(model.predict_proba(live[FEATURES].astype(float))[:, 1][0])
    return live.iloc[0], model_prob, accuracy, brier, len(train)


def clamp01(value):
    return float(max(0.01, min(0.99, value)))


def agent_signals(row, model_prob):
    rsi = float(row["rsi_14"])
    ema = float(row["ema_spread"])
    technical = clamp01(0.5 + np.tanh(ema * 1200 + (50 - rsi) / 70) * 0.22)
    momentum_raw = float(row["ret_1"]) * 0.2 + float(row["ret_3"]) * 0.3 + float(row["ret_5"]) * 0.5
    momentum = clamp01(0.5 + np.tanh(momentum_raw * 180) * 0.30)
    volume_ratio = float(row["volume_ratio"])
    volume_direction = np.sign(float(row["ret_5"]))
    volume = clamp01(0.5 + np.tanh((volume_ratio - 1) * volume_direction * 0.55) * 0.22)
    statistical = clamp01(model_prob)
    combined = clamp01(0.55 * statistical + 0.20 * technical + 0.15 * momentum + 0.10 * volume)
    return {"Technical agent": technical, "Momentum agent": momentum, "Volume agent": volume, "Statistical agent": statistical}, combined


def price_cents(market, dollars_key, cents_key):
    value = market.get(dollars_key)
    if value not in (None, ""):
        try:
            return float(value) * 100
        except (TypeError, ValueError):
            pass
    value = market.get(cents_key)
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def best_bid_from_book(book, side):
    levels = book.get(side) or []
    parsed = []
    for level in levels:
        try:
            parsed.append(float(level[0]) * 100)
        except (TypeError, ValueError, IndexError):
            continue
    return max(parsed) if parsed else None


def extract_target(market):
    for key in ["floor_strike", "cap_strike", "strike_price", "custom_strike"]:
        value = market.get(key)
        if value not in (None, ""):
            try:
                number = float(value)
                if number > 1000:
                    return number
            except (TypeError, ValueError):
                pass
    text = " ".join(str(market.get(key, "")) for key in ["title", "subtitle", "yes_sub_title", "no_sub_title", "rules_primary", "rules_secondary"])
    matches = re.findall(r"\$\s?([0-9]{1,3}(?:,[0-9]{3})+(?:\.\d+)?|[0-9]{4,}(?:\.\d+)?)", text)
    for match in matches:
        try:
            return float(match.replace(",", ""))
        except ValueError:
            continue
    return None


def fmt_price(value):
    return "—" if value is None else f"{value:.1f}¢"


def render_kalshi_market(market):
    ticker = market.get("ticker", "")
    title = market.get("title") or market.get("subtitle") or ticker
    expiry = market_expiry(market)
    now = datetime.now(timezone.utc)
    target = extract_target(market)
    yes_bid = price_cents(market, "yes_bid_dollars", "yes_bid")
    yes_ask = price_cents(market, "yes_ask_dollars", "yes_ask")
    no_bid = price_cents(market, "no_bid_dollars", "no_bid")
    no_ask = price_cents(market, "no_ask_dollars", "no_ask")
    book = fetch_kalshi_orderbook(ticker)
    # Kalshi's public order book returns bids only. Opposite-side bids imply asks.
    book_yes_bid = best_bid_from_book(book, "yes_dollars")
    book_no_bid = best_bid_from_book(book, "no_dollars")
    if yes_bid is None:
        yes_bid = book_yes_bid
    if no_bid is None:
        no_bid = book_no_bid
    if yes_ask is None and no_bid is not None:
        yes_ask = 100 - no_bid
    if no_ask is None and yes_bid is not None:
        no_ask = 100 - yes_bid

    st.subheader("Automatically detected Kalshi BTC 15-minute market")
    st.write(f"**{title}**")
    st.code(ticker, language=None)
    cols = st.columns(4)
    cols[0].metric("Target / strike", f"${target:,.2f}" if target is not None else "Not exposed")
    cols[1].metric("YES bid / ask", f"{fmt_price(yes_bid)} / {fmt_price(yes_ask)}")
    cols[2].metric("NO bid / ask", f"{fmt_price(no_bid)} / {fmt_price(no_ask)}")
    if expiry:
        remaining = (expiry - now).total_seconds()
        expiry_text = "Expired" if remaining <= 0 else f"{int(remaining // 60)}m {int(remaining % 60)}s"
        cols[3].metric("Time to close", expiry_text)
        st.caption(f"Market close time: {expiry.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    else:
        cols[3].metric("Time to close", "Unavailable")
    rules = market.get("rules_primary") or market.get("rules") or "Kalshi did not return primary settlement rules in this response. Open the market page and verify the settlement source before using the signal."
    with st.expander("Settlement rules and contract details"):
        st.write(rules)
        st.write({key: market.get(key) for key in ["status", "event_ticker", "open_time", "close_time", "expected_expiration_time", "floor_strike", "cap_strike", "strike_type"] if market.get(key) is not None})
    if target is None:
        st.warning("The API response did not expose a clear BTC target price. Check the title and settlement rules manually; the app will not guess the strike.")
    st.info("Kalshi market prices are indicative quotes, not guaranteed fill prices. This app is read-only and does not place orders.")


@st.fragment(run_every=15)
def live_dashboard():
    try:
        candles = fetch_klines()
        spot = fetch_btc_price()
        latest, model_prob, accuracy, brier, n_train = fit_predict(candles)
        agents, probability = agent_signals(latest, model_prob)
        age = (datetime.now(timezone.utc) - candles.iloc[-1]["close_time"].to_pydatetime()).total_seconds()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("BTC spot (Binance)", f"${spot:,.2f}")
        c2.metric("15-minute UP probability", f"{probability * 100:.1f}%")
        c3.metric("15-minute DOWN probability", f"{(1 - probability) * 100:.1f}%")
        c4.metric("Latest candle age", f"{max(0, age):.0f}s")
        if age > 120:
            st.warning("BTC candle data is stale. Do not rely on this signal until the feed recovers.")
        if probability >= 0.55:
            direction, symbol, strength = "UP", "🟢", "Bullish"
        elif probability <= 0.45:
            direction, symbol, strength = "DOWN", "🔴", "Bearish"
        else:
            direction, symbol, strength = "NEUTRAL", "🟡", "No clear edge"
        left, right = st.columns([1.05, 1])
        with left:
            st.subheader("Model forecast")
            st.markdown(f"# {symbol} {direction}")
            st.progress(probability)
            st.caption(f"Estimated probability BTC is higher in 15 minutes than at the latest observed BTC price. Signal: {strength}.")
            st.warning("This is a directional BTC forecast, not automatically the probability of YES on a Kalshi contract. Contract strike, expiry and settlement index must match.")
        with right:
            st.subheader("Agent readings")
            for name, value in agents.items():
                st.write(f"**{name}** — {value * 100:.1f}% UP")
                st.progress(value)
            agreement = sum(1 for value in agents.values() if (value >= 0.5) == (probability >= 0.5))
            st.caption(f"{agreement} of 4 analytical agents agree with the combined model direction.")
        st.subheader("Recent BTC price")
        chart = candles.tail(120).set_index("open_time")[["close"]].rename(columns={"close": "BTC / USDT"})
        st.line_chart(chart, height=230)
        st.subheader("Model validation — chronological holdout")
        m1, m2, m3 = st.columns(3)
        m1.metric("Holdout directional accuracy", f"{accuracy * 100:.1f}%")
        m2.metric("Holdout Brier score", f"{brier:.3f}")
        m3.metric("Training examples", f"{n_train:,}")
        st.caption("Historical holdout metrics are diagnostics, not proof of future profitability. The training target is Binance BTCUSDT 15-minute direction, not Kalshi settlement.")
        st.subheader("Latest indicators")
        i1, i2, i3, i4 = st.columns(4)
        i1.metric("RSI (14)", f"{latest['rsi_14']:.1f}")
        i2.metric("EMA 9 / 21 spread", f"{latest['ema_spread'] * 100:.3f}%")
        i3.metric("5-minute return", f"{latest['ret_5'] * 100:.3f}%")
        i4.metric("Volume vs 30-minute avg", f"{latest['volume_ratio']:.2f}x")

        # Discover and render the Kalshi contract inside the 15-second fragment,
        # so the selected contract rolls forward automatically as markets expire.
        st.divider()
        try:
            if manual_ticker.strip():
                active_market = fetch_kalshi_market(manual_ticker.strip())
            elif auto_select:
                active_market = choose_current_market(fetch_kalshi_btc15m_markets())
            else:
                active_market = None
            if active_market:
                render_kalshi_market(active_market)
            else:
                st.info("No current open KXBTC15M market was found. Try Refresh market data or enter a ticker manually.")
        except Exception as market_exc:
            st.error(f"Kalshi market discovery/details unavailable: {market_exc}")

        st.caption(f"Last calculation: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} local time. Binance feed: BTCUSDT 1-minute candles.")
    except Exception as exc:
        st.error(str(exc))
        st.info("Check the feed and try clearing cached data. Public market-data availability may vary by network or region.")


with st.sidebar:
    st.header("Settings")
    st.caption("Read-only research dashboard. Refreshes approximately every 15 seconds.")
    st.divider()
    st.subheader("Kalshi market")
    auto_select = st.toggle("Automatically select next-closing open BTC 15-minute market", value=True)
    manual_ticker = st.text_input("Optional: enter a specific market ticker", value="", placeholder="KXBTC15M-...")
    if st.button("Refresh market data"):
        st.cache_data.clear()
        st.rerun()
    if st.button("Clear cached data"):
        st.cache_data.clear()
        st.rerun()


live_dashboard()


st.divider()
st.caption("Educational software only. No Kalshi account connection, private keys, order placement, or financial advice. Verify settlement rules and test predictions before risking money.")
