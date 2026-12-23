# BTC 15-Minute Kalshi Prediction Dashboard — V2

A free, read-only research dashboard. It retrieves BTCUSDT 1-minute candles from Binance public market data, builds transparent technical/momentum/volume signals, trains a logistic-regression model on rolling 15-minute forward outcomes, and automatically discovers the nearest open market in Kalshi's `KXBTC15M` series.

## V2 additions

- Automatically requests open markets from Kalshi series `KXBTC15M` (no API key required for public market data).
- Selects the nearest future-closing open contract returned by the series endpoint.
- Displays the exact market ticker, title, available YES/NO bid/ask quotes, close countdown, and returned settlement rules.
- Offers an optional manual ticker override.
- Uses Kalshi's public order book to infer an ask from the opposite-side bid when a direct ask is not returned.
- Does not submit orders or connect to a Kalshi account.

## Important limitations

- The statistical forecast is **Binance BTCUSDT higher/lower than the latest observed Binance price in 15 minutes**. It is not automatically the probability of YES for a Kalshi contract.
- The app displays a target/strike only if Kalshi's market response exposes a recognizable strike field or an explicit dollar target in the market text. It will not guess a missing target.
- Kalshi 15-minute BTC settlement may use a specific reference index and a defined averaging window. Read the market's own settlement rules before interpreting the forecast.
- The signal modules are transparent rule-based analytical agents, not separate LLMs.
- Holdout metrics are historical diagnostics, not a promise of future accuracy or profitability.
- Public market data can be briefly cached and may lag the exchange. Quotes are not guaranteed execution prices.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create a virtual environment (recommended): `python -m venv .venv`.
4. Activate it: macOS/Linux `source .venv/bin/activate`; Windows `.venv\\Scripts\\activate`.
5. Install dependencies: `pip install -r requirements.txt`.
6. Start the dashboard: `streamlit run app.py`.

## Deploy on Streamlit Community Cloud

1. Upload/replace `app.py`, `requirements.txt`, and `README.md` in the root of your GitHub repository.
2. Commit the changes to the deployed branch (usually `main`).
3. Streamlit Community Cloud should detect the commit and redeploy automatically. If it does not, open the app's Manage app menu and restart/reboot it.
4. No Kalshi API key or trading credentials are required for the public market-data features.

## Data sources

- Binance public BTCUSDT 1-minute candles and spot ticker.
- Kalshi public Trade API v2: `GET /markets?series_ticker=KXBTC15M&status=open`, `GET /markets/{ticker}`, and `GET /markets/{ticker}/orderbook`.

Official API documentation: https://docs.kalshi.com/
