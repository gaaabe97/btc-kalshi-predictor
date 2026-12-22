# BTC 15-Minute Kalshi Prediction Dashboard

A free, read-only research dashboard. It retrieves BTCUSDT 1-minute candles from Binance public market data, builds transparent technical/momentum/volume signals, trains a logistic-regression model on rolling 15-minute forward outcomes, and optionally looks up public Kalshi market data.

## Important limitations

- The forecast is **BTC higher/lower than the latest observed BTC price in 15 minutes**. It is not automatically the probability of YES for a Kalshi contract with a different strike, expiry, or settlement index.
- Kalshi market discovery and quotes are informational only. The app does not connect to a Kalshi account or place orders.
- The rule-based signal modules are analytical agents, not separate LLMs.
- Holdout metrics are historical diagnostics, not a promise of future accuracy or profitability.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create a virtual environment (recommended):
   - macOS/Linux: `python -m venv .venv && source .venv/bin/activate`
   - Windows: `python -m venv .venv` then `.venv\\Scripts\\activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Start the dashboard: `streamlit run app.py`
6. Open the local URL Streamlit prints (usually `http://localhost:8501`).

## Run in Google Colab

1. Upload `app.py` and `requirements.txt` to a Colab notebook, or clone the folder from GitHub.
2. Run `!pip -q install -r requirements.txt`.
3. For a local notebook preview, run `!streamlit run app.py &` and expose port 8501 using a Colab-compatible tunnel of your choice. Do not paste private credentials into a public notebook.

## Deploy free with Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py` and `requirements.txt`.
2. Sign in at https://share.streamlit.io/.
3. Choose **Create app**, select the repository, branch, and `app.py` as the entrypoint.
4. Deploy. No API keys are needed for the public market-data calls used here.

## Data sources

- Binance public BTCUSDT 1-minute candles and spot ticker.
- Kalshi public open-market list, market details, and order book endpoints.

Public API access and endpoints can change. If a request fails, check the official API docs linked in the app setup instructions.
