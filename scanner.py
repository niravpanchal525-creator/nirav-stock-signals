import os
import json
import time
import logging
import requests
import numpy as np
import pandas as pd
import yfinance as yf

# -------------------------------------------------------------------
# CONFIGURATION & SETTINGS
# -------------------------------------------------------------------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "YOUR_CHAT_ID")
STATE_FILE = "v5_signal_state.json"

TOTAL_CAPITAL = float(os.getenv("TOTAL_CAPITAL", "100000"))  # ₹1,00,000 default
RISK_PCT_NIFTY50 = 0.01    # 1.0% max capital risk per Nifty 50 trade
RISK_PCT_MOMENTUM = 0.005  # 0.5% max capital risk per Momentum trade
REQUEST_DELAY_SEC = 0.3    # Prevents Yahoo Finance HTTP 429 throttling

MAX_SIGNALS_PER_RUN = 3    # Hard cap: only send the BEST 3 stocks

# Universe 1: Updated NIFTY 50 List
NIFTY_50_TICKERS = [
    "HDFCBANK.NS", "ICICIBANK.NS", "RELIANCE.NS", "BHARTIARTL.NS", "LT.NS",
    "SBIN.NS", "INFY.NS", "AXISBANK.NS", "KOTAKBANK.NS", "BAJFINANCE.NS",
    "M&M.NS", "ITC.NS", "ETERNAL.NS", "TCS.NS", "SUNPHARMA.NS",
    "TITAN.NS", "HINDUNILVR.NS", "TATASTEEL.NS", "MARUTI.NS", "NTPC.NS",
    "ADANIPORTS.NS", "BEL.NS", "HINDALCO.NS", "SHRIRAMFIN.NS", "BSE.NS",
    "HCLTECH.NS", "ULTRACEMCO.NS", "JSWSTEEL.NS", "POWERGRID.NS", "BAJAJ-AUTO.NS",
    "GRASIM.NS", "INDIGO.NS", "ASIANPAINT.NS", "COALINDIA.NS", "BAJAJFINSV.NS",
    "ADANIENT.NS", "EICHERMOT.NS", "NESTLEIND.NS", "TECHM.NS", "ONGC.NS",
    "APOLLOHOSP.NS", "TRENT.NS", "SBILIFE.NS", "CIPLA.NS", "DRREDDY.NS",
    "MAXHEALTH.NS", "JIOFIN.NS", "TATACONSUM.NS", "TMPV.NS", "HDFCLIFE.NS"
]

# Universe 2 Fallback: High-Beta Liquid F&O Pool
FALLBACK_MOMENTUM_TICKERS = [
    "JINDALSTEL.NS", "VEDL.NS", "HAL.NS", "BHEL.NS", "DIXON.NS",
    "POLYCAB.NS", "PERSISTENT.NS", "COFORGE.NS", "KPITTECH.NS", "DLF.NS",
    "GODREJPROP.NS", "PFC.NS", "RECLTD.NS", "CHOLAFIN.NS", "FEDERALBNK.NS",
    "TATAPOWER.NS", "IRCTC.NS", "MCX.NS", "CDSL.NS", "MAZDOCK.NS"
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# -------------------------------------------------------------------
# STATE MANAGEMENT
# -------------------------------------------------------------------
def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception as e:
            logging.error(f"Failed to load state: {e}")
    return {}


def save_state(state: dict) -> None:
    try:
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        logging.error(f"Failed to save state: {e}")


# -------------------------------------------------------------------
# UNIVERSE 2: LIVE NSE MOMENTUM FETCHER
# -------------------------------------------------------------------
def fetch_live_nse_gainers(min_turnover_cr: float = 50.0, min_price: float = 50.0) -> list:
    discovered_symbols = set()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.nseindia.com/market-data/live-market-indices",
        "Accept-Language": "en-US,en;q=0.9"
    }
    session = requests.Session()
    session.headers.update(headers)
    endpoints = [
        "https://www.nseindia.com/api/live-analysis-most-active-securities?index=value",
        "https://www.nseindia.com/api/live-analysis-most-active-securities?index=volume"
    ]

    try:
        session.get("https://www.nseindia.com", timeout=10)
        time.sleep(0.5)
        for url in endpoints:
            res = session.get(url, timeout=10)
            if res.status_code == 200:
                for row in res.json().get("data", []):
                    price = float(row.get("lastPrice", 0) or 0)
                    turnover_cr = float(row.get("totalTradedValue", 0) or 0) / 1e7
                    symbol = str(row.get("symbol", "")).strip().upper()
                    if symbol and not symbol.startswith("NIFTY") and price >= min_price and turnover_cr >= min_turnover_cr:
                        discovered_symbols.add(f"{symbol}.NS")
    except Exception as e:
        logging.warning(f"NSE live fetch unavailable ({e}). Using fallback pool.")

    return sorted(list(discovered_symbols)) if discovered_symbols else FALLBACK_MOMENTUM_TICKERS


# -------------------------------------------------------------------
# TECHNICAL INDICATORS & POSITION SIZING
# -------------------------------------------------------------------
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    df["VOL_SMA20"] = df["Volume"].rolling(window=20).mean()
    df["RVOL"] = df["Volume"] / df["VOL_SMA20"].replace(0, np.nan)

    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100.0 - (100.0 / (1.0 + rs))

    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["VWAP"] = (typical_price * df["Volume"]).cumsum() / df["Volume"].cumsum().replace(0, np.nan)

    return df


def calculate_position_size(entry: float, sl: float, risk_pct: float) -> int:
    risk_per_share = entry - sl
    if risk_per_share <= 0:
        return 0
    qty = int((TOTAL_CAPITAL * risk_pct) // risk_per_share)
    max_affordable = int((TOTAL_CAPITAL * 0.25) // entry)
    return max(1, min(qty, max_affordable)) if max_affordable >= 1 else 0


#
