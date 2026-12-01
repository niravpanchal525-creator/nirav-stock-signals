import os
import json
import time
import logging
import requests
import numpy as np
import pandas as pd
import yfinance as yf

# -------------------------------------------------------------------
# CONFIGURATION & RISK SETTINGS
# -------------------------------------------------------------------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "YOUR_CHAT_ID")
STATE_FILE = "v5_signal_state.json"

TOTAL_CAPITAL = float(os.getenv("TOTAL_CAPITAL", "100000"))  # ₹1,00,000 default
RISK_PCT_NIFTY50 = 0.01    # 1.0% max capital risk per Nifty 50 trade
RISK_PCT_MOMENTUM = 0.005  # 0.5% max capital risk per Momentum trade
REQUEST_DELAY_SEC = 0.3    # Jitter between yfinance calls to prevent HTTP 429

# Universe 1: Complete NIFTY 50 List
NIFTY_50_TICKERS = [
    "HDFCBANK.NS", "ICICIBANK.NS", "RELIANCE.NS", "BHARTIARTL.NS", "LT.NS",
    "SBIN.NS", "INFY.NS", "AXISBANK.NS", "KOTAKBANK.NS", "BAJFINANCE.NS",
    "M&M.NS", "ITC.NS", "ETERNAL.NS", "TCS.NS", "SUNPHARMA.NS",
    "TITAN.NS", "HINDUNILVR.NS", "MARUTI.NS", "BSE.NS", "NTPC.NS",
    "ADANIPORTS.NS", "TATASTEEL.NS", "ULTRACEMCO.NS", "BEL.NS", "HCLTECH.NS",
    "SHRIRAMFIN.NS", "HINDALCO.NS", "JSWSTEEL.NS", "INDIGO.NS", "POWERGRID.NS",
    "ASIANPAINT.NS", "GRASIM.NS", "BAJAJ-AUTO.NS", "TECHM.NS", "BAJAJFINSV.NS",
    "EICHERMOT.NS", "TRENT.NS", "COALINDIA.NS", "NESTLEIND.NS", "ADANIENT.NS",
    "APOLLOHOSP.NS", "ONGC.NS", "DRREDDY.NS", "SBILIFE.NS", "CIPLA.NS",
    "JIOFIN.NS", "MAXHEALTH.NS", "TATACONSUM.NS", "HDFCLIFE.NS", "TMPV.NS"
]

# Universe 2 Fallback: High-Beta Liquid F&O Pool (non-overlapping with Nifty 50)
FALLBACK_MOMENTUM_TICKERS = [
    "JINDALSTEL.NS", "VEDL.NS", "HAL.NS", "BHEL.NS", "DIXON.NS",
    "POLYCAB.NS", "PERSISTENT.NS", "COFORGE.NS", "KPITTECH.NS", "DLF.NS",
    "GODREJPROP.NS", "PFC.NS", "RECLTD.NS", "CHOLAFIN.NS", "FEDERALBNK.NS",
    "TATAPOWER.NS", "IRCTC.NS", "MCX.NS", "CDSL.NS", "MAZDOCK.NS"
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

# -------------------------------------------------------------------
# STATE ENGINE (ANTI-WHIPSAW & DUPLICATE SUPPRESSION)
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


def should_alert(ticker: str, signal_type: str, state: dict) -> bool:
    """Fire Telegram alert only on a new signal state transition."""
    last_signal = state.get(ticker, "NONE")
    if signal_type != "NONE" and signal_type != last_signal:
        state[ticker] = signal_type
        return True
    elif signal_type == "NONE" and last_signal != "NONE":
        state[ticker] = "NONE"
    return False


# -------------------------------------------------------------------
# UNIVERSE 2: LIVE NSE MOMENTUM FETCHER (NO LOCAL FILES NEEDED)
# -------------------------------------------------------------------
def fetch_live_nse_gainers(min_turnover_cr: float = 50.0, min_price: float = 50.0) -> list:
    """
    Fetches Most Active by Value & Volume directly from NSE live endpoints.
    Falls back to FALLBACK_MOMENTUM_TICKERS if NSE throttles cloud runner IPs.
    """
    discovered_symbols = set()
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.nseindia.com/market-data/live-market-indices",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br"
    }

    session = requests.Session()
    session.headers.update(headers)

    endpoints = [
        "https://www.nseindia.com/api/live-analysis-most-active-securities?index=value",
        "https://www.nseindia.com/api/live-analysis-most-active-securities?index=volume"
    ]

    try:
        # Warm up session cookies
        session.get("https://www.nseindia.com", timeout=10)
        time.sleep(0.5)

        for url in endpoints:
            res = session.get(url, timeout=10)
            if res.status_code == 200:
                rows = res.json().get("data", [])
                for row in rows:
                    price = float(row.get("lastPrice", 0) or 0)
                    turnover_cr = float(row.get("totalTradedValue", 0) or 0) / 1e7
                    symbol = str(row.get("symbol", "")).strip().upper()

                    if (
                        symbol
                        and not symbol.startswith("NIFTY")
                        and price >= min_price
                        and turnover_cr >= min_turnover_cr
                    ):
                        discovered_symbols.add(f"{symbol}.NS")

    except Exception as e:
        logging.warning(f"NSE live fetch unavailable ({e}). Switching to fallback pool.")

    if not discovered_symbols:
        logging.info("Using curated high-beta F&O fallback pool for Universe 2.")
        return FALLBACK_MOMENTUM_TICKERS

    return sorted(list(discovered_symbols))


# -------------------------------------------------------------------
# TECHNICAL INDICATOR SUITE (EMA, RSI, RVOL, VWAP)
# -------------------------------------------------------------------
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    # Moving Averages
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    # Relative Volume (RVOL) = Current Volume / 20-Day Average Volume
    df["VOL_SMA20"] = df["Volume"].rolling(window=20).mean()
    df["RVOL"] = df["Volume"] / df["VOL_SMA20"].replace(0, np.nan)

    # RSI (14)
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100.0 - (100.0 / (1.0 + rs))

    # Anchored 3-Month Volume-Weighted Benchmark (VWAP Proxy)
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    cum_vol = df["Volume"].cumsum().replace(0, np.nan)
    df["VWAP"] = (typical_price * df["Volume"]).cumsum() / cum_vol

    return df


def calculate_position_size(entry: float, sl: float, risk_pct: float) -> int:
    """Calculates share quantity based on fixed capital-at-risk per trade."""
    risk_per_share = entry - sl
    if risk_per_share <= 0:
        return 0
    max_risk_amount = TOTAL_CAPITAL * risk_pct
    qty = int(max_risk_amount // risk_per_share)
    # Cap position value to 25% of total capital to prevent over-concentration
    max_affordable_qty = int((TOTAL_CAPITAL * 0.25) // entry)
    return max(1, min(qty, max_affordable_qty)) if max_affordable_qty >= 1 else 0


# -------------------------------------------------------------------
# REGIME-SPECIFIC STRATEGY EVALUATOR
# -------------------------------------------------------------------
def evaluate_stock(ticker: str, universe_type: str):
    try:
        df = yf.download(ticker, period="3mo", interval="1d", progress=False)
        if df is None or df.empty or len(df) < 50:
            return None

        # Flatten MultiIndex columns returned by recent yfinance versions
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = compute_indicators(df)
        curr = df.iloc[-1]
        prev = df.iloc[-2]

        price = round(float(curr["Close"]), 2)
        rsi = round(float(curr["RSI"]), 2) if not np.isnan(curr["RSI"]) else 50.0
        rvol = round(float(curr["RVOL"]), 2) if not np.isnan(curr["RVOL"]) else 1.0
        vwap = round(float(curr["VWAP"]), 2) if not np.isnan(curr["VWAP"]) else price

        # UNIVERSE 1: NIFTY 50 (2-Candle Trend Confirmation / EMA Cross)
        if universe_type == "NIFTY 50":
            ema_cross = (prev["EMA20"] <= prev["EMA50"]) and (curr["EMA20"] > curr["EMA50"])
            trend_aligned = (
                (curr["EMA20"] > curr["EMA50"])
                and (curr["Close"] > curr["EMA20"])
                and (prev["Close"] > prev["EMA20"])
            )

            if (ema_cross or trend_aligned) and (52.0 <= rsi <= 68.0):
                sl = round(min(float(curr["Low"]), float(prev["Low"])) * 0.99, 2)
                if sl >= price:
                    sl = round(price * 0.97, 2)
                target = round(price + (price - sl) * 2.0, 2)  # 1:2 R:R
                qty = calculate_position_size(price, sl, RISK_PCT_NIFTY50)

                return {
                    "ticker": ticker,
                    "universe": "NIFTY 50",
                    "action": "BUY (TREND CONTINUATION)",
                    "price": price,
                    "sl": sl,
                    "target": target,
                    "qty": qty,
                    "rvol": rvol,
                    "rsi": rsi,
                    "state_key": "BUY_TREND"
                }

        # UNIVERSE 2: NSE MOMENTUM (RVOL >= 1.8x + Above VWAP + Bullish Candle)
        elif universe_type == "NSE_MOMENTUM":
            volume_breakout = rvol >= 1.8
            above_vwap = price > vwap
            bullish_body = float(curr["Close"]) > float(curr["Open"])

            if volume_breakout and above_vwap and bullish_body and (60.0 <= rsi <= 76.0):
                sl = round(float(curr["Low"]) * 0.985, 2)
                if sl >= price:
                    sl = round(price * 0.96, 2)
                target = round(price + (price - sl) * 2.5, 2)  # 1:2.5 R:R
                qty = calculate_position_size(price, sl, RISK_PCT_MOMENTUM)

                return {
                    "ticker": ticker,
                    "universe": "NSE MOMENTUM",
                    "action": "BUY (VOLUME BREAKOUT)",
                    "price": price,
                    "sl": sl,
                    "target": target,
                    "qty": qty,
                    "rvol": rvol,
                    "rsi": rsi,
                    "state_key": "BUY_MOMENTUM"
                }

    except Exception as e:
        logging.error(f"Error evaluating {ticker}: {e}")

    return None


# -------------------------------------------------------------------
# TELEGRAM DISPATCHER
# -------------------------------------------------------------------
def send_telegram_alert(sig: dict) -> bool:
    if TELEGRAM_BOT_TOKEN == "YOUR_BOT_TOKEN" or TELEGRAM_CHAT_ID == "YOUR_CHAT_ID":
        logging.warning(f"Telegram credentials not set. Dry-run signal: {sig}")
        return False

    tag = "💎 `[NIFTY 50 BLUECHIP]`" if sig["universe"] == "NIFTY 50" else "⚡ `[VOLUME BREAKOUT]`"
    msg = (
        f"{tag} *NIRAV SIGNALS V5*\n\n"
        f"🎯 *Stock:* `{sig['ticker']}`\n"
        f"🏷️ *Setup:* {sig['action']}\n"
        f"💵 *Entry Price:* ₹{sig['price']}\n"
        f"🛑 *Stop Loss:* ₹{sig['sl']}\n"
        f"🎯 *Target:* ₹{sig['target']}\n"
        f"📦 *Suggested Qty:* {sig['qty']} shares\n"
        f"📊 *Relative Volume:* {sig['rvol']}x\n"
        f"📈 *RSI (14):* {sig['rsi']}\n\n"
        f"⚠️ _Enforce hard SL. Skip if price gaps >1.5% past entry._"
    )
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": msg,
        "parse_mode": "Markdown"
    }

    try:
        res = requests.post(url, json=payload, timeout=10)
        if res.status_code != 200:
            logging.error(f"Telegram API error ({res.status_code}): {res.text}")
        return res.status_code == 200
    except Exception as e:
        logging.error(f"Telegram dispatch failed: {e}")
        return False


# -------------------------------------------------------------------
# MAIN PIPELINE
# -------------------------------------------------------------------
def run_v5_pipeline():
    logging.info("Starting NIRAV STOCK SIGNALS V5...")
    state = load_state()

    universe_1 = NIFTY_50_TICKERS
    dynamic_universe = fetch_live_nse_gainers()
    universe_2 = [t for t in dynamic_universe if t not in universe_1]

    logging.info(f"Universe 1 (Nifty 50): {len(universe_1)} stocks")
    logging.info(f"Universe 2 (Momentum): {len(universe_2)} stocks")

    alerts_sent = 0

    for ticker in universe_1:
        sig = evaluate_stock(ticker, "NIFTY 50")
        state_key = sig["state_key"] if sig else "NONE"
        if should_alert(ticker, state_key, state) and sig:
            if send_telegram_alert(sig):
                alerts_sent += 1
                logging.info(f"Alert sent: {ticker} [NIFTY 50]")
        time.sleep(REQUEST_DELAY_SEC)

    for ticker in universe_2:
        sig = evaluate_stock(ticker, "NSE_MOMENTUM")
        state_key = sig["state_key"] if sig else "NONE"
        if should_alert(ticker, state_key, state) and sig:
            if send_telegram_alert(sig):
                alerts_sent += 1
                logging.info(f"Alert sent: {ticker} [MOMENTUM]")
        time.sleep(REQUEST_DELAY_SEC)

    save_state(state)
    logging.info(f"V5 scan complete. Total alerts dispatched: {alerts_sent}")


if __name__ == "__main__":
    run_v5_pipeline()
