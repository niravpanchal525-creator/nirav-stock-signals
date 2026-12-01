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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    force=True
)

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


# -------------------------------------------------------------------
# BALANCED V5 EVALUATOR + RANKING SCORE
# -------------------------------------------------------------------
def evaluate_stock(ticker: str, universe_type: str):
    try:
        df = yf.download(ticker, period="3mo", interval="1d", progress=False)
        if df is None or df.empty or len(df) < 50:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = compute_indicators(df)
        curr = df.iloc[-1]
        prev = df.iloc[-2]

        price = round(float(curr["Close"]), 2)
        open_p = float(curr["Open"])
        high_p = float(curr["High"])
        low_p = float(curr["Low"])
        ema20 = float(curr["EMA20"])
        ema50 = float(curr["EMA50"])
        rsi = round(float(curr["RSI"]), 2) if not np.isnan(curr["RSI"]) else 50.0
        rvol = round(float(curr["RVOL"]), 2) if not np.isnan(curr["RVOL"]) else 1.0
        vwap = round(float(curr["VWAP"]), 2) if not np.isnan(curr["VWAP"]) else price

        matched = False
        action = ""
        rr_mult = 2.0

        if universe_type == "NIFTY 50":
            ema_cross = (prev["EMA20"] <= prev["EMA50"]) and (ema20 > ema50)
            trend_aligned = (ema20 > ema50) and (price > ema20) and (float(prev["Close"]) > float(prev["EMA20"]))
            if (ema_cross or trend_aligned) and (52.0 <= rsi <= 68.0):
                matched = True
                action = "BUY (TREND CONTINUATION)"
                rr_mult = 2.0
        else:
            if (rvol >= 1.2) and (price > vwap) and (price > open_p) and (55.0 <= rsi <= 76.0):
                matched = True
                action = "BUY (VOLUME BREAKOUT)"
                rr_mult = 2.5

        if not matched:
            return None

        # Score each match (0 - 100) to rank and pick only Top 3
        score = 0
        if price > open_p and price > float(prev["Close"]):
            score += 30
        elif price > open_p:
            score += 15

        candle_range = high_p - low_p
        if candle_range > 0 and ((price - low_p) / candle_range) >= 0.70:
            score += 20
        elif candle_range > 0 and ((price - low_p) / candle_range) >= 0.50:
            score += 10

        if rvol >= 1.5:
            score += 20
        elif rvol >= 1.0:
            score += 10

        dist_ema20 = (price - ema20) / ema20
        if 0 <= dist_ema20 <= 0.03:
            score += 15
        elif dist_ema20 <= 0.05:
            score += 5

        if 55.0 <= rsi <= 65.0:
            score += 15
        else:
            score += 5

        sl = round(min(low_p, float(prev["Low"])) * 0.99, 2)
        if sl >= price:
            sl = round(price * 0.97, 2)
        target = round(price + (price - sl) * rr_mult, 2)

        risk_pct = RISK_PCT_NIFTY50 if universe_type == "NIFTY 50" else RISK_PCT_MOMENTUM
        qty = calculate_position_size(price, sl, risk_pct)

        return {
            "ticker": ticker,
            "universe": universe_type,
            "action": action,
            "score": score,
            "price": price,
            "sl": sl,
            "target": target,
            "qty": qty,
            "rvol": rvol,
            "rsi": rsi,
            "state_key": f"BUY_{pd.Timestamp.now().strftime('%Y-%m-%d')}"
        }

    except Exception as e:
        logging.error(f"Error evaluating {ticker}: {e}")
        return None


# -------------------------------------------------------------------
# TELEGRAM DISPATCHER (WITH ERROR LOGGING & PLAIN-TEXT FALLBACK)
# -------------------------------------------------------------------
def send_telegram_message(text: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN == "YOUR_BOT_TOKEN" or not TELEGRAM_CHAT_ID or TELEGRAM_CHAT_ID == "YOUR_CHAT_ID":
        logging.error("MISSING SECRETS: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is empty!")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        res = requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"}, timeout=10)
        if res.status_code == 200:
            logging.info("Telegram message sent successfully.")
            return True

        logging.error(f"Telegram Markdown failed ({res.status_code}): {res.text}")
        res_plain = requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": text}, timeout=10)
        if res_plain.status_code == 200:
            logging.info("Telegram plain-text fallback sent successfully.")
            return True

        logging.error(f"Telegram plain-text failed ({res_plain.status_code}): {res_plain.text}")
        return False
    except Exception as e:
        logging.error(f"Telegram dispatch exception: {e}")
        return False


def format_signal_message(sig: dict, rank: int) -> str:
    tag = "💎 `[NIFTY 50 BLUECHIP]`" if sig["universe"] == "NIFTY 50" else "⚡ `[VOLUME BREAKOUT]`"
    return (
        f"🏆 *TOP PICK #{rank}* | {tag}\n"
        f"⭐ *Strength Score:* {sig['score']}/100\n\n"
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


# -------------------------------------------------------------------
# MAIN PIPELINE (COLLECT ALL -> RANK -> SEND TOP 3 OR HEARTBEAT)
# -------------------------------------------------------------------
def run_v5_pipeline():
    logging.info("Starting NIRAV STOCK SIGNALS V5 (Top-3 Ranked)...")
    state = load_state()

    universe_1 = NIFTY_50_TICKERS
    dynamic_universe = fetch_live_nse_gainers()
    universe_2 = [t for t in dynamic_universe if t not in universe_1]

    candidates = []

    for ticker in universe_1:
        sig = evaluate_stock(ticker, "NIFTY 50")
        if sig and state.get(ticker) != sig["state_key"]:
            candidates.append(sig)
        time.sleep(REQUEST_DELAY_SEC)

    for ticker in universe_2:
        sig = evaluate_stock(ticker, "NSE MOMENTUM")
        if sig and state.get(ticker) != sig["state_key"]:
            candidates.append(sig)
        time.sleep(REQUEST_DELAY_SEC)

    candidates.sort(key=lambda x: (x["score"], x["rvol"]), reverse=True)
    top_picks = candidates[:MAX_SIGNALS_PER_RUN]

    logging.info(f"Total matches: {len(candidates)} | Sending Top {len(top_picks)}")

    if not top_picks:
        send_telegram_message(
            f"✅ *NIRAV SIGNALS V5 — SCAN COMPLETE*\n\n"
            f"🔍 *Stocks Scanned:* {len(universe_1) + len(universe_2)}\n"
            f"📊 *Qualified Setups:* 0\n\n"
            f"_No stocks met the trend criteria right now._"
        )
    else:
        for rank, sig in enumerate(top_picks, start=1):
            msg = format_signal_message(sig, rank)
            if send_telegram_message(msg):
                state[sig["ticker"]] = sig["state_key"]
                logging.info(f"Dispatched Rank #{rank}: {sig['ticker']} (Score: {sig['score']})")

    save_state(state)
    logging.info("V5 scan complete.")


if __name__ == "__main__":
    run_v5_pipeline()
