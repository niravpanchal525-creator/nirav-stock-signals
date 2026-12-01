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
RISK_PCT_NIFTY50 = 0.01    # 1.0% max risk per Nifty 50 trade
RISK_PCT_MOMENTUM = 0.005  # 0.5% max risk per Momentum trade
REQUEST_DELAY_SEC = 0.3    # Prevents Yahoo Finance HTTP 429 throttling

# STRICT QUALITY GATES
MAX_SIGNALS_PER_RUN = 3    # Only send the Top 3 ranked setups
MIN_RS_OUTPERFORMANCE = 3.0  # Stock must beat Nifty 50 by at least +3% over 20 days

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
# LAYER 1: NIFTY 50 MARKET REGIME FILTER
# -------------------------------------------------------------------
def get_nifty_regime():
    """
    Checks NIFTY 50 (^NSEI) trend and 20-day return.
    Returns: (regime_name, risk_multiplier, nifty_20d_return_pct)
    """
    try:
        df = yf.download("^NSEI", period="4mo", interval="1d", progress=False)
        if df is None or df.empty or len(df) < 50:
            logging.warning("Could not fetch Nifty 50 data. Defaulting to CAUTIOUS regime.")
            return "CAUTIOUS", 0.5, 0.0

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
        df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

        curr_close = float(df["Close"].iloc[-1])
        ema20 = float(df["EMA20"].iloc[-1])
        ema50 = float(df["EMA50"].iloc[-1])

        close_20d_ago = float(df["Close"].iloc[-21])
        nifty_20d_ret = ((curr_close - close_20d_ago) / close_20d_ago) * 100.0

        if curr_close > ema20 and curr_close > ema50:
            return "BULLISH", 1.0, round(nifty_20d_ret, 2)
        elif curr_close > ema50:
            return "CAUTIOUS", 0.5, round(nifty_20d_ret, 2)
        else:
            return "BEARISH", 0.0, round(nifty_20d_ret, 2)

    except Exception as e:
        logging.error(f"Error checking Nifty regime: {e}")
        return "CAUTIOUS", 0.5, 0.0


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
    df["EMA10"] = df["Close"].ewm(span=10, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    df["VOL_SMA20"] = df["Volume"].rolling(window=20).mean()
    df["RVOL"] = df["Volume"] / df["VOL_SMA20"].replace(0, np.nan)

    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100.0 - (100.0 / (1.0 + rs))

    return df


def calculate_position_size(entry: float, sl: float, risk_pct: float, regime_mult: float) -> int:
    risk_per_share = entry - sl
    if risk_per_share <= 0:
        return 0
    adjusted_risk_amount = TOTAL_CAPITAL * risk_pct * regime_mult
    qty = int(adjusted_risk_amount // risk_per_share)
    # Cap single-stock allocation at 25% of total capital
    max_affordable = int((TOTAL_CAPITAL * 0.25) // entry)
    return max(1, min(qty, max_affordable)) if max_affordable >= 1 else 0


# -------------------------------------------------------------------
# LAYER 2 & 3: RS LEADER + TIGHT BASE BREAKOUT + 50/50 EXIT
# -------------------------------------------------------------------
def evaluate_stock(ticker: str, universe_type: str, nifty_20d_ret: float, regime_mult: float):
    try:
        df = yf.download(ticker, period="4mo", interval="1d", progress=False)
        if df is None or df.empty or len(df) < 55:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = compute_indicators(df)
        curr = df.iloc[-1]

        price = round(float(curr["Close"]), 2)
        open_p = float(curr["Open"])
        high_p = float(curr["High"])
        low_p = float(curr["Low"])
        ema20 = float(curr["EMA20"])
        ema50 = float(curr["EMA50"])
        rsi = round(float(curr["RSI"]), 2) if not np.isnan(curr["RSI"]) else 50.0
        rvol = round(float(curr["RVOL"]), 2) if not np.isnan(curr["RVOL"]) else 1.0

        # 1. STRUCTURAL UPTREND & GREEN BREAKOUT CANDLE
        if not (price > open_p and price > ema20 and ema20 > ema50):
            return None

        # 2. RELATIVE STRENGTH (RS) VS NIFTY 50 (20-Day Outperformance)
        close_20d_ago = float(df["Close"].iloc[-21])
        stock_20d_ret = ((price - close_20d_ago) / close_20d_ago) * 100.0
        rs_diff = round(stock_20d_ret - nifty_20d_ret, 2)
        if rs_diff < MIN_RS_OUTPERFORMANCE:
            return None

        # 3. TIGHT CONSOLIDATION BASE (Prior 5 candles: iloc[-6:-1])
        base_window = df.iloc[-6:-1]
        base_high = float(base_window["High"].max())
        base_low = float(base_window["Low"].min())
        base_range_pct = ((base_high - base_low) / base_low) * 100.0

        # Allow slightly wider base for high-beta momentum stocks
        max_base_range = 6.5 if universe_type == "NIFTY 50" else 8.5
        if base_range_pct > max_base_range:
            return None

        # 4. BREAKOUT TRIGGER: Close above 5-day base high + Volume Surge
        if not (price > base_high and rvol >= 1.5):
            return None

        # Avoid overextended stocks (more than 5% above EMA20)
        if ((price - ema20) / ema20) > 0.05:
            return None

        # 5. 50/50 EXIT PLAN (Tight Base SL + 1:2 R:R Target 1 + EMA Trail)
        sl = round(base_low * 0.995, 2)
        risk = price - sl
        # Reject if stop loss is too wide (> 6% risk)
        if risk <= 0 or (risk / price) > 0.06:
            return None

        target_1 = round(price + (risk * 2.0), 2)  # Book 50% at 1:2 R:R
        trail_ema = "20 EMA" if universe_type == "NIFTY 50" else "10 EMA"

        risk_pct = RISK_PCT_NIFTY50 if universe_type == "NIFTY 50" else RISK_PCT_MOMENTUM
        qty = calculate_position_size(price, sl, risk_pct, regime_mult)

        # Rank Score: Prioritizes RS leadership, Volume Surge, and Tight Base
        candle_strength = (price - low_p) / (high_p - low_p) if (high_p - low_p) > 0 else 0.5
        rank_score = round((rs_diff * 2.0) + (rvol * 10.0) + (candle_strength * 15.0) - base_range_pct, 1)

        return {
            "ticker": ticker,
            "universe": universe_type,
            "score": rank_score,
            "rs_diff": rs_diff,
            "base_range": round(base_range_pct, 1),
            "price": price,
            "sl": sl,
            "t1": target_1,
            "trail_ema": trail_ema,
            "qty": qty,
            "rvol": rvol,
            "rsi": rsi,
            "state_key": f"BUY_{pd.Timestamp.now().strftime('%Y-%m-%d')}"
        }

    except Exception as e:
        logging.error(f"Error evaluating {ticker}: {e}")
        return None


# -------------------------------------------------------------------
# TELEGRAM DISPATCHER
# -------------------------------------------------------------------
def send_telegram_message(text: str) -> bool:
    if TELEGRAM_BOT_TOKEN == "YOUR_BOT_TOKEN" or TELEGRAM_CHAT_ID == "YOUR_CHAT_ID":
        logging.warning(f"Dry-run Telegram message:\n{text}")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        res = requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"}, timeout=10)
        return res.status_code == 200
    except Exception as e:
        logging.error(f"Telegram dispatch failed: {e}")
        return False


def format_signal_message(sig: dict, rank: int, regime: str) -> str:
    tag = "💎 `[NIFTY 50]`" if sig["universe"] == "NIFTY 50" else "⚡ `[MOMENTUM]`"
    regime_note = "Full Risk" if regime == "BULLISH" else "Half Risk (Cautious Nifty)"
    return (
        f"🏆 *TOP PICK #{rank}* | {tag}\n"
        f"🌐 *Market Regime:* {regime} ({regime_note})\n\n"
        f"🎯 *Stock:* `{sig['ticker']}`\n"
        f"💵 *Entry:* ₹{sig['price']}\n"
        f"🛑 *Hard Stop Loss:* ₹{sig['sl']} _(Below {sig['base_range']}% tight base)_\n"
        f"🎯 *Exit Plan (50/50):*\n"
        f"   • Book 50% at *₹{sig['t1']}* (1:2 R:R) & move SL to ₹{sig['price']}\n"
        f"   • Trail remaining 50% on daily close below *{sig['trail_ema']}*\n\n"
        f"📦 *Suggested Qty:* {sig['qty']} shares\n"
        f"💪 *RS vs Nifty (20D):* +{sig['rs_diff']}%\n"
        f"📊 *RVOL:* {sig['rvol']}x | *RSI:* {sig['rsi']}\n\n"
        f"⚠️ _Skip if stock gaps >1.5% above entry._"
    )


# -------------------------------------------------------------------
# MAIN PIPELINE
# -------------------------------------------------------------------
def run_v5_pipeline():
    logging.info("Starting NIRAV STOCK SIGNALS V5 (Institutional 3-Layer Framework)...")
    state = load_state()

    # Layer 1: Check Market Regime
    regime, regime_mult, nifty_20d_ret = get_nifty_regime()
    logging.info(f"Nifty 50 Regime: {regime} | Risk Multiplier: {regime_mult}x | 20D Return: {nifty_20d_ret}%")

    if regime == "BEARISH":
        today_key = f"BEARISH_{pd.Timestamp.now().strftime('%Y-%m-%d')}"
        if state.get("MARKET_REGIME") != today_key:
            send_telegram_message(
                f"🛑 *NIRAV SIGNALS V5 — MARKET REGIME ALERT*\n\n"
                f"NIFTY 50 is trading below its 50 EMA (20D Return: {nifty_20d_ret}%).\n"
                f"Long breakout scans are *PAUSED* today to protect capital."
            )
            state["MARKET_REGIME"] = today_key
            save_state(state)
        logging.info("Bearish regime detected. Pausing long scan.")
        return

    # Load Universes
    universe_1 = NIFTY_50_TICKERS
    dynamic_universe = fetch_live_nse_gainers()
    universe_2 = [t for t in dynamic_universe if t not in universe_1]

    candidates = []

    for ticker in universe_1:
        sig = evaluate_stock(ticker, "NIFTY 50", nifty_20d_ret, regime_mult)
        if sig and state.get(ticker) != sig["state_key"]:
            candidates.append(sig)
        time.sleep(REQUEST_DELAY_SEC)

    for ticker in universe_2:
        sig = evaluate_stock(ticker, "NSE MOMENTUM", nifty_20d_ret, regime_mult)
        if sig and state.get(ticker) != sig["state_key"]:
            candidates.append(sig)
        time.sleep(REQUEST_DELAY_SEC)

    # Sort by Rank Score and take Top 3 only
    candidates.sort(key=lambda x: x["score"], reverse=True)
    top_picks = candidates[:MAX_SIGNALS_PER_RUN]

    logging.info(f"Qualified RS Breakout Candidates: {len(candidates)} | Sending Top {len(top_picks)}")

    for rank, sig in enumerate(top_picks, start=1):
        msg = format_signal_message(sig, rank, regime)
        if send_telegram_message(msg):
            state[sig["ticker"]] = sig["state_key"]
            logging.info(f"Dispatched Rank #{rank}: {sig['ticker']} (RS: +{sig['rs_diff']}%)")

    save_state(state)
    logging.info("V5 scan complete.")


if __name__ == "__main__":
    run_v5_pipeline()
