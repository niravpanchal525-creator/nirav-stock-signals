
import os
import json
import math
import urllib.request
import urllib.parse
import urllib.error
from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
import numpy as np
import yfinance as yf

# ==========================================
# NIRAV STOCK SIGNALS V3
# 50 NIFTY stocks | Intraday + Swing
# Experimental | Manual execution only
# ==========================================

IST = ZoneInfo("Asia/Kolkata")

MAX_TRADE_VALUE = 25000
MAX_RISK_PER_TRADE = 223

STATE_FILE = "scanner_state.json"

# NIFTY 50 constituents - November 2026 reference list
STOCKS = [
    "ADANIENT.NS",
    "ADANIPORTS.NS",
    "APOLLOHOSP.NS",
    "ASIANPAINT.NS",
    "AXISBANK.NS",
    "BAJAJ-AUTO.NS",
    "BAJAJFINSV.NS",
    "BAJFINANCE.NS",
    "BEL.NS",
    "BHARTIARTL.NS",
    "BSE.NS",
    "CIPLA.NS",
    "COALINDIA.NS",
    "DRREDDY.NS",
    "EICHERMOT.NS",
    "ETERNAL.NS",
    "GRASIM.NS",
    "HCLTECH.NS",
    "HDFCBANK.NS",
    "HDFCLIFE.NS",
    "HINDALCO.NS",
    "HINDUNILVR.NS",
    "ICICIBANK.NS",
    "INDIGO.NS",
    "INFY.NS",
    "ITC.NS",
    "JIOFIN.NS",
    "JSWSTEEL.NS",
    "KOTAKBANK.NS",
    "LT.NS",
    "M&M.NS",
    "MARUTI.NS",
    "MAXHEALTH.NS",
    "NESTLEIND.NS",
    "NTPC.NS",
    "ONGC.NS",
    "POWERGRID.NS",
    "RELIANCE.NS",
    "SBILIFE.NS",
    "SBIN.NS",
    "SHRIRAMFIN.NS",
    "SUNPHARMA.NS",
    "TATACONSUM.NS",
    "TATASTEEL.NS",
    "TCS.NS",
    "TECHM.NS",
    "TITAN.NS",
    "TMPV.NS",
    "TRENT.NS",
    "ULTRACEMCO.NS",
]


def now_ist():
    return datetime.now(IST)


def timestamp():
    return now_ist().strftime("%d-%m-%Y %H:%M:%S IST")


def load_state():
    try:
        with open(STATE_FILE, "r") as f:
            state = json.load(f)
            return state if isinstance(state, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(state):
    temp = STATE_FILE + ".tmp"
    with open(temp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(temp, STATE_FILE)


def download_batch(period, interval):
    print(f"Downloading batch: {period}, {interval}")

    try:
        data = yf.download(
            tickers=STOCKS,
            period=period,
            interval=interval,
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
            timeout=45,
        )

        if data is None or data.empty:
            print("Batch returned no data.")
            return {}

        result = {}

        if isinstance(data.columns, pd.MultiIndex):
            level0 = data.columns.get_level_values(0)
            level1 = data.columns.get_level_values(1)

            for symbol in STOCKS:
                try:
                    if symbol in level0:
                        stock = data[symbol].copy()
                    elif symbol in level1:
                        stock = data.xs(
                            symbol, axis=1, level=1
                        ).copy()
                    else:
                        continue

                    stock.columns = [
                        str(c).title() for c in stock.columns
                    ]

                    required = [
                        "Open", "High", "Low", "Close", "Volume"
                    ]

                    if all(c in stock.columns for c in required):
                        stock = stock[required].dropna(
                            subset=["Open", "High", "Low", "Close"]
                        )
                        stock = stock.sort_index()
                        if not stock.empty:
                            result[symbol] = stock

                except Exception as e:
                    print(f"{symbol}: extraction error: {e}")

        else:
            print("Unexpected single-level batch response.")

        print(f"Successfully downloaded {len(result)} stocks.")
        return result

    except Exception as e:
        print(f"Batch download error: {e}")
        return {}


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)

    return rsi.fillna(50)


def add_indicators(data):
    data = data.copy()

    data["EMA9"] = data["Close"].ewm(
        span=9, adjust=False
    ).mean()

    data["EMA21"] = data["Close"].ewm(
        span=21, adjust=False
    ).mean()

    data["EMA20"] = data["Close"].ewm(
        span=20, adjust=False
    ).mean()

    data["EMA50"] = data["Close"].ewm(
        span=50, adjust=False
    ).mean()

    data["RSI"] = calculate_rsi(data["Close"])

    previous_close = data["Close"].shift(1)

    true_range = pd.concat(
        [
            data["High"] - data["Low"],
            (data["High"] - previous_close).abs(),
            (data["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    data["ATR"] = true_range.rolling(14).mean()

    return data


def calculate_quantity(entry, stop):
    risk_per_share = abs(entry - stop)

    if not math.isfinite(risk_per_share) or risk_per_share <= 0:
        return 0

    risk_qty = math.floor(
        MAX_RISK_PER_TRADE / risk_per_share
    )

    allocation_qty = math.floor(
        MAX_TRADE_VALUE / entry
    )

    return max(0, min(risk_qty, allocation_qty))


def make_levels(price, atr, action):
    if not math.isfinite(atr) or atr <= 0:
        return None

    distance = atr * 1.5

    if action == "BUY":
        entry = price
        stop = entry - distance
        target1 = entry + 2 * distance
        target2 = entry + 3 * distance
    else:
        entry = price
        stop = entry + distance
        target1 = entry - 2 * distance
        target2 = entry - 3 * distance

    quantity = calculate_quantity(entry, stop)

    if quantity < 1:
        return None

    return {
        "entry": entry,
        "stop": stop,
        "target1": target1,
        "target2": target2,
        "quantity": quantity,
        "planned_risk": quantity * distance,
    }


def apply_confirmation(
    symbol,
    style,
    latest_buy,
    previous_buy,
    latest_sell,
    previous_sell,
    candle_time,
    state,
):
    key = f"{style}_{symbol}"

    signal = None

    if latest_buy and previous_buy:
        signal = "BUY"
    elif latest_sell and previous_sell:
        signal = "SELL"

    if signal is None:
        state.pop(key, None)

        if latest_buy or latest_sell:
            return "PENDING CONFIRMATION"

        return "WAIT"

    existing = state.get(key, {})

    if existing.get("signal") == signal:
        return "WAIT - ALREADY ALERTED"

    state[key] = {
        "signal": signal,
        "candle_time": candle_time,
    }

    return signal


def prepare_index(data):
    data = data.copy()

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")

    data.index = data.index.tz_convert(IST)
    data = data[~data.index.duplicated(keep="last")]
    return data.sort_index()


def no_data(symbol, style, reason="NO DATA"):
    return {
        "symbol": symbol,
        "style": style,
        "signal": reason,
    }


def intraday_scan(symbol, raw_data, state):
    if raw_data is None or raw_data.empty:
        return no_data(symbol, "INTRADAY")

    data = prepare_index(raw_data)
    current = now_ist()

    # A 5-minute candle is usable only after it has closed.
    completed_before = pd.Timestamp(
        current.replace(second=0, microsecond=0)
    ).floor("5min")

    data = data[
        data.index + pd.Timedelta(minutes=5) <= completed_before
    ]

    data = data[
        (data.index.time >= time(9, 15))
        & (data.index.time <= time(15, 25))
    ]

    today = data[data.index.date == current.date()].copy()

    if today.empty:
        return no_data(symbol, "INTRADAY", "WAIT - NO TODAY DATA")

    latest_timestamp = today.index[-1]

    if current.time() < time(15, 30):
        age = current - latest_timestamp.to_pydatetime()
        if age.total_seconds() > 15 * 60:
            return no_data(symbol, "INTRADAY", "WAIT - STALE DATA")

    if len(today) < 22:
        return no_data(
            symbol, "INTRADAY", "WAIT - INSUFFICIENT DATA"
        )

    typical = (
        today["High"] + today["Low"] + today["Close"]
    ) / 3

    today["VWAP"] = (
        (typical * today["Volume"]).cumsum()
        / today["Volume"].cumsum().replace(0, np.nan)
    )

    today["VolumeAvg20"] = (
        today["Volume"].shift(1).rolling(20).mean()
    )

    today = add_indicators(today).dropna()

    if len(today) < 2:
        return no_data(symbol, "INTRADAY", "WAIT - INDICATORS")

    previous = today.iloc[-2]
    latest = today.iloc[-1]

    def buy(row):
        return (
            row["Close"] > row["VWAP"]
            and row["EMA9"] > row["EMA21"]
            and row["Close"] > row["EMA9"]
            and 55 <= row["RSI"] <= 68
            and row["Volume"] > 1.3 * row["VolumeAvg20"]
        )

    def sell(row):
        return (
            row["Close"] < row["VWAP"]
            and row["EMA9"] < row["EMA21"]
            and row["Close"] < row["EMA9"]
            and 32 <= row["RSI"] <= 45
            and row["Volume"] > 1.3 * row["VolumeAvg20"]
        )

    signal = apply_confirmation(
        symbol,
        "INTRADAY",
        buy(latest),
        buy(previous),
        sell(latest),
        sell(previous),
        latest.name.isoformat(),
        state,
    )

    result = {
        "symbol": symbol,
        "style": "INTRADAY",
        "signal": signal,
        "price": float(latest["Close"]),
        "rsi": float(latest["RSI"]),
        "time": latest.name.isoformat(),
    }

    if signal in ["BUY", "SELL"]:
        levels = make_levels(
            float(latest["Close"]),
            float(latest["ATR"]),
            signal,
        )

        if levels:
            result.update(levels)
        else:
            result["signal"] = "WAIT - QTY BELOW 1"

    return result


def swing_scan(symbol, raw_data, state):
    if raw_data is None or raw_data.empty:
        return no_data(symbol, "SWING")

    data = prepare_index(raw_data)
    current = now_ist()

    # Exclude the still-forming daily candle before market close.
    if current.time() < time(15, 30):
        data = data[data.index.date < current.date()]

    if data.empty:
        return no_data(symbol, "SWING", "WAIT - NO DAILY DATA")

    latest_date = data.index[-1].date()

    if (current.date() - latest_date).days > 7:
        return no_data(symbol, "SWING", "WAIT - STALE DATA")

    if len(data) < 55:
        return no_data(
            symbol, "SWING", "WAIT - INSUFFICIENT DATA"
        )

    data["VolumeAvg20"] = (
        data["Volume"].shift(1).rolling(20).mean()
    )

    data = add_indicators(data).dropna()

    if len(data) < 2:
        return no_data(symbol, "SWING", "WAIT - INDICATORS")

    previous = data.iloc[-2]
    latest = data.iloc[-1]

    def buy(row):
        return (
            row["Close"] > row["EMA20"]
            and row["EMA20"] > row["EMA50"]
            and 52 <= row["RSI"] <= 67
            and row["Volume"] > 1.1 * row["VolumeAvg20"]
        )

    def sell(row):
        return (
            row["Close"] < row["EMA20"]
            and row["EMA20"] < row["EMA50"]
            and 33 <= row["RSI"] <= 48
        )

    signal = apply_confirmation(
        symbol,
        "SWING",
        buy(latest),
        buy(previous),
        sell(latest),
        sell(previous),
        latest.name.isoformat(),
        state,
    )

    result = {
        "symbol": symbol,
        "style": "SWING",
        "signal": signal,
        "price": float(latest["Close"]),
        "rsi": float(latest["RSI"]),
        "time": latest.name.isoformat(),
    }

    if signal in ["BUY", "SELL"]:
        levels = make_levels(
            float(latest["Close"]),
            float(latest["ATR"]),
            signal,
        )

        if levels:
            result.update(levels)
        else:
            result["signal"] = "WAIT - QTY BELOW 1"

    return result


def format_result(result):
    symbol = result["symbol"].replace(".NS", "")
    message = (
        f"[{result['style']}] {symbol} | {result['signal']}"
    )

    if "price" in result:
        message += f"\nPrice: Rs. {result['price']:.2f}"

    if result["signal"] in ["BUY", "SELL"]:
        message += (
            f"\nEntry: Rs. {result['entry']:.2f}"
            f"\nStop: Rs. {result['stop']:.2f}"
            f"\nTarget 1: Rs. {result['target1']:.2f}"
            f"\nTarget 2: Rs. {result['target2']:.2f}"
            f"\nQuantity: {result['quantity']}"
            f"\nEstimated risk: Rs. {result['planned_risk']:.2f}"
        )

    if "rsi" in result:
        message += f"\nRSI: {result['rsi']:.1f}"

    if "time" in result:
        message += f"\nCandle: {result['time']}"

    return message


def split_message(message, limit=3900):
    lines = message.split("\n")
    chunks = []
    current = ""

    for line in lines:
        candidate = current + ("\n" if current else "") + line

        if len(candidate) > limit and current:
            chunks.append(current)
            current = line
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


def send_telegram(message):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        raise RuntimeError("Telegram secrets are missing.")

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    for chunk in split_message(message):
        payload = urllib.parse.urlencode({
            "chat_id": chat_id,
            "text": chunk,
        }).encode("utf-8")

        request = urllib.request.Request(url, data=payload)

        try:
            with urllib.request.urlopen(
                request, timeout=25
            ) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

            if not result.get("ok"):
                raise RuntimeError("Telegram rejected a message.")

        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Telegram HTTP {e.code}: {error_body}"
            ) from e


def main():
    print("NIRAV STOCK SIGNALS V3")
    print("Scan time:", timestamp())
    print("Stocks:", len(STOCKS))
    print("Manual execution only. No orders placed.")

    state = load_state()

    # Two batch downloads instead of 100 individual requests.
    intraday_data = download_batch("5d", "5m")
    swing_data = download_batch("6mo", "1d")

    results = []

    for symbol in STOCKS:
        print("Scanning:", symbol)

        try:
            result = intraday_scan(
                symbol, intraday_data.get(symbol), state
            )
        except Exception as e:
            print(f"Intraday error {symbol}: {e}")
            result = no_data(symbol, "INTRADAY", "ERROR")

        results.append(result)

        try:
            result = swing_scan(
                symbol, swing_data.get(symbol), state
            )
        except Exception as e:
            print(f"Swing error {symbol}: {e}")
            result = no_data(symbol, "SWING", "ERROR")

        results.append(result)

    save_state(state)

    intraday_count = sum(
        1 for r in results if r["style"] == "INTRADAY"
    )

    swing_count = sum(
        1 for r in results if r["style"] == "SWING"
    )

    message = (
        "NIRAV STOCK SIGNALS - VERSION 3\n"
        f"Scan time: {timestamp()}\n"
        f"Universe: {len(STOCKS)} NIFTY 50 stocks\n"
        f"Intraday results: {intraday_count}\n"
        f"Swing results: {swing_count}\n"
        "Two completed candles required for confirmation.\n"
        "Experimental signals - manual execution only.\n"
        "No orders placed.\n"
        "SELL means review an existing holding only.\n"
        "Actual holdings are not connected.\n\n"
    )

    message += "\n\n".join(format_result(r) for r in results)

    message += (
        "\n\nRisk estimates are theoretical. "
        "They do not verify available Groww cash or margin. "
        "Yahoo Finance data may be delayed or incomplete."
    )

    print(message)
    send_telegram(message)

    print("Telegram notification sent.")


if __name__ == "__main__":
    main()
