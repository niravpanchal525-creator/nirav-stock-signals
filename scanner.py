
import os
import json
import math
import urllib.request
import urllib.parse
from datetime import datetime, timedelta, time
from zoneinfo import ZoneInfo

import pandas as pd
import numpy as np
import yfinance as yf

# ==========================================
# NIRAV STOCK SIGNALS V2
# Experimental signals - manual execution only
# ==========================================

IST = ZoneInfo("Asia/Kolkata")

MAX_TRADE_VALUE = 25000
MAX_RISK_PER_TRADE = 223

STOCKS = [
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "INFY.NS",
    "TCS.NS",
]

STATE_FILE = "scanner_state.json"


def now_ist():
    return datetime.now(IST)


def load_state():
    try:
        with open(STATE_FILE, "r") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(state):
    temp_file = STATE_FILE + ".tmp"
    with open(temp_file, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(temp_file, STATE_FILE)


def india_timestamp():
    return now_ist().strftime("%d-%m-%Y %H:%M:%S IST")


def download_data(symbol, period, interval):
    try:
        data = yf.download(
            symbol,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            threads=False,
        )

        if data is None or data.empty:
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required = ["Open", "High", "Low", "Close", "Volume"]
        if not all(col in data.columns for col in required):
            return None

        data = data[required].copy()
        data = data.dropna(subset=["Open", "High", "Low", "Close"])
        data = data[~data.index.duplicated(keep="last")]
        data = data.sort_index()

        return data if not data.empty else None

    except Exception as e:
        print(f"{symbol}: Download error: {e}")
        return None


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    return rsi.fillna(50)


def add_indicators(data):
    data = data.copy()

    data["EMA9"] = data["Close"].ewm(span=9, adjust=False).mean()
    data["EMA21"] = data["Close"].ewm(span=21, adjust=False).mean()
    data["EMA20"] = data["Close"].ewm(span=20, adjust=False).mean()
    data["EMA50"] = data["Close"].ewm(span=50, adjust=False).mean()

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

    risk_quantity = math.floor(
        MAX_RISK_PER_TRADE / risk_per_share
    )

    allocation_quantity = math.floor(
        MAX_TRADE_VALUE / entry
    )

    return max(0, min(risk_quantity, allocation_quantity))


def make_levels(price, atr, action):
    if not math.isfinite(atr) or atr <= 0:
        return None

    risk_distance = atr * 1.5

    if action == "BUY":
        entry = price
        stop = entry - risk_distance
        target1 = entry + (2 * risk_distance)
        target2 = entry + (3 * risk_distance)
    else:
        entry = price
        stop = entry + risk_distance
        target1 = entry - (2 * risk_distance)
        target2 = entry - (3 * risk_distance)

    quantity = calculate_quantity(entry, stop)

    if quantity < 1:
        return None

    return {
        "entry": entry,
        "stop": stop,
        "target1": target1,
        "target2": target2,
        "quantity": quantity,
        "planned_risk": quantity * risk_distance,
    }


def apply_confirmation(
    symbol, style, latest_buy, previous_buy,
    latest_sell, previous_sell, candle_time, state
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

    if (
        existing.get("signal") == signal
        and existing.get("candle_time") == candle_time
    ):
        return "WAIT - SAME CANDLE"

    if existing.get("signal") == signal:
        return "WAIT - ALREADY ALERTED"

    state[key] = {
        "signal": signal,
        "candle_time": candle_time,
    }

    return signal


def format_symbol(symbol):
    return symbol.replace(".NS", "")


def intraday_scan(symbol, state):
    data = download_data(symbol, "5d", "5m")

    if data is None:
        return {
            "symbol": symbol,
            "style": "INTRADAY",
            "signal": "NO DATA",
        }

    current_time = now_ist()

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")

    data.index = data.index.tz_convert(IST)

    # Exclude candles that have not completed.
    completed_before = pd.Timestamp(
        current_time.replace(second=0, microsecond=0)
    ).floor("5min")

    data = data[data.index + pd.Timedelta(minutes=5) <= completed_before]

    # Keep regular NSE trading session only.
    data = data[
        (data.index.time >= time(9, 15))
        & (data.index.time <= time(15, 25))
    ]

    today = data[data.index.date == current_time.date()].copy()

    if len(today) < 22:
        return {
            "symbol": symbol,
            "style": "INTRADAY",
            "signal": "WAIT - INSUFFICIENT DATA",
        }

    typical_price = (
        today["High"] + today["Low"] + today["Close"]
    ) / 3

    volume_sum = today["Volume"].sum()

    if volume_sum <= 0:
        return {
            "symbol": symbol,
            "style": "INTRADAY",
            "signal": "WAIT - NO VOLUME",
        }

    today["VWAP"] = (
        (typical_price * today["Volume"]).cumsum()
        / today["Volume"].cumsum().replace(0, np.nan)
    )

    today["VolumeAvg20"] = (
        today["Volume"].shift(1).rolling(20).mean()
    )

    today = add_indicators(today)
    today = today.dropna()

    if len(today) < 2:
        return {
            "symbol": symbol,
            "style": "INTRADAY",
            "signal": "WAIT - INDICATORS",
        }

    previous = today.iloc[-2]
    latest = today.iloc[-1]

    def buy_condition(row):
        return (
            row["Close"] > row["VWAP"]
            and row["EMA9"] > row["EMA21"]
            and row["Close"] > row["EMA9"]
            and 55 <= row["RSI"] <= 68
            and row["Volume"] > 1.3 * row["VolumeAvg20"]
        )

    def sell_condition(row):
        return (
            row["Close"] < row["VWAP"]
            and row["EMA9"] < row["EMA21"]
            and row["Close"] < row["EMA9"]
            and 32 <= row["RSI"] <= 45
            and row["Volume"] > 1.3 * row["VolumeAvg20"]
        )

    latest_buy = buy_condition(latest)
    previous_buy = buy_condition(previous)

    latest_sell = sell_condition(latest)
    previous_sell = sell_condition(previous)

    candle_time = latest.name.isoformat()

    signal = apply_confirmation(
        symbol,
        "INTRADAY",
        latest_buy,
        previous_buy,
        latest_sell,
        previous_sell,
        candle_time,
        state,
    )

    result = {
        "symbol": symbol,
        "style": "INTRADAY",
        "signal": signal,
        "price": float(latest["Close"]),
        "rsi": float(latest["RSI"]),
        "time": candle_time,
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


def swing_scan(symbol, state):
    data = download_data(symbol, "6mo", "1d")

    if data is None:
        return {
            "symbol": symbol,
            "style": "SWING",
            "signal": "NO DATA",
        }

    current_time = now_ist()

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")

    data.index = data.index.tz_convert(IST)

    # Exclude today's incomplete daily candle before market close.
    if current_time.time() < time(15, 30):
        data = data[data.index.date < current_time.date()]

    if len(data) < 55:
        return {
            "symbol": symbol,
            "style": "SWING",
            "signal": "WAIT - INSUFFICIENT DATA",
        }

    data = add_indicators(data)

    data["VolumeAvg20"] = (
        data["Volume"].shift(1).rolling(20).mean()
    )

    data = data.dropna()

    if len(data) < 2:
        return {
            "symbol": symbol,
            "style": "SWING",
            "signal": "WAIT - INDICATORS",
        }

    previous = data.iloc[-2]
    latest = data.iloc[-1]

    def buy_condition(row):
        return (
            row["Close"] > row["EMA20"]
            and row["EMA20"] > row["EMA50"]
            and 52 <= row["RSI"] <= 67
            and row["Volume"] > 1.1 * row["VolumeAvg20"]
        )

    def sell_condition(row):
        return (
            row["Close"] < row["EMA20"]
            and row["EMA20"] < row["EMA50"]
            and 33 <= row["RSI"] <= 48
        )

    latest_buy = buy_condition(latest)
    previous_buy = buy_condition(previous)

    latest_sell = sell_condition(latest)
    previous_sell = sell_condition(previous)

    candle_time = latest.name.isoformat()

    signal = apply_confirmation(
        symbol,
        "SWING",
        latest_buy,
        previous_buy,
        latest_sell,
        previous_sell,
        candle_time,
        state,
    )

    result = {
        "symbol": symbol,
        "style": "SWING",
        "signal": signal,
        "price": float(latest["Close"]),
        "rsi": float(latest["RSI"]),
        "time": candle_time,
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
    symbol = format_symbol(result["symbol"])
    style = result["style"]
    signal = result["signal"]

    message = f"{symbol} | {signal}"

    if "price" in result:
        message += f"\nPrice: Rs. {result['price']:.2f}"

    if signal in ["BUY", "SELL"] and "quantity" in result:
        message += (
            f"\nEntry: Rs. {result['entry']:.2f}"
            f"\nStop Loss: Rs. {result['stop']:.2f}"
            f"\nTarget 1: Rs. {result['target1']:.2f}"
            f"\nTarget 2: Rs. {result['target2']:.2f}"
            f"\nQuantity: {result['quantity']}"
            f"\nEstimated risk: Rs. {result['planned_risk']:.2f}"
        )

    if "rsi" in result:
        message += f"\nRSI: {result['rsi']:.1f}"

    if "time" in result:
        message += f"\nCandle: {result['time']}"

    return f"[{style}] {message}"


def send_telegram(message):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        raise RuntimeError("Telegram secrets are missing.")

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    payload = urllib.parse.urlencode({
        "chat_id": chat_id,
        "text": message,
    }).encode("utf-8")

    request = urllib.request.Request(url, data=payload)

    with urllib.request.urlopen(request, timeout=20) as response:
        result = json.loads(response.read().decode("utf-8"))

    if not result.get("ok"):
        raise RuntimeError("Telegram API did not confirm message delivery.")


def main():
    print("NIRAV STOCK SIGNALS V2")
    print("Scan time:", india_timestamp())
    print("Experimental signals - manual execution only")
    print("No orders will be placed.")

    state = load_state()
    results = []

    for symbol in STOCKS:
        print("Scanning intraday:", symbol)

        try:
            results.append(intraday_scan(symbol, state))
        except Exception as e:
            print(f"Intraday error {symbol}: {e}")
            results.append({
                "symbol": symbol,
                "style": "INTRADAY",
                "signal": "ERROR",
            })

        print("Scanning swing:", symbol)

        try:
            results.append(swing_scan(symbol, state))
        except Exception as e:
            print(f"Swing error {symbol}: {e}")
            results.append({
                "symbol": symbol,
                "style": "SWING",
                "signal": "ERROR",
            })

    # Save state before sending notifications.
    save_state(state)

    message = (
        "NIRAV STOCK SIGNALS - VERSION 2\n"
        f"Scan time: {india_timestamp()}\n"
        "Experimental technical signals\n"
        "Manual execution only. No orders placed.\n"
        "Confirmation: two consecutive completed candles.\n"
        "SELL means review an existing holding only.\n"
        "Scanner does not verify your actual holdings.\n\n"
    )

    message += "\n".join(format_result(r) for r in results)

    message += (
        "\n\nRisk limits are theoretical calculations, "
        "not verified available funds or guaranteed losses."
    )

    print(message)
    send_telegram(message)
    print("Telegram notification sent.")


if __name__ == "__main__":
    main()
