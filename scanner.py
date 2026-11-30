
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

# NIRAV STOCK SIGNALS V4
# 50-stock scan | Intraday + Swing | Telegram alerts only
# Experimental decision support. Manual execution only. No orders placed.

IST = ZoneInfo("Asia/Kolkata")
MAX_TRADE_VALUE = 25000
MAX_RISK_PER_TRADE = 223
STATE_FILE = "scanner_state.json"
NIFTY_SYMBOL = "^NSEI"

STOCKS = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS",
    "AXISBANK.NS", "BAJAJ-AUTO.NS", "BAJAJFINSV.NS", "BAJFINANCE.NS",
    "BEL.NS", "BHARTIARTL.NS", "BSE.NS", "CIPLA.NS", "COALINDIA.NS",
    "DRREDDY.NS", "EICHERMOT.NS", "ETERNAL.NS", "GRASIM.NS",
    "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HINDALCO.NS",
    "HINDUNILVR.NS", "ICICIBANK.NS", "INDIGO.NS", "INFY.NS", "ITC.NS",
    "JIOFIN.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS", "M&M.NS",
    "MARUTI.NS", "MAXHEALTH.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS",
    "SHRIRAMFIN.NS", "SUNPHARMA.NS", "TATACONSUM.NS", "TATASTEEL.NS",
    "TCS.NS", "TECHM.NS", "TITAN.NS", "TMPV.NS", "TRENT.NS",
    "ULTRACEMCO.NS",
]


def now_ist():
    return datetime.now(IST)


def timestamp():
    return now_ist().strftime("%d-%m-%Y %H:%M:%S IST")


def load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            value = json.load(f)
            return value if isinstance(value, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(state):
    temporary = STATE_FILE + ".tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(temporary, STATE_FILE)


def extract_symbol_frame(data, symbol):
    if data is None or data.empty:
        return None

    if not isinstance(data.columns, pd.MultiIndex):
        if symbol == NIFTY_SYMBOL:
            frame = data.copy()
        else:
            return None
    else:
        frame = None
        level0 = data.columns.get_level_values(0)
        level1 = data.columns.get_level_values(1)
        if symbol in level0:
            frame = data[symbol].copy()
        elif symbol in level1:
            frame = data.xs(symbol, axis=1, level=1).copy()

        if frame is None:
            return None

    frame.columns = [str(c).title() for c in frame.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in frame.columns for c in needed):
        return None
    frame = frame[needed].dropna(subset=["Open", "High", "Low", "Close"])
    return frame.sort_index() if not frame.empty else None


def download_batch(period, interval):
    print(f"Downloading stock batch: {period}, {interval}")
    try:
        raw = yf.download(
            tickers=STOCKS, period=period, interval=interval,
            group_by="ticker", auto_adjust=True, threads=True,
            progress=False, timeout=45,
        )
        output = {}
        for symbol in STOCKS:
            try:
                frame = extract_symbol_frame(raw, symbol)
                if frame is not None and not frame.empty:
                    output[symbol] = frame
            except Exception as exc:
                print(f"{symbol}: extraction error: {exc}")
        print(f"Successfully downloaded {len(output)} of {len(STOCKS)} stocks.")
        missing = [s for s in STOCKS if s not in output]
        if missing:
            print("Missing stock data:", ", ".join(missing))
        return output
    except Exception as exc:
        print(f"Stock batch download failed: {exc}")
        return {}


def download_nifty_intraday():
    print("Downloading NIFTY 50 index data for market filter.")
    try:
        raw = yf.download(
            tickers=NIFTY_SYMBOL, period="5d", interval="5m",
            auto_adjust=True, progress=False, threads=False, timeout=30,
        )
        frame = extract_symbol_frame(raw, NIFTY_SYMBOL)
        if frame is None:
            print("NIFTY index data unavailable; intraday BUY/SELL signals disabled.")
            return None
        return frame
    except Exception as exc:
        print(f"NIFTY index download failed: {exc}")
        return None


def prepare_index(frame):
    frame = frame.copy()
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize("UTC")
    frame.index = frame.index.tz_convert(IST)
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame.sort_index()


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100)
    result = result.mask((avg_gain == 0) & (avg_loss > 0), 0)
    return result.fillna(50)


def add_indicators(frame):
    frame = frame.copy()
    for span in (9, 21, 20, 50, 12, 26):
        frame[f"EMA{span}"] = frame["Close"].ewm(span=span, adjust=False).mean()
    frame["RSI"] = calculate_rsi(frame["Close"])
    frame["MACD"] = frame["EMA12"] - frame["EMA26"]
    frame["MACD_SIGNAL"] = frame["MACD"].ewm(span=9, adjust=False).mean()
    frame["MACD_HIST"] = frame["MACD"] - frame["MACD_SIGNAL"]
    previous_close = frame["Close"].shift(1)
    true_range = pd.concat([
        frame["High"] - frame["Low"],
        (frame["High"] - previous_close).abs(),
        (frame["Low"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    frame["ATR"] = true_range.rolling(14).mean()
    return frame


def calculate_quantity(entry, stop):
    risk_per_share = abs(entry - stop)
    if not math.isfinite(risk_per_share) or risk_per_share <= 0 or entry <= 0:
        return 0
    risk_qty = math.floor(MAX_RISK_PER_TRADE / risk_per_share)
    value_qty = math.floor(MAX_TRADE_VALUE / entry)
    return max(0, min(risk_qty, value_qty))


def buy_levels(price, atr):
    if not math.isfinite(atr) or atr <= 0:
        return None
    distance = atr * 1.5
    stop = price - distance
    quantity = calculate_quantity(price, stop)
    if quantity < 1:
        return None
    return {
        "entry": price,
        "stop": stop,
        "target1": price + 2 * distance,
        "target2": price + 3 * distance,
        "quantity": quantity,
        "planned_risk": quantity * distance,
    }


def apply_confirmation(key, buy_now, buy_previous, sell_now, sell_previous,
                       candle_time, state):
    signal = "BUY" if buy_now and buy_previous else (
        "SELL" if sell_now and sell_previous else None
    )
    existing = state.get(key, {})

    if signal is None:
        if not buy_now and not sell_now:
            state.pop(key, None)
        return None

    if existing.get("signal") == signal:
        return None

    state[key] = {"signal": signal, "candle_time": candle_time}
    return signal


def nifty_intraday_bias(nifty_raw):
    if nifty_raw is None or nifty_raw.empty:
        return None, "NIFTY data unavailable"

    data = prepare_index(nifty_raw)
    current = now_ist()
    completed_before = pd.Timestamp(
        current.replace(second=0, microsecond=0)
    ).floor("5min")
    data = data[data.index + pd.Timedelta(minutes=5) <= completed_before]
    data = data[
        (data.index.time >= time(9, 15)) &
        (data.index.time <= time(15, 25)) &
        (data.index.date == current.date())
    ]
    if len(data) < 2:
        return None, "NIFTY has insufficient completed candles"

    typical = (data["High"] + data["Low"] + data["Close"]) / 3
    volume_sum = data["Volume"].cumsum().replace(0, np.nan)
    data["VWAP"] = (typical * data["Volume"]).cumsum() / volume_sum
    latest = data.iloc[-1]
    age = current - data.index[-1].to_pydatetime()
    if current.time() < time(15, 30) and age.total_seconds() > 15 * 60:
        return None, "NIFTY data is stale"

    if latest["Close"] > latest["VWAP"]:
        return "BUY", "NIFTY above VWAP"
    if latest["Close"] < latest["VWAP"]:
        return "SELL", "NIFTY below VWAP"
    return None, "NIFTY at VWAP"


def intraday_scan(symbol, raw, nifty_bias, state):
    if raw is None or raw.empty or nifty_bias is None:
        return None

    data = prepare_index(raw)
    current = now_ist()
    completed_before = pd.Timestamp(
        current.replace(second=0, microsecond=0)
    ).floor("5min")
    data = data[data.index + pd.Timedelta(minutes=5) <= completed_before]
    data = data[
        (data.index.time >= time(9, 15)) &
        (data.index.time <= time(15, 25)) &
        (data.index.date == current.date())
    ]
    if len(data) < 22:
        return None

    latest_time = data.index[-1]
    age = current - latest_time.to_pydatetime()
    if current.time() < time(15, 30) and age.total_seconds() > 15 * 60:
        return None

    typical = (data["High"] + data["Low"] + data["Close"]) / 3
    data["VWAP"] = (
        (typical * data["Volume"]).cumsum() /
        data["Volume"].cumsum().replace(0, np.nan)
    )
    data["VolumeAvg20"] = data["Volume"].shift(1).rolling(20).mean()
    data = add_indicators(data).dropna()
    if len(data) < 2:
        return None

    previous, latest = data.iloc[-2], data.iloc[-1]

    def buy(row):
        return (
            nifty_bias == "BUY" and
            row["Close"] > row["VWAP"] and
            row["EMA9"] > row["EMA21"] and
            row["Close"] > row["EMA9"] and
            55 <= row["RSI"] <= 68 and
            row["VolumeAvg20"] > 0 and
            row["Volume"] >= 1.5 * row["VolumeAvg20"]
        )

    def sell(row):
        return (
            nifty_bias == "SELL" and
            row["Close"] < row["VWAP"] and
            row["EMA9"] < row["EMA21"] and
            row["Close"] < row["EMA9"] and
            32 <= row["RSI"] <= 45 and
            row["VolumeAvg20"] > 0 and
            row["Volume"] >= 1.5 * row["VolumeAvg20"]
        )

    key = f"INTRADAY_{symbol}"
    signal = apply_confirmation(
        key, buy(latest), buy(previous), sell(latest), sell(previous),
        latest.name.isoformat(), state
    )
    if signal is None:
        return None

    result = {
        "symbol": symbol, "style": "INTRADAY", "signal": signal,
        "price": float(latest["Close"]), "rsi": float(latest["RSI"]),
        "time": latest.name.isoformat(), "nifty_bias": nifty_bias,
    }
    if signal == "BUY":
        levels = buy_levels(float(latest["Close"]), float(latest["ATR"]))
        if levels is None:
            state.pop(key, None)
            return None
        result.update(levels)
    return result


def swing_scan(symbol, raw, state):
    if raw is None or raw.empty:
        return None

    data = prepare_index(raw)
    current = now_ist()
    if current.time() < time(15, 30):
        data = data[data.index.date < current.date()]
    else:
        data = data[data.index.date <= current.date()]

    if len(data) < 55:
        return None
    if (current.date() - data.index[-1].date()).days > 7:
        return None

    data["VolumeAvg20"] = data["Volume"].shift(1).rolling(20).mean()
    data = add_indicators(data).dropna()
    if len(data) < 2:
        return None

    previous, latest = data.iloc[-2], data.iloc[-1]

    def buy(row):
        return (
            row["Close"] > row["EMA20"] and
            row["EMA20"] > row["EMA50"] and
            55 <= row["RSI"] <= 68 and
            row["VolumeAvg20"] > 0 and
            row["Volume"] >= 1.3 * row["VolumeAvg20"] and
            row["MACD_HIST"] > 0
        )

    def sell(row):
        return (
            row["Close"] < row["EMA20"] and
            row["EMA20"] < row["EMA50"] and
            32 <= row["RSI"] <= 45 and
            row["VolumeAvg20"] > 0 and
            row["Volume"] >= 1.3 * row["VolumeAvg20"] and
            row["MACD_HIST"] < 0
        )

    key = f"SWING_{symbol}"
    signal = apply_confirmation(
        key, buy(latest), buy(previous), sell(latest), sell(previous),
        latest.name.isoformat(), state
    )
    if signal is None:
        return None

    result = {
        "symbol": symbol, "style": "SWING", "signal": signal,
        "price": float(latest["Close"]), "rsi": float(latest["RSI"]),
        "time": latest.name.isoformat(),
    }
    if signal == "BUY":
        levels = buy_levels(float(latest["Close"]), float(latest["ATR"]))
        if levels is None:
            state.pop(key, None)
            return None
        result.update(levels)
    return result


def format_result(result):
    symbol = result["symbol"].replace(".NS", "")
    lines = [
        f"{'🟢 BUY' if result['signal'] == 'BUY' else '🔴 SELL - EXIT REVIEW'}",
        f"{symbol} | {result['style']}",
        f"Price: Rs. {result['price']:.2f}",
    ]
    if result["signal"] == "BUY":
        lines.extend([
            f"Entry: Rs. {result['entry']:.2f}",
            f"Stop-loss: Rs. {result['stop']:.2f}",
            f"Target 1 (2R): Rs. {result['target1']:.2f}",
            f"Target 2 (3R): Rs. {result['target2']:.2f}",
            f"Indicative quantity: {result['quantity']}",
            f"Estimated planned risk: Rs. {result['planned_risk']:.2f}",
        ])
    else:
        lines.append("Review an existing delivery holding only; no short selling.")
        lines.append("Actual holding quantity is not connected or verified.")
    lines.append(f"RSI: {result['rsi']:.1f}")
    lines.append(f"Completed candle: {result['time']}")
    if "nifty_bias" in result:
        lines.append(f"Market filter: {result['nifty_bias']}")
    return "\n".join(lines)


def split_message(message, limit=3900):
    lines, chunks, current = message.split("\n"), [], ""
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
            "chat_id": chat_id, "text": chunk
        }).encode("utf-8")
        request = urllib.request.Request(url, data=payload)
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                result = json.loads(response.read().decode("utf-8"))
            if not result.get("ok"):
                raise RuntimeError("Telegram rejected a message.")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Telegram HTTP {exc.code}: {body}") from exc


def main():
    print("NIRAV STOCK SIGNALS V4")
    print("Scan time:", timestamp())
    print("Stock universe:", len(STOCKS))
    print("Manual execution only. No orders placed.")

    state = load_state()
    intraday_data = download_batch("5d", "5m")
    swing_data = download_batch("6mo", "1d")
    nifty_raw = download_nifty_intraday()
    nifty_bias, nifty_reason = nifty_intraday_bias(nifty_raw)
    print("NIFTY intraday filter:", nifty_reason)

    alerts = []
    for symbol in STOCKS:
        try:
            alert = intraday_scan(
                symbol, intraday_data.get(symbol), nifty_bias, state
            )
            if alert:
                alerts.append(alert)
        except Exception as exc:
            print(f"Intraday scan error {symbol}: {exc}")

        try:
            alert = swing_scan(symbol, swing_data.get(symbol), state)
            if alert:
                alerts.append(alert)
        except Exception as exc:
            print(f"Swing scan error {symbol}: {exc}")

    save_state(state)

    header = (
        "NIRAV STOCK SIGNALS V4\n"
        f"Scan time: {timestamp()}\n"
        f"Universe: {len(STOCKS)} configured stocks\n"
        "Only confirmed qualifying signals are shown.\n"
        "Two completed candles required for each signal.\n"
        "SELL = exit review of an existing holding only.\n"
        "No holdings connection. No orders placed.\n"
        "Experimental signals; verify data and conditions manually.\n"
    )

    if alerts:
        sections = []
        for alert in alerts:
            sections.append(format_result(alert))
        message = header + "\n\n--------------------\n\n".join(sections)
    else:
        message = header + "\nNo valid confirmed BUY or SELL exit-review signals on this scan."

    message += (
        "\n\nRisk/quantity estimates are theoretical and do not check "
        "Groww cash, collateral, margin, holdings, or available funds. "
        "Yahoo Finance data can be delayed, incomplete, or incorrect. "
        "This scanner is not backtested or a guarantee of performance."
    )

    print(message)
    send_telegram(message)
    print("Telegram notification sent.")


if __name__ == "__main__":
    main()
