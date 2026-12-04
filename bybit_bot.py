import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone

import ccxt.async_support as ccxt
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator


# ========================= НАСТРОЙКИ =========================

TELEGRAM_TOKEN = "9095061030:AAEEiokdSbf_qGUWY3URQ9zjh5xzMZ4Nv78"
USER_CHAT_ID = "653397571"

DEPOSIT_USDT = 1000.0
RISK_PERCENT = 1.0
REWARD_RISK = 3.0

TIMEFRAME = "1h"
CONFIRM_TIMEFRAME = "5m"
MONITOR_TIMEFRAME = "5m"

SCAN_INTERVAL_SECONDS = 90
MONITOR_INTERVAL_SECONDS = 30
CANDLE_LIMIT = 260

# Сколько времени после закрытия 1H-свечи разрешено ждать подтверждение.
CONFIRM_WINDOW_MINUTES = 30

# Фильтры. Это стартовые значения, их нужно проверять на истории.
MIN_STOP_PERCENT = 0.20
MAX_STOP_PERCENT = 2.50
MAX_EMA_EXTENSION_ATR = 1.80
LARGE_CANDLE_ATR = 1.50
EXTREME_RSI_LOW = 25
EXTREME_RSI_HIGH = 75

STATE_FILE = "trading_history.json"
LOG_FILE = "trading_bot.log"

SYMBOLS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT",
    "XRP/USDT:USDT", "ADA/USDT:USDT", "LINK/USDT:USDT",
    "DOT/USDT:USDT", "MATIC/USDT:USDT", "UNI/USDT:USDT",
    "AVAX/USDT:USDT", "LTC/USDT:USDT", "ATOM/USDT:USDT",
    "XLM/USDT:USDT", "TRX/USDT:USDT", "BCH/USDT:USDT",
    "TON/USDT:USDT", "SUI/USDT:USDT", "APT/USDT:USDT",
    "OP/USDT:USDT", "ARB/USDT:USDT", "NEAR/USDT:USDT",
    "INJ/USDT:USDT", "TIA/USDT:USDT", "RNDR/USDT:USDT",
    "FET/USDT:USDT", "STX/USDT:USDT", "IMX/USDT:USDT",
    "FIL/USDT:USDT", "LDO/USDT:USDT", "WIF/USDT:USDT"
]

# ========================= ЖУРНАЛ =========================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)


def utc_now_ms():
    return int(time.time() * 1000)


def iso_time(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def load_state():
    default = {"active": [], "history": [], "processed": [], "candidates": []}
    if not os.path.exists(STATE_FILE):
        return default
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        for key in default:
            if key not in data or not isinstance(data[key], list):
                data[key] = []
        return data
    except Exception as exc:
        # Не перезаписываем повреждённый файл: делаем резервную копию.
        backup = STATE_FILE + ".broken_" + str(int(time.time()))
        try:
            os.replace(STATE_FILE, backup)
            logging.error("Файл состояния повреждён. Сохранена копия: %s", backup)
        except Exception:
            logging.exception("Не удалось сохранить повреждённый файл состояния.")
        logging.error("Ошибка чтения состояния: %s", exc)
        return default


def save_state():
    temp_file = STATE_FILE + ".tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(STATE, f, ensure_ascii=False, indent=2)
    os.replace(temp_file, STATE_FILE)


STATE = load_state()


# ========================= TELEGRAM =========================

async def telegram_send(text):
    if (not TELEGRAM_TOKEN or "ВСТАВЬ" in TELEGRAM_TOKEN or
            not USER_CHAT_ID or "ВСТАВЬ" in USER_CHAT_ID):
        logging.warning("Telegram не настроен: заполните токен и chat ID в начале файла.")
        return False

    import urllib.parse
    import urllib.request

    url = "https://api.telegram.org/bot{}/sendMessage".format(TELEGRAM_TOKEN)
    payload = urllib.parse.urlencode({
        "chat_id": USER_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": "true"
    }).encode("utf-8")

    def send_blocking():
        req = urllib.request.Request(url, data=payload)
        with urllib.request.urlopen(req, timeout=15) as response:
            result = json.loads(response.read().decode("utf-8"))
            return bool(result.get("ok"))

    for attempt in range(3):
        try:
            ok = await asyncio.to_thread(send_blocking)
            if ok:
                return True
        except Exception as exc:
            logging.warning("Telegram: попытка %s не удалась: %s", attempt + 1, exc)
            await asyncio.sleep(2 * (attempt + 1))
    return False


async def retry_unsent_alerts():
    changed = False
    for trade in list(STATE["active"]):
        if not trade.get("telegram_sent", False):
            ok = await telegram_send(format_signal_message(trade))
            if ok:
                trade["telegram_sent"] = True
                changed = True
    if changed:
        save_state()


# ========================= РЫНОЧНЫЕ ДАННЫЕ =========================

def candles_to_df(rows):
    df = pd.DataFrame(rows, columns=[
        "timestamp", "open", "high", "low", "close", "volume"
    ])
    if df.empty:
        return df
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna().reset_index(drop=True)


async def fetch_df(exchange, symbol, timeframe, limit=CANDLE_LIMIT, since=None):
    rows = await exchange.fetch_ohlcv(
        symbol, timeframe=timeframe, limit=limit, since=since
    )
    df = candles_to_df(rows)
    if df.empty:
        return df

    # Убираем текущую незакрытую свечу. Время закрытия равно open + длительность.
    duration = 60 * 60 * 1000 if timeframe == "1h" else 5 * 60 * 1000
    now = utc_now_ms()
    df = df[df["timestamp"] + duration <= now].copy()
    return df.reset_index(drop=True)


def add_indicators(df):
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    d["ema100"] = d["close"].ewm(span=100, adjust=False).mean()
    d["ema200"] = d["close"].ewm(span=200, adjust=False).mean()
    d["rsi"] = RSIIndicator(d["close"], window=14).rsi()

    prev_close = d["close"].shift(1)
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - prev_close).abs(),
        (d["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    d["volume_avg"] = d["volume"].rolling(20).mean()
    return d


# ========================= АНАЛИЗ 1H =========================

def candle_parts(row):
    body = abs(float(row["close"]) - float(row["open"]))
    full = max(float(row["high"]) - float(row["low"]), 1e-12)
    upper = float(row["high"]) - max(float(row["open"]), float(row["close"]))
    lower = min(float(row["open"]), float(row["close"])) - float(row["low"])
    return body, full, upper, lower


def detect_simple_patterns(df):
    """Небольшой набор объективных паттернов по последним закрытым свечам."""
    if len(df) < 30:
        return []

    x = df.iloc[-12:].reset_index(drop=True)
    found = []

    # Пробой локального диапазона.
    prior_high = float(x.iloc[:-1]["high"].max())
    prior_low = float(x.iloc[:-1]["low"].min())
    last = x.iloc[-1]

    if float(last["close"]) > prior_high:
        found.append(("LONG", "Пробой локального максимума", float(x.iloc[:-1]["low"].tail(5).min())))
    if float(last["close"]) < prior_low:
        found.append(("SHORT", "Пробой локального минимума", float(x.iloc[:-1]["high"].tail(5).max())))

    # Двойная вершина / двойное дно с допуском 0.6%.
    highs = x["high"].to_numpy(dtype=float)
    lows = x["low"].to_numpy(dtype=float)
    peak_idx = [i for i in range(2, len(x) - 2)
                if highs[i] > max(highs[i-2:i]) and highs[i] >= max(highs[i+1:i+3])]
    trough_idx = [i for i in range(2, len(x) - 2)
                  if lows[i] < min(lows[i-2:i]) and lows[i] <= min(lows[i+1:i+3])]

    if len(peak_idx) >= 2:
        a, b = peak_idx[-2], peak_idx[-1]
        if b - a >= 3 and abs(highs[a] - highs[b]) / max(highs[a], highs[b]) <= 0.006:
            neckline = float(x.iloc[a:b+1]["low"].min())
            if float(last["close"]) < neckline:
                found.append(("SHORT", "Двойная вершина с пробоем шеи", float(max(highs[a], highs[b]))))

    if len(trough_idx) >= 2:
        a, b = trough_idx[-2], trough_idx[-1]
        if b - a >= 3 and abs(lows[a] - lows[b]) / max(abs(lows[a]), abs(lows[b]), 1e-12) <= 0.006:
            neckline = float(x.iloc[a:b+1]["high"].max())
            if float(last["close"]) > neckline:
                found.append(("LONG", "Двойное дно с пробоем шеи", float(min(lows[a], lows[b]))))

    return found


def analyze_market(df):
    if len(df) < 210:
        return None

    d = add_indicators(df)
    row = d.iloc[-1]
    prev = d.iloc[-2]

    values = [row["ema50"], row["ema100"], row["ema200"], row["rsi"], row["atr"]]
    if any(pd.isna(v) for v in values) or float(row["atr"]) <= 0:
        return None

    close = float(row["close"])
    atr = float(row["atr"])
    rsi = float(row["rsi"])
    volume_ok = (
        not pd.isna(row["volume_avg"]) and
        float(row["volume_avg"]) > 0 and
        float(row["volume"]) >= float(row["volume_avg"]) * 1.10
    )

    bullish_trend = close > float(row["ema200"]) and float(row["ema50"]) > float(row["ema100"])
    bearish_trend = close < float(row["ema200"]) and float(row["ema50"]) < float(row["ema100"])

    candidates = detect_simple_patterns(d)
    selected = None

    # Приоритет — согласованный тренд; паттерн должен совпадать с направлением.
    for direction, pattern, pattern_stop in candidates:
        if direction == "LONG" and bullish_trend:
            selected = (direction, pattern, pattern_stop)
            break
        if direction == "SHORT" and bearish_trend:
            selected = (direction, pattern, pattern_stop)
            break

    # Если паттерн не обнаружен, допускается трендовый откат и возобновление.
    if selected is None:
        if bullish_trend and close > float(row["ema50"]) and float(prev["close"]) <= float(prev["ema20"]) and close > float(row["ema20"]):
            selected = ("LONG", "Откат к EMA20 и возобновление роста", float(d.iloc[-4:]["low"].min()))
        elif bearish_trend and close < float(row["ema50"]) and float(prev["close"]) >= float(prev["ema20"]) and close < float(row["ema20"]):
            selected = ("SHORT", "Откат к EMA20 и возобновление снижения", float(d.iloc[-4:]["high"].max()))

    if selected is None:
        return None

    direction, pattern, pattern_stop = selected

    # Не входить вслед за чрезмерно растянутым движением относительно EMA50.
    extension = abs(close - float(row["ema50"])) / atr
    if extension > MAX_EMA_EXTENSION_ATR:
        return None

    body, full, upper, lower = candle_parts(row)
    body_atr = body / atr

    # Не догонять импульсную свечу в её направлении.
    if direction == "SHORT":
        if (close < float(row["ema50"]) - 0.8 * atr and body_atr >= LARGE_CANDLE_ATR):
            return None
        if rsi <= EXTREME_RSI_LOW:
            return None
        if lower / full > 0.45 and rsi < 42:
            return None
    else:
        if (close > float(row["ema50"]) + 0.8 * atr and body_atr >= LARGE_CANDLE_ATR):
            return None
        if rsi >= EXTREME_RSI_HIGH:
            return None
        if upper / full > 0.45 and rsi > 58:
            return None

    # Фильтр объёма — не обязательный, но слабый объём снижает качество.
    if not volume_ok:
        return None

    return {
        "direction": direction,
        "pattern": pattern,
        "pattern_stop": float(pattern_stop),
        "hour_close": close,
        "hour_timestamp": int(row["timestamp"]),
        "hour_rsi": rsi,
        "hour_atr": atr
    }


# ========================= ПОДТВЕРЖДЕНИЕ 5M =========================

def confirm_direction(df5, candidate):
    if len(df5) < 3:
        return None

    d = add_indicators(df5)
    last = d.iloc[-1]
    prev = d.iloc[-2]

    # Свеча 5m должна закрыться после закрытия сигнального часа.
    hour_close_time = candidate["hour_timestamp"] + 60 * 60 * 1000
    if int(last["timestamp"]) < hour_close_time:
        return None

    age_minutes = (int(last["timestamp"]) + 5 * 60 * 1000 - hour_close_time) / 60000
    if age_minutes < 0 or age_minutes > CONFIRM_WINDOW_MINUTES:
        return "EXPIRED"

    close = float(last["close"])
    prev_close = float(prev["close"])
    body, full, upper, lower = candle_parts(last)

    if candidate["direction"] == "LONG":
        # Более строгий триггер: закрытие выше максимума предыдущей 5m свечи
        # либо бычья свеча с ростом закрытия и без выраженной верхней тени.
        breakout = close > float(prev["high"])
        momentum = close > float(last["open"]) and close > prev_close and upper / full < 0.40
        if breakout or momentum:
            return {
                "entry": close,
                "confirm_timestamp": int(last["timestamp"]),
                "confirm_reason": "5m подтвердил движение вверх"
            }
    else:
        breakout = close < float(prev["low"])
        momentum = close < float(last["open"]) and close < prev_close and lower / full < 0.40
        if breakout or momentum:
            return {
                "entry": close,
                "confirm_timestamp": int(last["timestamp"]),
                "confirm_reason": "5m подтвердил движение вниз"
            }

    return None


# ========================= СОЗДАНИЕ СИГНАЛА =========================

def make_trade(symbol, candidate, confirmation):
    entry = float(confirmation["entry"])
    pattern_stop = float(candidate["pattern_stop"])
    atr = float(candidate["hour_atr"])

    # Стоп не ставим на неправильной стороне цены. Дополнительный запас — 0.15 ATR.
    if candidate["direction"] == "LONG":
        stop = min(pattern_stop, entry - 0.15 * atr)
        if stop >= entry:
            return None
        risk_distance = entry - stop
        take = entry + risk_distance * REWARD_RISK
    else:
        stop = max(pattern_stop, entry + 0.15 * atr)
        if stop <= entry:
            return None
        risk_distance = stop - entry
        take = entry - risk_distance * REWARD_RISK

    stop_percent = risk_distance / entry * 100
    if stop_percent < MIN_STOP_PERCENT or stop_percent > MAX_STOP_PERCENT:
        logging.info("%s: стоп %.3f%% вне допустимого диапазона — пропуск.", symbol, stop_percent)
        return None

    risk_money = DEPOSIT_USDT * RISK_PERCENT / 100
    estimated_qty = risk_money / risk_distance

    return {
        "id": "{}_{}".format(symbol, candidate["hour_timestamp"]),
        "symbol": symbol,
        "direction": candidate["direction"],
        "pattern": candidate["pattern"],
        "entry": entry,
        "stop": stop,
        "take": take,
        "risk_distance": risk_distance,
        "stop_percent": stop_percent,
        "risk_money": risk_money,
        "estimated_qty": estimated_qty,
        "reward_risk": REWARD_RISK,
        "created_at": utc_now_ms(),
        "confirm_timestamp": confirmation["confirm_timestamp"],
        "confirm_reason": confirmation["confirm_reason"],
        "status": "ACTIVE",
        "last_checked": confirmation["confirm_timestamp"],
        "telegram_sent": False
    }


def format_signal_message(trade):
    arrow = "🟢" if trade["direction"] == "LONG" else "🔴"
    return (
        "{} <b>{} {} — СИГНАЛ</b>\n"
        "Паттерн: {}\n"
        "Вход: <code>{:.8g}</code>\n"
        "Stop Loss: <code>{:.8g}</code>\n"
        "Take Profit: <code>{:.8g}</code>\n"
        "Соотношение риск/прибыль: 1:{:.1f}\n"
        "Риск по настройке: {:.2f} USDT ({:.2f}%)\n"
        "Ориентировочный объём: {:.6g} контрактных единиц\n"
        "Стоп от входа: {:.3f}%\n"
        "Подтверждение: {}\n"
        "Время: {}\n\n"
        "<i>Сигнал аналитический. Ордер не выставлен. Объём приблизительный; "
        "проверьте спецификацию контракта, комиссии и проскальзывание.</i>"
    ).format(
        arrow, trade["symbol"], trade["direction"], trade["pattern"],
        trade["entry"], trade["stop"], trade["take"], trade["reward_risk"],
        trade["risk_money"], RISK_PERCENT, trade["estimated_qty"],
        trade["stop_percent"], trade["confirm_reason"], iso_time(trade["created_at"])
    )


def already_active(symbol):
    return any(t.get("symbol") == symbol and t.get("status") == "ACTIVE"
               for t in STATE["active"])


# ========================= МОНИТОРИНГ СИГНАЛОВ =========================

async def monitor_one_trade(exchange, trade):
    try:
        since = int(trade.get("last_checked", trade["confirm_timestamp"])) + 1
        rows = await exchange.fetch_ohlcv(
            trade["symbol"], timeframe=MONITOR_TIMEFRAME,
            since=since, limit=100
        )
        df = candles_to_df(rows)
        if df.empty:
            return

        now = utc_now_ms()
        closed = df[df["timestamp"] + 5 * 60 * 1000 <= now].copy()
        closed = closed[closed["timestamp"] > int(trade.get("last_checked", 0))]

        for _, candle in closed.iterrows():
            high = float(candle["high"])
            low = float(candle["low"])
            hit_stop = False
            hit_take = False

            if trade["direction"] == "LONG":
                hit_stop = low <= float(trade["stop"])
                hit_take = high >= float(trade["take"])
            else:
                hit_stop = high >= float(trade["stop"])
                hit_take = low <= float(trade["take"])

            # Если обе цены задеты внутри одной 5m свечи, считаем консервативно SL.
            if hit_stop or hit_take:
                if hit_stop:
                    result = "SL"
                    pnl_r = -1.0
                    result_text = "🔴 <b>STOP LOSS</b>"
                else:
                    result = "TP"
                    pnl_r = float(trade["reward_risk"])
                    result_text = "🟢 <b>TAKE PROFIT</b>"

                trade["status"] = result
                trade["result"] = result
                trade["pnl_r"] = pnl_r
                trade["closed_at"] = int(candle["timestamp"]) + 5 * 60 * 1000
                trade["exit_candle_note"] = (
                    "Если SL и TP могли быть достигнуты внутри одной свечи, "
                    "результат консервативно засчитан как SL."
                )
                STATE["history"].append(trade.copy())
                STATE["active"].remove(trade)
                save_state()

                msg = (
                    "{}\n<b>{} {}</b>\n"
                    "Вход: <code>{:.8g}</code>\n"
                    "SL: <code>{:.8g}</code> | TP: <code>{:.8g}</code>\n"
                    "Результат: {} ({:+.1f}R)\n"
                    "Закрытие: {}"
                ).format(
                    result_text, trade["symbol"], trade["direction"],
                    trade["entry"], trade["stop"], trade["take"],
                    result, pnl_r, iso_time(trade["closed_at"])
                )
                await telegram_send(msg)
                return

            trade["last_checked"] = int(candle["timestamp"])
        save_state()

    except Exception as exc:
        logging.warning("Ошибка мониторинга %s: %s", trade["symbol"], exc)


async def monitor_trades(exchange):
    for trade in list(STATE["active"]):
        await monitor_one_trade(exchange, trade)


# ========================= СКАНИРОВАНИЕ РЫНКА =========================

async def scan_symbol(exchange, symbol):
    try:
        df1 = await fetch_df(exchange, symbol, TIMEFRAME, CANDLE_LIMIT)
        if len(df1) < 210:
            return

        candidate = analyze_market(df1)
        if candidate is None:
            return

        candidate_id = "{}_{}".format(symbol, candidate["hour_timestamp"])
        if candidate_id in STATE["processed"]:
            return
        if already_active(symbol):
            STATE["processed"].append(candidate_id)
            save_state()
            return

        # Запоминаем часовой кандидат ровно один раз.
        saved = next((c for c in STATE["candidates"] if c.get("id") == candidate_id), None)
        if saved is None:
            candidate["id"] = candidate_id
            candidate["symbol"] = symbol
            candidate["expires_at"] = (
                candidate["hour_timestamp"] + 60 * 60 * 1000 +
                CONFIRM_WINDOW_MINUTES * 60 * 1000
            )
            STATE["candidates"].append(candidate)
            save_state()
            saved = candidate

        if utc_now_ms() > int(saved["expires_at"]):
            STATE["candidates"] = [c for c in STATE["candidates"] if c.get("id") != candidate_id]
            STATE["processed"].append(candidate_id)
            save_state()
            return

        df5 = await fetch_df(exchange, symbol, CONFIRM_TIMEFRAME, 20)
        confirmation = confirm_direction(df5, saved)
        if confirmation == "EXPIRED":
            STATE["candidates"] = [c for c in STATE["candidates"] if c.get("id") != candidate_id]
            STATE["processed"].append(candidate_id)
            save_state()
            return
        if not confirmation:
            return

        trade = make_trade(symbol, saved, confirmation)
        STATE["candidates"] = [c for c in STATE["candidates"] if c.get("id") != candidate_id]
        STATE["processed"].append(candidate_id)

        if trade:
            STATE["active"].append(trade)
            save_state()
            logging.info("Новый сигнал: %s %s", symbol, trade["direction"])
            ok = await telegram_send(format_signal_message(trade))
            if ok:
                trade["telegram_sent"] = True
                save_state()
        else:
            save_state()

    except ccxt.BaseError as exc:
        logging.warning("Bybit/API %s: %s", symbol, exc)
    except Exception as exc:
        logging.exception("Ошибка анализа %s: %s", symbol, exc)


async def cleanup_state():
    # Ограничиваем размер списка processed, чтобы JSON не рос бесконечно.
    if len(STATE["processed"]) > 3000:
        STATE["processed"] = STATE["processed"][-2000:]
    if len(STATE["history"]) > 2000:
        STATE["history"] = STATE["history"][-1500:]
    save_state()


async def print_market_symbols(exchange):
    try:
        markets = await exchange.load_markets()
        missing = [s for s in SYMBOLS if s not in markets]
        if missing:
            logging.warning("Эти пары отсутствуют в текущем списке Bybit и будут пропущены: %s",
                            ", ".join(missing))
        available = [s for s in SYMBOLS if s in markets]
        logging.info("Доступно %s из %s заданных пар.", len(available), len(SYMBOLS))
        return available
    except Exception:
        logging.exception("Не удалось загрузить список рынков.")
        return SYMBOLS


async def main():
    exchange = ccxt.bybit({
        "enableRateLimit": True,
        "options": {"defaultType": "swap"}
    })

    try:
        # Автоматически подхватываем динамический порт для Render Free
        port = int(os.environ.get("PORT", 10000))
        server = await asyncio.start_server(lambda r, w: None, '0.0.0.0', port)
        asyncio.create_task(server.serve_forever())
        logging.info(f"Фиктивный веб-сервер успешно запущен на порту {port}")
    except Exception as e:
        logging.error(f"Не удалось запустить веб-сервер порта: {e}")

    try:
        symbols = await print_market_symbols(exchange)
        if not symbols:
            logging.error("Нет доступных торговых пар. Завершение.")
            return

        await telegram_send(
            "🤖 <b>Аналитик Bybit запущен</b>\n"
            "Режим: только сигналы, без выставления ордеров.\n"
            "Таймфрейм: 1H + подтверждение 5m.\n"
            "Пары в списке: {}.".format(len(symbols))
        )

        logging.info("Бот запущен. Для остановки нажмите Ctrl+C.")
        while True:
            started = time.time()

            # Сначала контролируем уже открытые сигналы.
            await monitor_trades(exchange)
            await retry_unsent_alerts()

            # Поочерёдный опрос с включённым rate limit в CCXT.
            for symbol in symbols:
                await scan_symbol(exchange, symbol)

            await cleanup_state()
            elapsed = time.time() - started
            wait_seconds = max(5, SCAN_INTERVAL_SECONDS - elapsed)
            logging.info(
                "Цикл завершён за %.1f сек. Следующий запуск примерно через %.1f сек.",
                elapsed, wait_seconds
            )
            await asyncio.sleep(wait_seconds)

    finally:
        await exchange.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("Остановка пользователем.")


