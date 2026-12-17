import os, time
import numpy as np
import pandas as pd
import yfinance as yf
import ccxt

WINDOW, TARGET_VOL = 150, 0.40
os.makedirs("data", exist_ok=True)

def append_row(path, row, key):
    new = pd.DataFrame([row])
    if os.path.exists(path):
        old = pd.read_csv(path)
        if str(row[key]) in old[key].astype(str).values:
            return
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)

# ۱) سیگنال روزانه
x = yf.download("BTC-USD", period="2y", interval="1d", progress=False)
x.columns = x.columns.get_level_values(0)
x = x.iloc[:-1]  # کندل ناقص امروز
close = x["Close"]
sma = close.rolling(WINDOW).mean().iloc[-1]
vol = close.pct_change().rolling(20).std().iloc[-1] * np.sqrt(365)
size = min(1.0, TARGET_VOL / vol) if close.iloc[-1] > sma else 0.0
append_row("data/signal_log.csv", {
    "date": str(close.index[-1].date()),
    "close": round(float(close.iloc[-1]), 2),
    "sma": round(float(sma), 2),
    "vol": round(float(vol), 3),
    "size": round(float(size), 3),
}, "date")

# ۲) جمع‌آوری فاندینگ و OI (برای تاریخچه آینده)
now = pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M")
for name in ["okx", "bitget"]:
    try:
        ex = getattr(ccxt, name)()
        sym = "BTC/USDT:USDT"
        f = ex.fetch_funding_rate(sym)
        oi = ex.fetch_open_interest(sym)
        append_row(f"data/{name}_funding_oi.csv", {
            "time": now,
            "funding": f.get("fundingRate"),
            "oi_value": oi.get("openInterestValue"),
            "oi_amount": oi.get("openInterestAmount"),
        }, "time")
    except Exception as e:
        print(name, "خطا:", str(e)[:150])
