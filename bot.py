import os
import numpy as np
import pandas as pd
import yfinance as yf
import ccxt

WINDOW, TARGET_VOL = 150, 0.40
TICKERS = ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD"]
os.makedirs("data", exist_ok=True)

def append_row(path, row, key):
    new = pd.DataFrame([row])
    if os.path.exists(path):
        old = pd.read_csv(path)
        if str(row[key]) in old[key].astype(str).values:
            return
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)

# 1) سیگنال BTC (مثل قبل)
x = yf.download("BTC-USD", period="2y", interval="1d", progress=False)
x.columns = x.columns.get_level_values(0)
x = x.iloc[:-1]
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

# 2) پورتفوی ۵ ارزی (لاگ موازی)
try:
    P = yf.download(TICKERS, period="2y", interval="1d", progress=False)["Close"].iloc[:-1]
    row = {"date": str(P.index[-1].date())}
    total = 0.0
    for t in TICKERS:
        p = P[t].dropna()
        s = p.rolling(WINDOW).mean().iloc[-1]
        v = p.pct_change().rolling(20).std().iloc[-1] * np.sqrt(365)
        sz = min(1.0, TARGET_VOL / v) if p.iloc[-1] > s else 0.0
        name = t.split("-")[0]
        row[name + "_close"] = round(float(p.iloc[-1]), 4)
        row[name + "_size"] = round(float(sz), 3)
        total += sz
    row["portfolio_exposure"] = round(total / len(TICKERS), 3)
    append_row("data/portfolio_log.csv", row, "date")
except Exception as e:
    print("portfolio خطا:", str(e)[:200])

# 3) فاندینگ و OI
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
        print(name, "خطا:", str(e)[:150])‌
