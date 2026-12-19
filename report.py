import os
import numpy as np
import pandas as pd
import yfinance as yf

W, TV, FEE = 150, 0.40, 0.001
T = ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD"]
NAMES = [t.split("-")[0] for t in T]
out = []
out.append("# Bot report")
out.append("Generated: " + pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"))
out.append("")

# 1) current signals
out.append("## Current signals")
try:
    P = yf.download(T, period="2y", interval="1d", progress=False)["Close"].iloc[:-1]
    out.append("Last full candle: " + str(P.index[-1].date()))
    out.append("")
    out.append("| Coin | Close | SMA150 | Dist | Ann. vol | In trend | Position |")
    out.append("|---|---|---|---|---|---|---|")
    tot = 0.0
    for t in T:
        p = P[t].dropna()
        s = p.rolling(W).mean().iloc[-1]
        v = p.pct_change().rolling(20).std().iloc[-1] * np.sqrt(365)
        up = bool(p.iloc[-1] > s)
        sz = min(1.0, TV / v) if up else 0.0
        tot += sz
        out.append("| %s | %s | %s | %+.1f%% | %.0f%% | %s | %.0f%% |" % (
            t.split("-")[0], format(p.iloc[-1], ",.2f"), format(s, ",.2f"),
            (p.iloc[-1] / s - 1) * 100, v * 100, "yes" if up else "no", sz * 100))
    out.append("")
    out.append("**Portfolio exposure: %.0f%% of capital**" % (tot / len(T) * 100))
except Exception as e:
    out.append("Could not load prices: " + str(e)[:150])
out.append("")

# 2) paper equity from the log
out.append("## Paper portfolio (from portfolio_log.csv)")
path = "data/portfolio_log.csv"
try:
    L = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    out.append("Log rows: %d (from %s to %s)" % (len(L), L.index[0].date(), L.index[-1].date()))
    if len(L) >= 2:
        close = L[[n + "_close" for n in NAMES]]
        close.columns = NAMES
        size = L[[n + "_size" for n in NAMES]]
        size.columns = NAMES
        pos = size.shift(1)
        bot = (pos * close.pct_change() - pos.diff().abs().fillna(0) * FEE).mean(axis=1).dropna()
        hold = close.pct_change().mean(axis=1).dropna()
        eq = 1000 * (1 + bot).cumprod()
        out.append("")
        out.append("Virtual 1000 USD is now: **%.2f USD**" % eq.iloc[-1])
        out.append("Buy-and-hold of the same 5 coins: %+.2f%%" % (((1 + hold).prod() - 1) * 100))
        out.append("Max drawdown so far: %.1f%%" % (((eq / eq.cummax()) - 1).min() * 100))
    else:
        out.append("Need at least 2 rows for a result.")
except Exception as e:
    out.append("No portfolio log yet: " + str(e)[:100])
out.append("")

# 3) funding and open interest
out.append("## Funding and open interest")
for name in ["okx", "bitget"]:
    f = "data/" + name + "_funding_oi.csv"
    try:
        d = pd.read_csv(f)
        last = d.iloc[-1]
        out.append("- %s: %d rows, last %s, funding %s, OI amount %s" % (
            name, len(d), last["time"], last["funding"], last["oi_amount"]))
    except Exception as e:
        out.append("- %s: no data (%s)" % (name, str(e)[:60]))

with open("data/REPORT.md", "w") as fh:
    fh.write("\n".join(out) + "\n")
print("\n".join(out))
