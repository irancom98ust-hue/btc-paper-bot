"""Paper trading engine. Runs inside GitHub Actions after bot.py.

Reads data/config.json (created on first run), decides when to open and close
ONE virtual trade at a time, and writes:
  data/engine_state.json  current open trade and last decisions
  data/trades.csv         ledger of closed trades
  data/engine_log.csv     one row per run (votes and action)
  data/stats.json         summary statistics
No real money and no exchange keys are involved.
"""
import json
import os

import numpy as np
import pandas as pd

DATA = "data"
DEFAULT_CFG = {
    "coins": ["BTC", "ETH", "BNB", "SOL", "XRP"],
    "capital": 1000,
    "fee": 0.001,
    "target_vol": 0.40,
    "target_vol_traditional": 0.10,
    "markets": ["GOLD", "EURUSD"],
    "timeframe": "1D",
    "combine": "all",
    "allow_short": False,
    "techniques": [{"type": "trend", "p": [150]}],
}
SYMBOLS = {"GOLD": "GC=F", "EURUSD": "EURUSD=X"}  # yfinance symbols; crypto uses COIN-USD
TRAD = set(SYMBOLS)
STEP = {"1D": pd.Timedelta(days=1), "4H": pd.Timedelta(hours=4), "1H": pd.Timedelta(hours=1)}
PER_DAY = {"1D": 1, "4H": 6, "1H": 24}
TRADE_COLS = ["coin", "dir", "opened", "closed", "entry", "exit", "usd",
              "net_pct", "pnl_usd", "why_open", "why_close"]


# ---------------------------------------------------------------- techniques
def vote(df, tech):
    """+1 bullish, -1 bearish, 0 no opinion, using only complete daily candles."""
    c = df["Close"].to_numpy(float)
    h = df["High"].to_numpy(float)
    lo = df["Low"].to_numpy(float)
    i = len(c) - 1
    t, p = tech["type"], tech.get("p", [])
    if t == "ta":  # the combined technical-analysis engine (ta_engine.py)
        try:
            import ta_engine
        except ImportError:
            print("ta_engine.py not found: technique 'ta' gives no opinion")
            return 0
        return ta_engine.vote(df, tech.get("cfg"))
    if t == "trend":
        n = int(p[0])
        if i < n - 1:
            return 0
        return 1 if c[i] > c[i - n + 1:i + 1].mean() else -1
    if t == "cross":
        a, b = int(p[0]), int(p[1])
        if i < max(a, b) - 1:
            return 0
        return 1 if c[i - a + 1:i + 1].mean() > c[i - b + 1:i + 1].mean() else -1
    if t == "breakout":
        n = int(p[0])
        if i < n + 1:
            return 0
        hi, low = h[i - n:i].max(), lo[i - n:i].min()
        return 1 if c[i] > hi else (-1 if c[i] < low else 0)
    if t == "momentum":
        n = int(p[0])
        if i < n:
            return 0
        return 1 if c[i] > c[i - n] else -1
    if t == "rsi":
        if i < 14:
            return 0
        d = np.diff(c[i - 14:i + 1])
        gain, loss = d[d > 0].sum(), -d[d < 0].sum()
        r = 100.0 if loss == 0 else 100 - 100 / (1 + gain / loss)
        return 1 if r < p[0] else (-1 if r > 100 - p[0] else 0)
    return 0


def decide(df, cfg):
    techs = cfg["techniques"]
    if not techs:
        return {"raw": None, "dir": 0, "why": "no techniques", "sig": None}
    v = [vote(df, t) for t in techs]
    n = len(v)
    need = n if cfg["combine"] == "all" else n // 2 + 1
    pos = sum(1 for u in v if u > 0)
    neg = sum(1 for u in v if u < 0)
    raw = 1 if pos >= need else (-1 if neg >= need else 0)
    d = raw if (raw > 0 or (raw < 0 and cfg["allow_short"])) else 0
    why = "; ".join("%s%s=%+d" % (t["type"], "/".join(str(x) for x in t.get("p", [])), x)
                    for t, x in zip(techs, v))
    return {"raw": raw, "dir": d, "why": why, "sig": str(df.index[-1])[:10] if cfg["timeframe"] == "1D" else str(df.index[-1])}


# ------------------------------------------------------ support / resistance
def sr_levels(df, price):
    h = df["High"].to_numpy(float)
    lo = df["Low"].to_numpy(float)
    w, n = 5, len(h)
    pts = []
    for i in range(max(w, n - 220), n - w):
        if h[i] >= h[i - w:i + w + 1].max():
            pts.append(h[i])
        if lo[i] <= lo[i - w:i + w + 1].min():
            pts.append(lo[i])
    pts.sort()
    cl = []
    for q in pts:
        if cl and q / (cl[-1][0] / cl[-1][1]) - 1 < 0.015:
            cl[-1][0] += q
            cl[-1][1] += 1
        else:
            cl.append([q, 1])
    lv = [(s / k, k) for s, k in cl]
    sup = sorted([x for x in lv if x[0] < price], key=lambda x: -x[0])[:2]
    res = sorted([x for x in lv if x[0] > price], key=lambda x: x[0])[:2]
    return sup, res


def assets(cfg):
    return list(cfg["coins"]) + [m for m in cfg["markets"] if m not in cfg["coins"]]


def plan_trade(df, price, direction, cfg, coin):
    c = df["Close"].to_numpy(float)
    rets = np.diff(c[-21:]) / c[-21:-1]
    days = 252 if coin in TRAD else 365
    vol = float(np.std(rets, ddof=1) * np.sqrt(days * PER_DAY[cfg["timeframe"]]))
    tv = cfg["target_vol_traditional"] if coin in TRAD else cfg["target_vol"]
    size = min(1.0, tv / vol)
    sup, res = sr_levels(df, price)
    p = price
    if direction > 0:
        stop = min(max(sup[0][0] * 0.997 if sup else p * 0.97, p * 0.90), p * 0.99)
        target = max(res[0][0] * 0.997 if res else p * 1.06, p * 1.01)
    else:
        stop = max(min(res[0][0] * 1.003 if res else p * 1.03, p * 1.10), p * 1.01)
        target = min(sup[0][0] * 1.003 if sup else p * 0.94, p * 0.99)
    return {"size": size, "vol": vol, "stop": float(stop), "target": float(target)}


# ------------------------------------------------------------------ trading
def utc_index(df):
    idx = pd.DatetimeIndex(df.index)
    return idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")


def first_hit(tr, candles, open_ts):
    idx = utc_index(candles)
    his = candles["High"].to_numpy(float)
    los = candles["Low"].to_numpy(float)
    for ts, hi, lo in zip(idx, his, los):
        if ts <= open_ts:  # the candle that contains the entry is judged by the live price
            continue
        long_ = tr["dir"] > 0
        hit_stop = lo <= tr["stop"] if long_ else hi >= tr["stop"]
        hit_target = hi >= tr["target"] if long_ else lo <= tr["target"]
        if hit_stop:  # if both are hit in one candle, the stop counts first
            return "stop", tr["stop"], ts
        if hit_target:
            return "target", tr["target"], ts
    return None


def close_trade(tr, exit_px, reason, ts, cfg, why_close):
    g = exit_px / tr["entry"] - 1 if tr["dir"] > 0 else 1 - exit_px / tr["entry"]
    net = g - 2 * cfg["fee"]
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return {"coin": tr["coin"], "dir": tr["dir"], "opened": tr["opened"],
            "closed": ts.isoformat(),
            "entry": round(tr["entry"], 6), "exit": round(float(exit_px), 6),
            "usd": round(tr["usd"], 2), "net_pct": round(net * 100, 3),
            "pnl_usd": round(tr["usd"] * net, 2), "why_open": tr["why"],
            "why_close": ("%s %s" % (reason, why_close)).strip()}


def market_open(coin, hourly, now):
    if coin not in TRAD:
        return True
    hh = hourly.get(coin)
    return hh is not None and len(hh) > 0 and (now - utc_index(hh)[-1]) <= pd.Timedelta(hours=3)


def step(now, daily, hourly, state, cfg):
    """One engine run. Returns (closed_rows, votes_text, action_text)."""
    closed, action = [], "none"
    px = {}
    for c, df in daily.items():
        hh = hourly.get(c)
        px[c] = float(hh["Close"].iloc[-1]) if hh is not None and len(hh) else float(df["Close"].iloc[-1])

    tr = state.get("open")
    if tr and tr["coin"] in daily:
        c = tr["coin"]
        open_ts = pd.Timestamp(tr["opened"])
        hh = hourly.get(c)
        use = hh if (hh is not None and len(hh) and utc_index(hh)[0] <= open_ts) else daily[c]
        hit = first_hit(tr, use, open_ts)
        if hit:
            reason, price, ts = hit
            closed.append(close_trade(tr, price, reason, ts, cfg, ""))
        else:
            cur, long_ = px[c], tr["dir"] > 0
            if (cur <= tr["stop"]) if long_ else (cur >= tr["stop"]):
                closed.append(close_trade(tr, tr["stop"], "stop", now, cfg, ""))
            elif (cur >= tr["target"]) if long_ else (cur <= tr["target"]):
                closed.append(close_trade(tr, tr["target"], "target", now, cfg, ""))
            else:
                d = decide(daily[c], cfg)
                if d["raw"] is not None and d["raw"] != tr["dir"]:
                    closed.append(close_trade(tr, cur, "signal", now, cfg, d["why"]))
                else:
                    tr["mark"] = cur
                    tr["mark_time"] = now.isoformat()
        if closed:
            state["open"] = None
            action = "closed %s %s" % (c, closed[-1]["why_close"].split(" ")[0])

    votes = []
    opened = False
    for c in assets(cfg):
        if c not in daily:
            votes.append("%s:?" % c)
            continue
        d = decide(daily[c], cfg)
        votes.append("%s:%s" % (c, "?" if d["raw"] is None else "%+d" % d["raw"]))
        if state.get("open") or opened or d["dir"] == 0:
            continue
        if not market_open(c, hourly, now):
            continue
        if state["last_sig"].get(c) == d["sig"]:
            continue
        plan = plan_trade(daily[c], px[c], d["dir"], cfg, c)
        usd = cfg["capital"] * plan["size"]
        state["open"] = {"coin": c, "dir": d["dir"], "usd": usd, "size": plan["size"],
                         "entry": px[c], "stop": plan["stop"], "target": plan["target"],
                         "opened": now.isoformat(), "why": d["why"],
                         "mark": px[c], "mark_time": now.isoformat()}
        state["last_sig"][c] = d["sig"]
        opened = True
        action = "opened %s %s" % (c, "long" if d["dir"] > 0 else "short")
    return closed, " ".join(votes), action


# --------------------------------------------------------------- statistics
def make_stats(trades, cfg):
    if trades.empty:
        return {"n": 0}
    pnl = trades["pnl_usd"].astype(float)
    net = trades["net_pct"].astype(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    eq = cfg["capital"] + pnl.cumsum()
    peak = eq.cummax()
    return {
        "n": int(len(trades)),
        "wins": int((pnl > 0).sum()),
        "win_rate_pct": round(float((pnl > 0).mean() * 100), 1),
        "avg_win_pct": round(float(net[pnl > 0].mean()), 2) if len(wins) else None,
        "avg_loss_pct": round(float(net[pnl < 0].mean()), 2) if len(losses) else None,
        "profit_factor": round(float(wins.sum() / -losses.sum()), 2) if len(losses) and losses.sum() != 0 else None,
        "total_pnl_usd": round(float(pnl.sum()), 2),
        "max_drawdown_pct": round(float(((eq / peak) - 1).min() * 100), 1),
        "since": str(trades["opened"].iloc[0])[:10],
    }


# ---------------------------------------------------------------------- io
def load_cfg():
    path = os.path.join(DATA, "config.json")
    cfg = dict(DEFAULT_CFG)
    if os.path.exists(path):
        try:
            cfg.update(json.load(open(path)))
        except Exception as e:
            print("config error, using defaults:", str(e)[:100])
    else:
        json.dump(DEFAULT_CFG, open(path, "w"), indent=2)
    return cfg


def load_state():
    path = os.path.join(DATA, "engine_state.json")
    st = {"open": None, "last_sig": {}}
    if os.path.exists(path):
        try:
            st.update(json.load(open(path)))
        except Exception:
            pass
    return st


def append_csv(path, rows, cols):
    new = pd.DataFrame(rows, columns=cols)
    if os.path.exists(path):
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)


def clean(s):
    return str(s).replace(",", ";").replace("\n", " ")


def fetch(coin, period, interval):
    import yfinance as yf
    df = yf.download(SYMBOLS.get(coin, coin + "-USD"), period=period, interval=interval, progress=False)
    df.columns = df.columns.get_level_values(0)
    return df.dropna()


def drop_incomplete(df, tf, now):
    idx = utc_index(df)
    return df[(idx + STEP[tf]) <= now]


def fetch_series(coin, tf, now):
    if tf == "1D":
        df = fetch(coin, "2y", "1d")
    elif tf == "1H":
        df = fetch(coin, "60d", "1h")
    else:  # 4H is built from hourly candles
        df = fetch(coin, "120d", "1h")
        df.index = utc_index(df)
        df = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    return drop_incomplete(df, tf, now)


def write_analysis(now, daily, cfg):
    """data/analysis.json for the dashboard. Never stops the engine."""
    try:
        import ta_engine
    except ImportError:
        print("ta_engine.py not found, analysis skipped")
        return
    out = {"time": now.strftime("%Y-%m-%d %H:%M"), "timeframe": cfg.get("timeframe", "1D"), "assets": {}}
    for c, df in daily.items():
        try:
            out["assets"][c] = ta_engine.analyze(df, cfg.get("ta"))
        except Exception as e:
            print(c, "analysis error:", str(e)[:80])
    with open(os.path.join(DATA, "analysis.json"), "w") as fh:
        json.dump(out, fh, indent=2)


def main():
    os.makedirs(DATA, exist_ok=True)
    cfg, state = load_cfg(), load_state()
    if cfg["timeframe"] not in STEP:
        print("unknown timeframe, using 1D")
        cfg["timeframe"] = "1D"
    now = pd.Timestamp.now("UTC")
    daily, hourly = {}, {}
    for c in assets(cfg):
        try:
            daily[c] = fetch_series(c, cfg["timeframe"], now)
        except Exception as e:
            print(c, "series error:", str(e)[:100])
        try:
            hourly[c] = fetch(c, "7d", "1h")
        except Exception as e:
            print(c, "hourly error:", str(e)[:100])
    if not daily:
        print("no data, engine skipped")
        return
    closed, votes, action = step(now, daily, hourly, state, cfg)
    write_analysis(now, daily, cfg)
    if closed:
        rows = [[clean(r[k]) if k.startswith("why") else r[k] for k in TRADE_COLS] for r in closed]
        append_csv(os.path.join(DATA, "trades.csv"), rows, TRADE_COLS)
    json.dump(state, open(os.path.join(DATA, "engine_state.json"), "w"), indent=2)
    open_coin = state["open"]["coin"] if state.get("open") else ""
    append_csv(os.path.join(DATA, "engine_log.csv"),
               [[now.strftime("%Y-%m-%d %H:%M"), votes, action, open_coin]],
               ["time", "votes", "action", "open_coin"])
    tpath = os.path.join(DATA, "trades.csv")
    trades = pd.read_csv(tpath) if os.path.exists(tpath) else pd.DataFrame(columns=TRADE_COLS)
    json.dump(make_stats(trades, cfg), open(os.path.join(DATA, "stats.json"), "w"), indent=2)
    print("engine:", votes, "|", action)


if __name__ == "__main__":
    main()
