"""Technical analysis engine.

* indicators: SMA, EMA, RSI, ATR, ADX
* seven strategies, each gives -1 (bearish), 0 (no opinion) or +1 (bullish) on every candle
* regime detection with ADX (trend / mid / range)
* a combiner: weighted vote where the weights depend on the regime
  (trend-following strategies count more in trends, mean-reversion more in ranges)
* position logic with hysteresis (enter above `enter`, leave below `exit`)
* analyze()   -> readable result for the last candle (used for data/analysis.json)
* vote()      -> +1 / 0 / -1 for engine.py (technique type "ta")
* evaluate()  -> honest multi-asset backtest of the combination against plain trend

Only past candles are used for every value, so there is no look-ahead.
No network access except inside evaluate(), which downloads prices with yfinance.
"""
import numpy as np
import pandas as pd

DEFAULT_TA = {
    "strategies": {
        "trend":    {"on": True, "group": "trend",  "p": [150]},
        "cross":    {"on": True, "group": "trend",  "p": [50, 200]},
        "donchian": {"on": True, "group": "trend",  "p": [50, 20]},
        "momentum": {"on": True, "group": "trend",  "p": [90]},
        "macd":     {"on": True, "group": "trend",  "p": [12, 26, 9]},
        "rsi_rev":  {"on": True, "group": "revert", "p": [14, 30]},
        "boll_rev": {"on": True, "group": "revert", "p": [20, 2.0]},
    },
    "regime": {"adx_n": 14, "trend_above": 25.0, "range_below": 20.0},
    "weights": {"trend": {"trend": 1.0, "mid": 0.6, "range": 0.25},
                "revert": {"trend": 0.25, "mid": 0.6, "range": 1.0}},
    "enter": 0.5,
    "exit": 0.1,
    "allow_short": False,
}


def make_cfg(cfg=None):
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_TA.items()}
    out["strategies"] = {k: dict(v) for k, v in DEFAULT_TA["strategies"].items()}
    out["weights"] = {g: dict(w) for g, w in DEFAULT_TA["weights"].items()}
    for k, v in (cfg or {}).items():
        if k == "strategies":
            for name, sv in v.items():
                out["strategies"].setdefault(name, {}).update(sv)
        elif k == "weights":
            for g, w in v.items():
                out["weights"].setdefault(g, {}).update(w)
        elif k == "regime":
            out["regime"].update(v)
        else:
            out[k] = v
    return out


# --------------------------------------------------------------- indicators
def sma(s, n):
    return s.rolling(int(n)).mean()


def ema(s, n):
    return s.ewm(span=int(n), adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    gain = d.clip(lower=0).rolling(int(n)).mean()
    loss = (-d.clip(upper=0)).rolling(int(n)).mean()
    return 100 - 100 / (1 + gain / loss)


def true_range(df):
    h, lo, pc = df["High"], df["Low"], df["Close"].shift(1)
    return pd.concat([h - lo, (h - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


# --------------------------------------------------------------- strategies
def _sign(s):
    return np.sign(s).fillna(0.0).astype(float)


def sig_trend(df, n):
    c = df["Close"]
    return _sign(c - sma(c, n))


def sig_cross(df, a, b):
    c = df["Close"]
    return _sign(sma(c, a) - sma(c, b))


def sig_momentum(df, n):
    c = df["Close"]
    return _sign(c / c.shift(int(n)) - 1)


def sig_macd(df, fast, slow, sig):
    c = df["Close"]
    line = ema(c, fast) - ema(c, slow)
    hist = line - ema(line, sig)
    out = _sign(hist)
    out.iloc[:int(slow) + int(sig)] = 0.0
    return out


def sig_donchian(df, n_in, n_out):
    """Turtle style: enter on a break of the n_in channel, leave on a break of the shorter n_out channel."""
    n_in, n_out = int(n_in), int(n_out)
    c = df["Close"].to_numpy(float)
    hi_in = df["High"].rolling(n_in).max().shift(1).to_numpy(float)
    lo_in = df["Low"].rolling(n_in).min().shift(1).to_numpy(float)
    hi_out = df["High"].rolling(n_out).max().shift(1).to_numpy(float)
    lo_out = df["Low"].rolling(n_out).min().shift(1).to_numpy(float)
    out = np.zeros(len(c))
    st = 0
    for i in range(len(c)):
        if np.isnan(hi_in[i]):
            continue
        if st <= 0 and c[i] > hi_in[i]:
            st = 1
        elif st >= 0 and c[i] < lo_in[i]:
            st = -1
        elif st == 1 and c[i] < lo_out[i]:
            st = 0
        elif st == -1 and c[i] > hi_out[i]:
            st = 0
        out[i] = st
    return pd.Series(out, index=df.index)


def sig_rsi_rev(df, n, low):
    r = rsi(df["Close"], n).to_numpy(float)
    out = np.zeros(len(r))
    st = 0
    for i in range(len(r)):
        if np.isnan(r[i]):
            st = 0
        elif st == 0 and r[i] < low:
            st = 1
        elif st == 0 and r[i] > 100 - low:
            st = -1
        elif st == 1 and r[i] > 50:
            st = 0
        elif st == -1 and r[i] < 50:
            st = 0
        out[i] = st
    return pd.Series(out, index=df.index)


def sig_boll_rev(df, n, k):
    c = df["Close"]
    mid = sma(c, n)
    sd = c.rolling(int(n)).std()
    lo_b, up_b = (mid - k * sd).to_numpy(float), (mid + k * sd).to_numpy(float)
    m, cc = mid.to_numpy(float), c.to_numpy(float)
    out = np.zeros(len(cc))
    st = 0
    for i in range(len(cc)):
        if np.isnan(m[i]):
            st = 0
        elif st == 0 and cc[i] < lo_b[i]:
            st = 1
        elif st == 0 and cc[i] > up_b[i]:
            st = -1
        elif st == 1 and cc[i] > m[i]:
            st = 0
        elif st == -1 and cc[i] < m[i]:
            st = 0
        out[i] = st
    return pd.Series(out, index=df.index)


FUNCS = {
    "trend": lambda df, p: sig_trend(df, p[0]),
    "cross": lambda df, p: sig_cross(df, p[0], p[1]),
    "donchian": lambda df, p: sig_donchian(df, p[0], p[1]),
    "momentum": lambda df, p: sig_momentum(df, p[0]),
    "macd": lambda df, p: sig_macd(df, p[0], p[1], p[2]),
    "rsi_rev": lambda df, p: sig_rsi_rev(df, p[0], p[1]),
    "boll_rev": lambda df, p: sig_boll_rev(df, p[0], p[1]),
}


def all_signals(df, cfg):
    cols = {}
    for name, sc in cfg["strategies"].items():
        if sc.get("on", True) and name in FUNCS:
            cols[name] = FUNCS[name](df, sc["p"])
    return pd.DataFrame(cols, index=df.index)


# ------------------------------------------------------------ regime + combine
def regime_series(df, cfg):
    a = adx(df, cfg["regime"]["adx_n"])
    r = pd.Series("mid", index=df.index, dtype=object)
    r[a >= cfg["regime"]["trend_above"]] = "trend"
    r[a <= cfg["regime"]["range_below"]] = "range"
    return r, a


def score_series(df, cfg):
    S = all_signals(df, cfg)
    reg, a = regime_series(df, cfg)
    if S.shape[1] == 0:
        return pd.Series(0.0, index=df.index), S, reg, a
    W = pd.DataFrame({name: reg.map(cfg["weights"][cfg["strategies"][name]["group"]]).astype(float) for name in S.columns})
    score = (S * W).sum(axis=1) / W.sum(axis=1)
    return score.fillna(0.0), S, reg, a


def positions(score, cfg):
    """Hysteresis: enter when |score| >= enter, leave when it falls back inside `exit`."""
    enter, leave, shorts = cfg["enter"], cfg["exit"], cfg["allow_short"]
    out, st = [], 0
    for v in score.to_numpy(float):
        if st <= 0 and v >= enter:
            st = 1
        elif st == 1 and v < leave:
            st = -1 if (shorts and v <= -enter) else 0
        elif st >= 0 and shorts and v <= -enter:
            st = -1
        elif st == -1 and v > -leave:
            st = 1 if v >= enter else 0
        out.append(st)
    return pd.Series(out, index=score.index, dtype=float)


def analyze(df, cfg=None):
    """Readable analysis of the LAST candle (JSON friendly)."""
    c = make_cfg(cfg)
    score, S, reg, a = score_series(df, c)
    pos = positions(score, c)
    last = S.iloc[-1] if S.shape[1] else pd.Series(dtype=float)
    p = int(pos.iloc[-1])
    adx_v = a.iloc[-1]
    return {
        "time": str(df.index[-1])[:16],
        "decision": {1: "LONG", 0: "FLAT", -1: "SHORT"}[p],
        "score": round(float(score.iloc[-1]), 3),
        "regime": str(reg.iloc[-1]),
        "adx": None if pd.isna(adx_v) else round(float(adx_v), 1),
        "bull": int((last > 0).sum()),
        "bear": int((last < 0).sum()),
        "n": int(len(last)),
        "signals": {k: int(v) for k, v in last.items()},
    }


def vote(df, cfg=None):
    """+1 hold or open long, -1 clearly bearish, 0 undecided. Used by engine.py (technique type 'ta')."""
    c = make_cfg(cfg)
    score, S, reg, a = score_series(df, c)
    pos = positions(score, c)
    if pos.iloc[-1] > 0:
        return 1
    if pos.iloc[-1] < 0 or score.iloc[-1] <= -c["enter"]:
        return -1
    return 0


# ----------------------------------------------------------------- backtest
def backtest_returns(df, pos, ppy=365, tv=0.40, fee=0.001):
    """pos is decided at the close of a candle and earns the NEXT candle's return."""
    r = df["Close"].pct_change()
    vol = r.rolling(20).std() * np.sqrt(ppy)
    w = (pos * (tv / vol).clip(upper=1.0)).shift(1).fillna(0.0)
    return (w * r - w.diff().abs().fillna(0.0) * fee).dropna(), w


def metrics(ret, w, ppy):
    eq = (1 + ret).cumprod()
    sd = ret.std()
    return {
        "return_pct": round(float((eq.iloc[-1] - 1) * 100), 1),
        "sharpe": round(float(ret.mean() / sd * np.sqrt(ppy)), 2) if sd > 0 else 0.0,
        "maxdd_pct": round(float((eq / eq.cummax() - 1).min() * 100), 1),
        "in_market_pct": round(float((w.loc[ret.index] != 0).mean() * 100)),
        "changes": int((w.diff().abs().fillna(0) > 1e-9).sum()),
    }


def compare(df, ppy=365, tv=0.40, fee=0.001, cfg=None):
    """Every strategy alone, plain trend, the regime-aware combination and two simpler combinations."""
    c = make_cfg(cfg)
    score, S, reg, a = score_series(df, c)
    variants = {"hold": pd.Series(1.0, index=df.index)}
    for name in S.columns:
        variants[name] = (S[name] > 0).astype(float)
    variants["combo_regime"] = positions(score, c).clip(lower=0)
    flat = make_cfg(cfg)
    flat["weights"] = {"trend": {"trend": 1, "mid": 1, "range": 1}, "revert": {"trend": 1, "mid": 1, "range": 1}}
    variants["combo_equal"] = positions(score_series(df, flat)[0], flat).clip(lower=0)
    tonly = make_cfg(cfg)
    for name, sc in tonly["strategies"].items():
        sc["on"] = sc["on"] and sc["group"] == "trend"
    variants["combo_trend_only"] = positions(score_series(df, tonly)[0], tonly).clip(lower=0)
    rets, rows = {}, {}
    for name, pos in variants.items():
        ret, w = backtest_returns(df, pos, ppy, tv, fee)
        rets[name] = ret
        rows[name] = metrics(ret, w, ppy)
    table = pd.DataFrame(rows).T
    yearly = pd.DataFrame({k: rets[k].groupby(rets[k].index.year).apply(lambda x: (1 + x).prod() - 1) * 100
                           for k in ("hold", "trend", "combo_regime") if k in rets}).round(1)
    half = len(rets["trend"]) // 2
    halves = {}
    for k in ("trend", "combo_regime"):
        x = rets[k]
        for tag, part in (("H1", x.iloc[:half]), ("H2", x.iloc[half:])):
            halves[k + "_" + tag] = round(float(part.mean() / part.std() * np.sqrt(ppy)), 2) if part.std() > 0 else 0.0
    return table, yearly, halves


ASSETS = [("BTC-USD", 365, 0.40), ("ETH-USD", 365, 0.40), ("BNB-USD", 365, 0.40), ("SOL-USD", 365, 0.40),
          ("XRP-USD", 365, 0.40), ("GC=F", 252, 0.10), ("EURUSD=X", 252, 0.10)]


def evaluate(start="2017-11-01", cfg=None, fee=0.001):
    """Run in Colab. Parameters are fixed in advance; the verdict rule is printed before any number."""
    import yfinance as yf
    print("RULE (fixed before looking): the combination is worth using only if, on at least 5 of 7 assets,")
    print("its Sharpe >= plain trend Sharpe AND its max drawdown is not deeper than plain trend,")
    print("AND its Sharpe is positive in both halves of the history on most of those assets.\n")
    passed, both, n = 0, 0, 0
    for tk, ppy, tv in ASSETS:
        try:
            df = yf.download(tk, start=start, interval="1d", progress=False)
            df.columns = df.columns.get_level_values(0)
            df = df.dropna()
            table, yearly, halves = compare(df, ppy, tv, fee, cfg)
        except Exception as e:
            print(tk, "error:", str(e)[:80])
            continue
        n += 1
        t, c = table.loc["trend"], table.loc["combo_regime"]
        ok = bool(c["sharpe"] >= t["sharpe"] and c["maxdd_pct"] >= t["maxdd_pct"])
        stable = halves["combo_regime_H1"] > 0 and halves["combo_regime_H2"] > 0
        passed += ok
        both += (ok and stable)
        print("%-9s trend: ret %7.1f%% sharpe %5.2f dd %6.1f%% | combo: ret %7.1f%% sharpe %5.2f dd %6.1f%% | equal-weights sharpe %5.2f | halves %s/%s | %s" % (
            tk, t["return_pct"], t["sharpe"], t["maxdd_pct"], c["return_pct"], c["sharpe"], c["maxdd_pct"],
            table.loc["combo_equal"]["sharpe"], halves["combo_regime_H1"], halves["combo_regime_H2"], "PASS" if ok else "no"))
    print("\nassets passing: %d of %d (with both halves positive: %d)" % (passed, n, both))
    print("VERDICT:", "worth trying in the demo" if (n and passed >= 5 and both >= 4) else "keep plain trend; the combination did not earn its place")
