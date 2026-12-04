#!/usr/bin/env python3
"""precursor_oos_backtest.py — multi-year OOS backtest: range-ratio vs ATR-expansion.

Answers on BTC/ETH 1h OHLC (2020→present) across windows FULL, trailing-1y, -2y, -3y:
  A) Does ATR-expansion (Nov-02 re-registered precursor) warrant restored weight?
  B) Does range-ratio (OOS-surviving family) beat it under an honest train/OOS split?

Signal semantics mirror src/edge_scanner/composite.py (LONG-biased):
  - range_ratio: fire when range_intensity>0 -> compression(hh_r<hh_max) OR exhaustion(ll_r>=ll_min)
    over K-bar lookback. Live ETH cfg = K240@15m = 60h = K60 on 1h; live BTC cfg = K120@15m = 30h = K30 on 1h.
  - atr_expand: atr_ratio = ATR14 / mean(TR28) > 1.0.

Method (honest): signal built ONCE per param set, simulated once, each trade tagged with its
entry timestamp, then bucketed into windows. 60/40 train(by time)/OOS. Cost 15bp round-trip
subtracted per trade (net R). Reports ALL combos' OOS, not just the train-best cherry-pick.

Usage: venv/bin/python scripts/precursor_oos_backtest.py
Output: results/_precursor_oos.json
"""
import json, sqlite3, os, argparse
import numpy as np

BASE = "/home/hermes/BacktestingMCP"
DB = os.path.join(BASE, "data/crypto.db")
COST = 0.0015
SYMBOLS = ["BTCUSDT", "ETHUSDT"]

# ---------- indicators ----------
def ema(x, n):
    x = np.asarray(x, float); out = np.empty_like(x); a = 2.0/(n+1); s = x[0]; out[0] = s
    for i in range(1, len(x)): s = a*x[i]+(1-a)*s; out[i] = s
    return out

def atr(h, l, c, n=14):
    h = np.asarray(h, float); l = np.asarray(l, float); c = np.asarray(c, float)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h-l, np.maximum(np.abs(h-pc), np.abs(l-pc)))
    return np.concatenate([[tr[0]], ema(tr, n)[1:]])

def load_full(symbol, timeframe="1h"):
    conn = sqlite3.connect(DB)
    return conn.execute(
        "SELECT timestamp, open, high, low, close, volume FROM market_data "
        "WHERE symbol=? AND timeframe=? ORDER BY timestamp", (symbol, timeframe)).fetchall()

# ---------- signals ----------
def sig_range_ratio(h, l, K, hh_max, ll_min):
    n = len(h); sig = np.zeros(n)
    for i in range(K+2, n):
        sh = h[i-K:i]; sl = l[i-K:i]
        hh = int((np.asarray(sh[1:]) > np.asarray(sh[:-1])).sum())
        ll = int((np.asarray(sl[1:]) < np.asarray(sl[:-1])).sum())
        hh_r = hh/float(K); ll_r = ll/float(K)
        compression = max(hh_max - hh_r, 0.0)
        exhaustion = max(ll_r - ll_min, 0.0)
        if compression > 0 or exhaustion > 0:
            sig[i] = 1.0
    return sig

def sig_atr_expand(h, l, c):
    h = np.asarray(h, float); l = np.asarray(l, float); c = np.asarray(c, float)
    a14 = atr(h, l, c, 14)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h-l, np.maximum(np.abs(h-pc), np.abs(l-pc)))
    cs = np.cumsum(np.insert(tr, 0, 0.0))
    a28 = np.full_like(tr, np.nan)
    a28[27:] = (cs[28:] - cs[:-28])/28.0
    ratio = np.where((a28 > 0) & np.isfinite(a28), a14/np.maximum(a28, 1e-12), 0.0)
    return np.where(ratio > 1.0, 1.0, 0.0)

# ---------- sequential sim returning (netR, entry_ts) per trade ----------
def simulate_tagged(sig, rows, sl_mult, rr, cost=COST):
    n = len(rows); results = []; i = 1
    c = [x[4] for x in rows]; h = [x[2] for x in rows]; l = [x[3] for x in rows]
    c = np.asarray(c, float); h = np.asarray(h, float); l = np.asarray(l, float)
    a = atr(h, l, c, 14)
    while i < n:
        if sig[i] == 0 or not np.isfinite(a[i]) or a[i] <= 0:
            i += 1; continue
        d = float(sig[i] if sig[i] != 0 else 0)
        if d == 0: i += 1; continue
        entry = c[i]; sl_dist = a[i]*sl_mult; tp_dist = sl_dist*rr
        sl = entry - d*sl_dist; tp = entry + d*tp_dist
        resolved = None; j = i+1
        while j < n:
            if d > 0:
                if l[j] <= sl: resolved = "L"; break
                if h[j] >= tp: resolved = "W"; break
            else:
                if h[j] >= sl: resolved = "L"; break
                if l[j] <= tp: resolved = "W"; break
            j += 1
        if resolved == "W": r = rr - cost/sl_dist
        elif resolved == "L": r = -1.0 - cost/sl_dist
        else: r = -cost/sl_dist
        results.append((r, rows[i][0]))
        i = j+1
    return a, results

RR_PARAMS = [{"K": k, "hh": h, "ll": l}
             for k in [30, 60, 120, 240]
             for h in [0.42, 0.45, 0.48]
             for l in [0.45, 0.50, 0.55]]
ATR_PARAMS = [{}]
EXITS = [(1.5, 1.0), (1.5, 1.5), (2.0, 1.2), (3.0, 1.0), (3.0, 1.5), (5.0, 2.0)]

def build_signal(rows, typ, params):
    h = np.asarray([x[2] for x in rows], float); l = np.asarray([x[3] for x in rows], float)
    c = np.asarray([x[4] for x in rows], float)
    if typ == "range_ratio":
        return sig_range_ratio(h, l, params["K"], params["hh"], params["ll"])
    return sig_atr_expand(h, l, c)

def eval_in_window(rows, sig, window_lo, window_hi, typ, params):
    """Simulate on full, bucket trades whose entry_ts falls in [window_lo, window_hi)."""
    _, trades = simulate_tagged(sig, rows, 5.0, 2.0)  # fixed exit; section swept separately
    return trades

def summarize(trades, lo, hi):
    sel = [r for (r, ts) in trades if lo <= ts < hi]
    n = len(sel)
    return n, (sum(sel)/n if n else 0.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="3,2,1",
                    help="comma list of trailing years to ALSO report (default 3,2,1)")
    ap.add_argument("--tf", default="1h", help="timeframe to load (default 1h, e.g. 15m)")
    args = ap.parse_args()
    yrs = [int(x) for x in args.horizons.split(",") if x.strip()]
    tf = args.tf
    OUT = os.path.join(BASE, f"results/_precursor_oos_{tf.replace('m','m')}.json")
    cube = {s: load_full(s, tf) for s in SYMBOLS}
    print(f"symbols={SYMBOLS} tf={tf} cost={COST*10000:.0f}bp/trade")

    # overall full window bounds: use latest timestamp across symbols
    now_epoch = min(max(x[0] for x in cube[s]) for s in SYMBOLS)

    windows = {"FULL": (0, None)}
    for y in yrs:
        lo = int(now_epoch - y*365*24*3600)
        windows[f"trail-{y}y"] = (lo, None)

    # --- proper two-level: sim once per (params,exit) per symbol, bucket into windows ---
    print("computing...")
    out = {}
    for typ, grid in [("range_ratio", RR_PARAMS), ("atr_expand", ATR_PARAMS)]:
        rows_by_sym = {s: cube[s] for s in SYMBOLS}
        # precompute signal per (typ, params) per symbol once
        sig_cache = {}
        for params in grid:
            key = json.dumps(params, sort_keys=True)
            if key not in sig_cache:
                sig_cache[key] = {s: build_signal(cube[s], typ, params) for s in SYMBOLS}
        family_rows = []  # list of dict: {params, sl, rr, win: {train,oos,tr_n,oo_n}}
        for params in grid:
            key = json.dumps(params, sort_keys=True)
            for sl, rr in EXITS:
                # aggregate trades across symbols for time-split
                sym_trades = {}
                for s in SYMBOLS:
                    _, trades = simulate_tagged(sig_cache[key][s], cube[s], sl, rr)
                    sym_trades[s] = trades
                entry = {}
                for wname, (wlo, whi) in windows.items():
                    tr_all, oo_all = [], []
                    for s in SYMBOLS:
                        ts_all = sym_trades[s]
                        # window-local subset first, then independent 60/40 split within window
                        win_ts = [(r, ts) for (r, ts) in ts_all
                                  if (wlo is None or ts >= wlo) and (whi is None or ts < whi)]
                        st = sorted(x[1] for x in win_ts)  # entry timestamps (x=(return,ts))
                        if not st:
                            tr_all.append([]); oo_all.append([]); continue
                        cut = st[int(len(st)*0.60)]
                        tr = [r for (r, ts) in win_ts if ts < cut]
                        oo = [r for (r, ts) in win_ts if ts >= cut]
                        tr_all.append(tr); oo_all.append(oo)
                    tr_n = sum(len(x) for x in tr_all); oo_n = sum(len(x) for x in oo_all)
                    tr_ev = sum(sum(x) for x in tr_all)/tr_n if tr_n else 0.0
                    oo_ev = sum(sum(x) for x in oo_all)/oo_n if oo_n else 0.0
                    entry[wname] = {"train_ev": round(tr_ev,4), "oos_ev": round(oo_ev,4),
                                    "tr_n": tr_n, "oo_n": oo_n}
                family_rows.append({"params": params, "sl": sl, "rr": rr, "wins": entry})
        out[typ] = family_rows
        # print summary per window
        for wname, (wlo, whi) in windows.items():
            rows = [r for r in family_rows if r["wins"].get(wname, {}).get("oo_n", 0) >= 15]
            pos = [r for r in rows if r["wins"][wname]["oos_ev"] > 0 and r["wins"][wname]["train_ev"] > 0.05]
            pos.sort(key=lambda r: -r["wins"][wname]["oos_ev"])
            print(f"\n[{typ} | {wname}] combos n>=15: {len(rows)}, stable-positive (train>0.05 & OOS>0): {len(pos)}")
            for r in pos[:5]:
                w = r["wins"][wname]
                print(f"   params={json.dumps(r['params'])} SL={r['sl']} RR={r['rr']} "
                      f"train={w['train_ev']:+.4f}R(n={w['tr_n']}) OOS={w['oos_ev']:+.4f}R(n={w['oo_n']})")
            if not pos:
                print("   (none — every combo fails OOS in this window)")

    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nwrote {OUT}")

if __name__ == "__main__":
    main()