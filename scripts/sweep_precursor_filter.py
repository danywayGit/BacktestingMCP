#!/usr/bin/env python3
"""sweep_precursor_filter.py — precursor as FILTER on EMA-trend base, OOS.

Tests whether the range-ratio precursor ADDS value on top of a pure-price
EMA-trend base (the V24/V25 validated family), pure OHLC, no external feed.

Base = EMA trend: close vs ema_slow (direction from price only). Persistent
signal, fired as transition (engine semantics). 
Filter variant = same base, but only fire when the precursor ALSO agrees on the
same side:
    LONG : base + compression (hh_ratio < hh_max) + uptrend (price>ema)
    SHORT: base + exhaustion (ll_ratio >= ll_min) + downtrend (price<ema)
(For the filter we drop the extra slope gate — direction comes from the base.)

Question: does gating the base reduce trade count (selectivity) AND raise
per-trade OOS EV vs base alone? If yes -> precursor adds value as a filter.

Horizons swept for the 5% move: hold h in {30, 48, 72, 120} hours.
Cost 15bp. Train 60%/OOS 40% time split, per window FULL + trailing 1y/2y/3y.
Output: results/_precursor_filter_sweep.json
"""
import sqlite3, os, json
import numpy as np

BASE = "/home/hermes/BacktestingMCP"
DB = os.path.join(BASE, "data/crypto.db")
COST = 0.0015
SYMBOLS = ["BTCUSDT", "ETHUSDT"]

def ema(x, n):
    x = np.asarray(x, float); out = np.empty_like(x); a = 2/(n+1); e = x[0]
    for i, v in enumerate(x): e = a*v + (1-a)*e; out[i] = e
    return out

def load(sym):
    con = sqlite3.connect(DB)
    r = con.execute("SELECT timestamp,open,high,low,close,volume FROM market_data WHERE symbol=? AND timeframe='1h' ORDER BY timestamp",(sym,)).fetchall()
    con.close(); return r

def base_signal(rows, es):
    c = np.asarray([x[4] for x in rows]); slow = ema(c, es)
    st = np.where(c > slow, 1.0, np.where(c < slow, -1.0, 0.0))
    t = np.zeros(len(c))
    for i in range(1, len(c)):
        if st[i] != 0 and st[i] != st[i-1]: t[i] = st[i]
    return t

def filtered_signal(rows, es, K, hh, ll):
    h = np.asarray([x[2] for x in rows]); l = np.asarray([x[3] for x in rows])
    c = np.asarray([x[4] for x in rows]); slow = ema(c, es)
    st = np.where(c > slow, 1.0, np.where(c < slow, -1.0, 0.0))
    t = np.zeros(len(c))
    for i in range(max(K+2, es), len(c)):
        d = st[i]
        if d == 0 or d == st[i-1]: continue  # only fresh transitions, base dictates side
        seg_h = h[i-K:i]; seg_l = l[i-K:i]
        hhr = int((seg_h[1:] > seg_h[:-1]).sum())/K
        llr = int((seg_l[1:] < seg_l[:-1]).sum())/K
        if d > 0 and hhr < hh:     # LONG: compression
            t[i] = 1
        elif d < 0 and llr >= ll:  # SHORT: exhaustion
            t[i] = -1
    return t

def simulate(trans, rows, H):
    n = len(rows); c = np.asarray([x[4] for x in rows]); ts = [x[0] for x in rows]
    outs = []
    for i in range(1, n):
        d = trans[i]
        if d == 0: continue
        j = min(i + H, n-1)
        ret = (c[j]-c[i])/c[i]
        outs.append((d*ret - COST, ts[i]))
    return outs

def win_ev(trades, wlo, whi):
    inw = lambda ts: (wlo is None or ts >= wlo) and (whi is None or ts < whi)
    st = sorted(ts for (_, ts) in trades if inw(ts))
    if not st: return None
    cut = st[int(len(st)*0.60)]
    tr = [r for (r, ts) in trades if inw(ts) and ts < cut]
    oo = [r for (r, ts) in trades if inw(ts) and ts >= cut]
    if len(oo) < 10 or len(tr) < 10: return None
    return {"tr_n": len(tr), "tr_ev": sum(tr)/len(tr), "oo_n": len(oo), "oos_ev": sum(oo)/len(oo)}

def main():
    rows_by = {s: load(s) for s in SYMBOLS}
    now_epoch = min(max(x[0] for x in rows_by[s]) for s in SYMBOLS)
    wins = {"FULL": (0, None)}
    for y in [3,2,1]:
        wins[f"trail-{y}y"] = (int(now_epoch - y*365*24*3600), None)
    HORIZONS = [30, 48, 72, 120]
    EMSLOW = [20, 50, 100, 200]
    KK = [60, 120, 240]
    HHLL = [(0.45, 0.50), (0.42, 0.45), (0.48, 0.55)]
    print(f"filter sweep: base(EMA) vs base+precursor-filter, holds={HORIZONS}, cost={COST*10000:.0f}bp")
    out = {"wins": [w for w in wins], "horizons": HORIZONS, "rows": []}
    for es in EMSLOW:
        base_tr = {s: simulate(base_signal(rows_by[s], es), rows_by[s], max(HORIZONS)) for s in SYMBOLS}
        for H in HORIZONS:
            # recompute base for this H
            base_H = {s: simulate(base_signal(rows_by[s], es), rows_by[s], H) for s in SYMBOLS}
            for K in KK:
                for hh, ll in HHLL:
                    filt = {s: simulate(filtered_signal(rows_by[s], es, K, hh, ll), rows_by[s], H) for s in SYMBOLS}
                    rec = {"es": es, "H": H, "K": K, "hh": hh, "ll": ll, "wins": {}}
                    for wname, (wlo, whi) in wins.items():
                        b_tr, b_oo, f_tr, f_oo = [], [], [], []
                        for s in SYMBOLS:
                            inw = lambda ts: (wlo is None or ts>=wlo) and (whi is None or ts<whi)
                            bs = sorted(ts for (_,ts) in base_tr[s] if inw(ts))
                            if bs:
                                cut = bs[int(len(bs)*0.60)]
                                b_tr += [r for (r,ts) in base_tr[s] if inw(ts) and ts<cut]
                                b_oo += [r for (r,ts) in base_tr[s] if inw(ts) and ts>=cut]
                            fs = sorted(ts for (_,ts) in filt[s] if inw(ts))
                            if fs:
                                cut = fs[int(len(fs)*0.60)]
                                f_tr += [r for (r,ts) in filt[s] if inw(ts) and ts<cut]
                                f_oo += [r for (r,ts) in filt[s] if inw(ts) and ts>=cut]
                        if len(b_oo)>=10 and len(f_oo)>=10:
                            rec["wins"][wname] = {
                                "base": {"tr_n":len(b_tr),"tr_ev":sum(b_tr)/len(b_tr),
                                         "oo_n":len(b_oo),"oos_ev":sum(b_oo)/len(b_oo)},
                                "filt": {"tr_n":len(f_tr),"tr_ev":sum(f_tr)/len(f_tr),
                                         "oo_n":len(f_oo),"oos_ev":sum(f_oo)/len(f_oo)},
                            }
                    out["rows"].append(rec)
    # summary
    print("\n===== Does the precursor filter IMPROVE the base? (FULL window) =====")
    print("(filt_oos and base_oos in R/trade; want filt_oos>0, filt_oos>base_oos, filt trade-count much lower)")
    cand = []
    for r in out["rows"]:
        w = r["wins"].get("FULL")
        if not w: continue
        b, f = w["base"], w["filt"]
        sel_gain = 1.0 - f["oo_n"]/max(1,b["oo_n"])   # fraction of trades removed
        cand.append((f["oos_ev"]-b["oos_ev"], f["oos_ev"], b["oos_ev"], sel_gain, r, f, b))
    cand.sort(reverse=True, key=lambda x: x[0])
    print(f"{'es/H/K/hh/ll':<22}{'baseOOS':>8}{'filtOOS':>8}{'delta':>7}{'remov%':>8}{'filt_n':>7}")
    for delta, fo, bo, sel, r, f, b in cand[:15]:
        print(f"{r['es']:>3}/{r['H']}/{r['K']}/{r['hh']}/{r['ll']:<9}"
              f"{bo:>+8.4f}{fo:>+8.4f}{delta:>+7.4f}{sel*100:>7.0f}%{f['oo_n']:>7}")
    # summary across trails
    with open(os.path.join(BASE,"results/_precursor_filter_sweep.json"),"w") as fp:
        json.dump(out, fp, indent=2)
    print("\nwrote results/_precursor_filter_sweep.json")

if __name__ == "__main__":
    main()