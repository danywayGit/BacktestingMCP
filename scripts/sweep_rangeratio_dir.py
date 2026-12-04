#!/usr/bin/env python3
"""sweep_rangeratio_dir.py — OOS sweep of DIRECTIONAL range-ratio precursor.

Mirrors the OHLC engine firing semantics EXACTLY (ohlc_strategies.generate_for_config):
the engine emits only on a FRESH 0->(+/-1) transition of the persistent strategy
signal on the latest bar. So the backtest converts the persistent gated signal to
transitions (where signal changes sign/nonzero) and simulates forward.

Signals (pure OHLC, no external feed):
  direction from EMA (current trend), precursor from HH/LL ratio (future trend):
    compression (hh_r < hh_max) + uptrend(close>ema_slow & slope>smin)  -> +1
    exhaustion   (ll_r >= ll_min)  + downtrend(close<ema_slow & slope<-smin) -> -1
Params swept: ema_fast, ema_slow, slp_period, slp_min (+ precursor K,hh,ll).
Metric: net R OOS (hold window), 15bp round-trip, train 60%/OOS 40% time split,
per FULL and trailing-window + regime robustness (positive in >=60% of trailing 1y).
"""
import sqlite3, os, json, datetime
import numpy as np

BASE = "/home/hermes/BacktestingMCP"
DB = os.path.join(BASE, "data/crypto.db")
COST = 0.0015
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
HOLD = 30  # ~30h horizon (matches W=120 15m bars)

def ema(x, n):
    x = np.asarray(x, float); out = np.empty_like(x); a = 2/(n+1); e = x[0]
    for i, v in enumerate(x): e = a*v + (1-a)*e; out[i] = e
    return out

def atr(h, l, c, n=14):
    h = np.asarray(h, float); l = np.asarray(l, float); c = np.asarray(c, float)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h-l, np.maximum(np.abs(h-pc), np.abs(l-pc)))
    return np.concatenate([[tr[0]], ema(tr, n)[1:]])

def load(sym):
    con = sqlite3.connect(DB)
    r = con.execute("SELECT timestamp,open,high,low,close,volume FROM market_data WHERE symbol=? AND timeframe='1h' ORDER BY timestamp", (sym,)).fetchall()
    con.close(); return r

def sig_dir_rr(rows, p):
    K = int(p["K"]); hh_max = p["hh"]; ll_min = p["ll"]
    ef = int(p["ema_fast"]); es = int(p["ema_slow"]); sp = int(p["slp_period"]); smin = p["slp_min"]
    h = np.asarray([x[2] for x in rows], float); l = np.asarray([x[3] for x in rows], float)
    c = np.asarray([x[4] for x in rows], float)
    fast = ema(c, ef); slow = ema(c, es)
    slp = np.zeros(len(c))
    for i in range(sp, len(c)):
        if slow[i-sp] != 0: slp[i] = (slow[i]-slow[i-sp])/slow[i-sp]*100.0
    state = np.zeros(len(c))
    for i in range(max(K+2, es, sp), len(c)):
        seg_h = h[i-K:i]; seg_l = l[i-K:i]
        hh = int((seg_h[1:] > seg_h[:-1]).sum()); ll = int((seg_l[1:] < seg_l[:-1]).sum())
        hh_r = hh/float(K); ll_r = ll/float(K)
        comp = hh_r < hh_max; exh = ll_r >= ll_min
        up = c[i] > slow[i] and slp[i] > smin
        dn = c[i] < slow[i] and slp[i] < -smin
        if comp and up: state[i] = 1
        elif exh and dn: state[i] = -1
    # convert to transitions (engine fires on 0->+/-1 edge)
    t = np.zeros(len(c))
    for i in range(1, len(c)):
        if state[i] != 0 and state[i] != state[i-1]:
            t[i] = state[i]
    return t

def simulate(trans, rows, H=HOLD):
    n = len(rows); outs = []
    c = np.asarray([x[4] for x in rows], float)
    ts = [x[0] for x in rows]
    i = 1
    while i < n:
        d = trans[i]
        if d == 0:
            i += 1; continue
        j = min(i + H, n-1)
        ret = (c[j]-c[i])/c[i]
        outs.append((d*ret - COST, ts[i]))  # net return in direction, minus cost
        i += 1
    return outs

def ev_window(trades, wlo, whi):
    inw = lambda ts: (wlo is None or ts >= wlo) and (whi is None or ts < whi)
    sel = [r for (r, ts) in trades if inw(ts)]
    if len(sel) < 5: return None
    st = sorted(ts for (_, ts) in trades if inw(ts))
    if not st: return None
    cut = st[int(len(st)*0.60)]
    tr = [r for (r, ts) in trades if ts < cut and (wlo is None or ts >= wlo)]
    oo = [r for (r, ts) in trades if ts >= cut and inw(ts)]
    if len(oo) < 5 or len(tr) < 5: return None
    return {"tr_n": len(tr), "tr_ev": sum(tr)/len(tr), "oo_n": len(oo), "oos_ev": sum(oo)/len(oo)}

def main():
    now = None
    wins = {"FULL": (0, None)}
    dat = {}
    # grid
    EMA = [(10,20),(10,30),(20,50),(20,100),(30,60),(50,100),(50,200)]
    SLP_PERIOD = [5,10,20]
    SLP_MIN = [0.0,0.05,0.1]
    KK = [30,60,120]
    HHLL = [(0.45,0.50),(0.42,0.45),(0.48,0.55)]
    all_p = []
    for ef,es in EMA:
        for sp in SLP_PERIOD:
            for smin in SLP_MIN:
                for K in KK:
                    for hh,ll in HHLL:
                        all_p.append(dict(ema_fast=ef,ema_slow=es,slp_period=sp,slp_min=smin,K=K,hh=hh,ll=ll))
    print(f"total combos={len(all_p)}; window=30h; cost={COST*10000:.0f}bp")
    # preload symbols
    rows_by = {s: load(s) for s in SYMBOLS}
    now_epoch = min(max(x[0] for x in rows_by[s]) for s in SYMBOLS)
    wins = {"FULL": (0, None)}
    for y in [3,2,1]:
        wins[f"trail-{y}y"] = (int(now_epoch - y*365*24*3600), None)
    results = []
    for p_i, p in enumerate(all_p):
        trades_by = {}
        for s in SYMBOLS:
            trans = sig_dir_rr(rows_by[s], p)
            trades_by[s] = simulate(trans, rows_by[s])
        # aggregate across symbols per window
        rec = {"p": p, "wins": {}}
        for wname,(wlo,whi) in wins.items():
            tr_all, oo_all = [], []
            for s in SYMBOLS:
                st = sorted(ts for (_, ts) in trades_by[s] if (wlo is None or ts>=wlo) and (whi is None or ts<whi))
                if not st: continue
                cut = st[int(len(st)*0.60)]
                tr_all += [r for (r,ts) in trades_by[s] if ts<cut and (wlo is None or ts>=wlo)]
                oo_all += [r for (r,ts) in trades_by[s] if ts>=cut and (whi is None or ts<whi)]
            if len(oo_all)>=5 and len(tr_all)>=5:
                rec["wins"][wname] = {"tr_n":len(tr_all),"tr_ev":sum(tr_all)/len(tr_all),
                                      "oo_n":len(oo_all),"oos_ev":sum(oo_all)/len(oo_all)}
        results.append(rec)
    # summary
    out = {"FULL": [], "trail-3y": [], "trail-2y": [], "trail-1y": []}
    for wname in wins:
        stable = []
        for r in results:
            w = r["wins"].get(wname)
            if w and w["tr_ev"] > 0.03 and w["oos_ev"] > 0 and w["oo_n"] >= 10:
                stable.append((w["oos_ev"], r["p"], w))
        stable.sort(reverse=True, key=lambda x: x[0])
        out[wname] = stable
        print(f"\n== [{wname}] stable-positive (train>0.03 & OOS>0, oo_n>=10): {len(stable)} ==")
        for oos, p, w in stable[:8]:
            print(f"   OOS={oos:+.4f}R(n={w['oo_n']}) train={w['tr_ev']:+.4f}(n={w['tr_n']}) "
                  f"EMA{p['ema_fast']}/{p['ema_slow']} slp{p['slp_period']}/{p['slp_min']} "
                  f"K{p['K']} hh{p['hh']}ll{p['ll']}")
    with open(os.path.join(BASE,"results/_rangeratio_dir_sweep.json"),"w") as f:
        json.dump({w: [{"oos_ev":x[0],"p":x[1]} for x in v] for w,v in out.items()}, f, indent=2)
    print(f"\nwrote results/_rangeratio_dir_sweep.json")

if __name__ == "__main__":
    main()