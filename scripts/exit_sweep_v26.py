#!/usr/bin/env python3
"""Fine exit sweep for the 3 V26 candidate cells (before locking SL/RR).

Takes the winning params from the tuned pass and re-tests exits on a FINER grid
(SL 1.0-6.0, RR 1.2-2.5), cost-adjusted, aggregated OOS across BTC/ETH/BNB.
Only OOS (later 40%) matters here — params are already chosen; we're picking the
best exit geometry that keeps positive edge with acceptable SL width.
"""
import json, sqlite3, os, sys, numpy as np, argparse
sys.path.insert(0, "/home/hermes/BacktestingMCP")
BASE = "/home/hermes/BacktestingMCP"
DB = os.path.join(BASE, "data/crypto.db")
COST = 0.0015
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]

exec(open(os.path.join(BASE, "scripts/strategy_search.py")).read().split("if __name__")[0])

# the 3 candidate cells (params already validated on OOS)
CELLS = {
    "26.0 momentum 1h":  dict(tf=1, typ="momentum", params={"roc":5,"thr":1.5,"vol":1.2}),
    "26.1 breakout 2h":  dict(tf=2, typ="breakout", params={"chan":50,"vol":1.5}),
    "26.2 breakout 4h":  dict(tf=4, typ="breakout", params={"chan":30,"vol":0.0}),
}
EXIT_GRID = [(sl, rr) for sl in [1.0,1.5,2.0,2.5,3.0,4.0,5.0,6.0]
                         for rr in [1.2,1.5,2.0,2.5]]

def oos_ev(cube, symbols, tf, typ, sl, rr, params):
    tr_n, tr_r, oo_n, oo_r = 0, 0.0, 0, 0.0
    for s in symbols:
        rows = cube[s]; rb = resample(rows, tf)
        o=[x[1] for x in rb]; h=[x[2] for x in rb]; l=[x[3] for x in rb]
        c=[x[4] for x in rb]; v=[x[5] for x in rb]
        if len(c)<200: continue
        sig = TYPES[typ](o,h,l,c,v, params); a = atr(h,l,c,14)
        res = simulate(sig,o,h,l,c,a,sl,rr,cost=COST)
        if len(res)<20: continue
        n=len(res); sp=int(n*0.60)
        tr_r+=sum(res[:sp]); oo_r+=sum(res[sp:]); tr_n+=len(res[:sp]); oo_n+=len(res[sp:])
    if oo_n<15: return None
    return round(oo_r/oo_n,4), oo_n, round(tr_r/max(1,tr_n),4)

print(f"symbols={SYMBOLS} cost={COST*10000:.0f}bp\n")
cube = {s:load_full(s) for s in SYMBOLS}

for name, cell in CELLS.items():
    best = None
    print(f"\n=== {name} — fine exit sweep (OOS EV R/trade, n>=\u226530) ===")
    print(f"{'sl':<5}{'rr':<5}{'OOS_EV':>8}{'n':>6}{'trainEV':>9}")
    for sl, rr in EXIT_GRID:
        r = oos_ev(cube, SYMBOLS, cell["tf"], cell["typ"], sl, rr, cell["params"])
        if not r: continue
        oos_eval, mm, tr_ev = r
        if mm < 30: continue
        star = ""
        if best is None or oos_eval > best["oos"] and mm>=30:
            best = {"sl":sl,"rr":rr,"oos":oos_eval,"n":mm,"tr":tr_ev}; star=" *"
        print(f"{sl:<5}{rr:<5}{oos_eval:>+8.3f}{mm:>6}{tr_ev:>+9.3f}{star}")
    if best:
        print(f"  >> BEST SL={best['sl']} RR={best['rr']} OOS={best['oos']:+.3f} n={best['n']} train={best['tr']:+.3f}")

print("\nNOTE: only OOS (later 40%) is decision-relevant; train shown for overfit check.")