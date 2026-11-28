#!/usr/bin/env python3
"""Refresh OHLCV market_data for the symbols consumed by the OHLC-native
configs (V23/V24/V25, burgertype="ohlc"). Fetches the latest bars from Binance
and upserts them so the pure-OHLCV signal engine always sees a fresh last bar.

Why: ohlc_strategies.generate_for_config() reads the `market_data` table, and
nothing was refreshing it — the majors froze (BTC 22-Nov, ETH 14-Nov, BNB
11-Nov), so the fresh-transition gate never fired (0 signals in ~3 weeks).
This step closes that gap by refreshing the whitelist before each scan AND on
an hourly guard cron.

Usage:
    venv/bin/python scripts/refresh_ohlcv_majors.py          # default OHLC whitelist
    venv/bin/python scripts/refresh_ohlcv_majors.py BTC ETH   # specific symbols
"""
import os, sys, logging, argparse
from datetime import datetime, timezone, timedelta

sys.path.insert(0, "/home/hermes/BacktestingMCP")
BASE = "/home/hermes/BacktestingMCP"
for line in open(os.path.join(BASE, ".env")):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

from config.settings import TimeFrame
from src.data.downloader import download_crypto_data

logger = logging.getLogger("refresh_ohlcv")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def ohlc_whitelist() -> list:
    """Union of symbol_whitelist across enabled OHLC-native configs."""
    from src.edge_scanner.scoring_config import ALL_CONFIGS
    syms = []
    for cfg in ALL_CONFIGS.values():
        if getattr(cfg, "burgertype", "composite") == "ohlc" and cfg.is_enabled:
            for s in (cfg.symbol_whitelist or []):
                if s and s.upper() not in syms:
                    syms.append(s.upper())
    return syms


def refresh(symbols, lookback_days=40):
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=lookback_days)
    ok, fail = 0, 0
    for sym in symbols:
        usdt = sym if sym.upper().endswith("USDT") else f"{sym}USDT"
        try:
            df = download_crypto_data(
                usdt, TimeFrame.H1,
                start_date=start.strftime("%Y-%m-%d"),
                end_date=end.strftime("%Y-%m-%d"),
                exchange="binance",
            )
            last = df.index[-1] if len(df) else None
            if last is not None:
                logger.info("refreshed %s -> last bar %s (%d rows)", usdt, last, len(df))
                ok += 1
            else:
                logger.warning("no data for %s", usdt)
                fail += 1
        except Exception as e:
            logger.error("refresh failed %s: %s", usdt, e)
            fail += 1
    logger.info("done: ok=%d fail=%d", ok, fail)
    return ok, fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="*", help="base symbols to refresh (default: OHLC whitelist)")
    ap.add_argument("--lookback-days", type=int, default=40)
    args = ap.parse_args()
    symbols = [s.upper() for s in args.symbols] or ohlc_whitelist() or ["BTC", "ETH", "BNB"]
    logger.info("refreshing OHLCV for %d symbols: %s", len(symbols), symbols)
    ok, fail = refresh(symbols, args.lookback_days)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()