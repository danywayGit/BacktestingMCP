"""
Composite edge scoring.

Pipeline per scan cycle:
  1. Discover candidates from altFINS' screener (bullish + bearish
     SHORT_TERM_TREND filters) across its 2000+ symbol universe.
  2. Cross-check each candidate against altFINS' direct signal feed
     (the API equivalent of the altFINS VIP Telegram signal channel).
  3. Add on-chain exchange-flow bias from Santiment (net outflow reads
     bullish/accumulation, net inflow reads bearish/sell-pressure).
  4. Confirm with BacktestingMCP's own price/volume breakout scanners on
     real OHLCV (so the score isn't just trusting a third party).
  5. Combine into one composite score; symbols crossing the threshold in
     either direction become tracked signals (see store.py).

If ALTFINS_API_KEY isn't configured, falls back to a static symbol
universe and TA-only scoring so the scanner still works. SANTIMENT_API_KEY
is optional too -- on-chain component degrades to None per-symbol if
unset, unmapped (small-cap symbols), or unreachable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

from config.settings import CRYPTO_PAIRS, TimeFrame
from ..core.backtesting_engine import engine
from ..strategies.scanner import evaluate_scan
from ..integrations import altfins_client
from ..integrations.altfins_client import AltfinsError, parse_trend_score
from ..integrations import santiment_client
from ..integrations.santiment_client import SantimentError
from ..integrations import binance_funding
from .scoring_config import (
    ScoringConfig, ACTIVE_CONFIG, get_coin_type,
    is_stablecoin_or_stock, parse_trend_score_extended,
    parse_float as _safe_float_sc,
)
from ..integrations.binance_symbols import is_on_binance_futures, is_crypto_futures_symbol

# ── Per-process market data cache ─────────────────────────────────────────────
# The old flow called engine.get_data() once per (config × symbol) — 44 configs
# × 40 candidates = 1760 fetches per cycle, many of which hit the Binance
# downloader for symbols missing from the local DB. That made a "5-min" scan
# take 10+ minutes (exit 124 timeout every cycle, signals only every ~11 min).
# All configs share the same OHLCV window, so one fetch per symbol per cycle is
# enough. Cache keyed by (pair, timeframe, lookback_days).
_MARKET_DATA_CACHE: Dict[tuple, pd.DataFrame] = {}
_MARKET_DATA_LOCK = __import__("threading").Lock()


def _get_market_data_cached(pair: str, timeframe: TimeFrame, lookback_days: int) -> pd.DataFrame:
    """engine.get_data() with a per-process memo — one fetch per symbol per cycle.

    The lock around the miss-path prevents duplicate concurrent downloads
    (thread pool in multi_version_scan) hammering the Binance downloader and
    racing SQLite writes.
    """
    key = (pair, timeframe.value, lookback_days)
    if key in _MARKET_DATA_CACHE:
        return _MARKET_DATA_CACHE[key]
    with _MARKET_DATA_LOCK:
        if key in _MARKET_DATA_CACHE:  # double-checked: another thread fetched it
            return _MARKET_DATA_CACHE[key]
        end_date = datetime.now(timezone.utc)
        start_date = end_date - timedelta(days=lookback_days)
        data = engine.get_data(pair, timeframe, start_date, end_date)
        _MARKET_DATA_CACHE[key] = data
        return data

# ── Regime detection cache ─────────────────────────────────────────────────
_regime_cache: dict = {}
_regime_cache_time: datetime | None = None
REGIME_CACHE_TTL_SEC = 900  # 15 min cache lifetime

def _detect_regime_cached() -> dict:
    """Get the current market regime, with a 15-minute cache to avoid
    redundant OHLCV fetches during multi-symbol scans."""
    global _regime_cache, _regime_cache_time
    now = datetime.now(timezone.utc)
    if _regime_cache_time is not None and (now - _regime_cache_time).total_seconds() < REGIME_CACHE_TTL_SEC:
        return _regime_cache
    try:
        from .regime_detector import detect_regime
        _regime_cache = detect_regime('BTC/USDT', 'H1', 30)
        _regime_cache_time = now
    except Exception as exc:
        logger.warning("Regime detection failed: %s", exc)
        _regime_cache = {"regime": "UNKNOWN", "adx": 0.0, "volatility": 0.0,
                         "price_trend": 0.0, "confidence": 0.0}
        _regime_cache_time = now
    return _regime_cache


logger = logging.getLogger(__name__)

# Legacy module-level constants — kept for backward compat, sourced from ACTIVE_CONFIG.
TREND_WEIGHT = ACTIVE_CONFIG.trend_weight
VOLUME_RELATIVE_WEIGHT = ACTIVE_CONFIG.volume_relative_weight
VOLUME_RELATIVE_CAP = ACTIVE_CONFIG.volume_relative_cap
SCANNER_HIT_WEIGHT = ACTIVE_CONFIG.scanner_hit_weight
SIGNAL_FEED_WEIGHT = ACTIVE_CONFIG.signal_feed_weight
ONCHAIN_NETFLOW_WEIGHT = ACTIVE_CONFIG.onchain_netflow_weight
ONCHAIN_LOOKBACK_DAYS = 3
DEFAULT_MIN_ABS_SCORE = ACTIVE_CONFIG.min_abs_score

# ── Symbol blocklist ──────────────────────────────────────────────────────────
# Stablecoins and tokenized stocks produce meaningless trend/volume signals
# and must never be logged as tradeable candidates.
#
# Stablecoins: their "uptrend" is just peg maintenance noise.
# Tokenized stocks (xStock platform, suffix X/XUSDT or known tickers):
#   they are not available on Binance Futures and have no crypto liquidity.
def _is_blocked(symbol: str) -> bool:
    """Return True if symbol should never be scored — delegates to global blocklist in scoring_config."""
    if is_stablecoin_or_stock(symbol):
        return True
    if not is_on_binance_futures(symbol):
        return True
    # Tokenized US-stock perps (contractType=TRADIFI_PERPETUAL) exist on Futures but are
    # NOT tradeable through the crypto order path (API -4411 "Please sign TradFi-Perps
    # agreement"). Block them so the altFINS stock takeover never reaches the scorer.
    if not is_crypto_futures_symbol(symbol):
        return True
    return False


def _is_ohlc_config(config) -> bool:
    """True for OHLC-native configs (burgertype==\"ohlc\") that must NOT be scored
    through the altFINS composite path — they are driven by the OHLC strategy
    engine instead. Without this guard, a composite pass scores an OHLC config
    with min_abs_score=0 and fabricates a score-0 LONG/SHORT for every candidate."""
    return bool(getattr(config, "burgertype", "composite") == "ohlc")


@dataclass
class CandidateScore:
    symbol: str               # altFINS-style base symbol, e.g. "BTC"
    pair: str                 # exchange pair, e.g. "BTCUSDT"
    composite_score: float
    direction: Optional[str]  # "LONG" / "SHORT" / None
    last_close: Optional[float]
    components: Dict[str, Any] = field(default_factory=dict)
    config_version: str = "v1.0"   # which ScoringConfig produced this signal
    coin_type: str = "OTHER"        # LAYER1 / LAYER2 / DEFI / MEME / AI / etc.
    rr_ratio: float = 2.0           # Risk-reward ratio from the scoring config


def _altfins_to_pair(symbol: str) -> str:
    return f"{symbol.upper()}USDT"


def _pair_to_altfins(pair: str) -> str:
    return pair[:-4] if pair.upper().endswith("USDT") else pair


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return default


def _signal_feed_index(entries: List[Dict[str, Any]]) -> Dict[str, str]:
    """Map symbol -> 'BULLISH'/'BEARISH' from the raw signal feed payload.

    Verified against live altFINS API (Jun 2026). Real response fields:
      symbol, name, timestamp, direction (BULLISH/BEARISH),
      signalKey, signalName, lastPrice, priceChange, marketCap.

    A symbol may appear multiple times (different signal types); last entry
    wins, which is fine since we only need the directional bias.
    """
    index: Dict[str, str] = {}
    for entry in entries:
        symbol = entry.get("symbol")
        if not symbol:
            continue
        direction_raw = str(entry.get("direction", "")).upper()
        if "BULL" in direction_raw:
            index[str(symbol).upper()] = "BULLISH"
        elif "BEAR" in direction_raw:
            index[str(symbol).upper()] = "BEARISH"
    return index


def discover_candidates(per_side_size: int = 20, config: Optional[ScoringConfig] = None) -> Dict[str, Dict[str, Any]]:
    """Returns {altfins_symbol: row} for crypto candidates.

    PRIMARY source is the altFINS signal feed (get_signal_feed), which is
    crypto-rich. The screener (get_screener_data) has been flooded with tokenized
    US-stock perps (TRADIFI_PERPETUAL e.g. META/XOM/NVDA) since Nov 2026, so it no
    longer surfaces enough crypto on its own — it is kept only as a secondary source
    to enrich candidates. ALL candidates pass _is_blocked (stablecoin/stock/TradFi-perp
    filter + Binance crypto-futures membership), so tokenized stocks never enter scoring.
    Uses both sources together, then a static-universe fallback if altFINS is down.
    """
    cfg = config or ACTIVE_CONFIG

    candidates: Dict[str, Dict[str, Any]] = {}
    blocked: List[str] = []

    def _add(symbol: Optional[str], row: Dict[str, Any]) -> None:
        if not symbol:
            return
        if _is_blocked(symbol):
            blocked.append(symbol)
        else:
            candidates[str(symbol).upper()] = row

    # --- Primary: crypto-rich signal feed (drives discovery) ---
    try:
        feed_rows = altfins_client.get_signal_feed(size=max(per_side_size, 100), lookback="last 7 days")
        for row in feed_rows:
            _add(row.get("symbol"), row)
    except AltfinsError as exc:
        logger.warning("altFINS signal feed unavailable (%s); using screener + static fallback.", exc)

    # --- Secondary: screener (enrich from the broad universe) ---
    try:
        display_types = cfg.get_required_display_types()
        for direction in ("UP", "DOWN"):
            rows = altfins_client.get_screener_data(
                display_types=display_types,
                signal_filter_value=direction,
                size=per_side_size,
            )
            for row in rows:
                _add(row.get("symbol"), row)
    except AltfinsError as exc:
        logger.warning("altFINS screener unavailable (%s); static universe only for that leg.", exc)

    # --- Fallback: static crypto universe if both altFINS sources produced nothing ---
    if not candidates:
        logger.warning("discover_candidates: altFINS returned no tradeable candidates — using static crypto universe, TA-only.")
        for pair in CRYPTO_PAIRS:
            sym = _pair_to_altfins(pair)
            if not _is_blocked(sym):
                candidates[sym] = {}

    if blocked:
        logger.info("discover_candidates: blocked %d stablecoin/stock/TradFi symbols: %s", len(blocked), blocked[:10])
    logger.info("discover_candidates: %d tradeable crypto candidates (config=%s)", len(candidates), cfg.version)
    return candidates


def _filtered_result(
    symbol: str, pair: str, coin_type: str, config_version: str,
    components: Dict[str, Any],
) -> CandidateScore:
    """Build a filtered-out CandidateScore (score=0, direction=None)."""
    return CandidateScore(
        symbol=symbol, pair=pair, composite_score=0.0, direction=None,
        last_close=None, components=components,
        config_version=config_version, coin_type=coin_type,
    )


def _compute_atr_pct(data: pd.DataFrame, period: int = 14) -> float:
    """Compute ATR as a percentage of the latest close price.
    
    Returns ATR% (e.g. 0.5 means 0.5% of close price). Returns 0.0 if
    insufficient data.
    """
    if len(data) < period + 1:
        return 0.0
    high = data["High"].values
    low = data["Low"].values
    close = data["Close"].values
    tr = np.maximum(high[1:] - low[1:],
                    np.abs(high[1:] - close[:-1]),
                    np.abs(low[1:] - close[:-1]))
    if len(tr) < period:
        return 0.0
    atr = np.mean(tr[-period:])
    last_close = float(close[-1])
    if last_close == 0:
        return 0.0
    return (atr / last_close) * 100.0


def score_symbol(
    symbol: str,
    screener_row: Dict[str, Any],
    signal_feed_index: Dict[str, str],
    timeframe: TimeFrame,
    lookback_days: int,
    config: Optional[ScoringConfig] = None,
) -> CandidateScore:
    """Score a single symbol using the given ScoringConfig (defaults to ACTIVE_CONFIG)."""
    cfg = config or ACTIVE_CONFIG
    # OHLC-native configs are never composite-scored — the OHLC strategy engine
    # drives them (multi_version_scan._score_one_config bypasses score_symbol
    # for burgertype=ohlc; this guard is belt-and-suspenders for any other
    # caller, e.g. the single-version CLI path).
    if _is_ohlc_config(cfg):
        return _filtered_result(symbol, _altfins_to_pair(symbol), get_coin_type(symbol), cfg.version,
                                {"ohlc": True, "blocked": "composite path — use OHLC engine"})
    pair = _altfins_to_pair(symbol)
    coin_type = get_coin_type(symbol)
    components: Dict[str, Any] = {}
    score = 0.0
    direction: Optional[str] = None
    _precursor_passed: bool = True

    # Apply config filters before scoring — fail fast
    passes, filter_reason = cfg.passes_filters(symbol, screener_row)
    if not passes:
        components["filtered_out"] = filter_reason
        return CandidateScore(
            symbol=symbol, pair=pair, composite_score=0.0, direction=None,
            last_close=None, components=components,
            config_version=cfg.version, coin_type=coin_type,
        )

    additional = screener_row.get("additionalData", {}) if screener_row else {}
    trend_score = parse_trend_score(additional.get("SHORT_TERM_TREND"))
    volume_relative = _safe_float(additional.get("VOLUME_RELATIVE"), default=1.0)

    score += trend_score * cfg.trend_weight
    components["altfins_trend_score"] = trend_score

    vol_excess = min(max(volume_relative - 1.0, 0.0), cfg.volume_relative_cap)
    if trend_score != 0:
        score += vol_excess * cfg.volume_relative_weight * (1 if trend_score > 0 else -1)
    components["altfins_volume_relative"] = volume_relative

    feed_direction = signal_feed_index.get(symbol.upper())
    if feed_direction == "BULLISH":
        score += cfg.signal_feed_weight
    elif feed_direction == "BEARISH":
        score -= cfg.signal_feed_weight
    components["altfins_signal_feed"] = feed_direction

    netflow_ratio: Optional[float] = None
    altfins_score_so_far = score
    if santiment_client.slug_for(symbol) and abs(altfins_score_so_far) >= 2.0:
        try:
            onchain = santiment_client.get_onchain_snapshot(symbol, lookback_days=ONCHAIN_LOOKBACK_DAYS)
            inflow = onchain.get("exchange_inflow_usd", 0.0)
            outflow = onchain.get("exchange_outflow_usd", 0.0)
            total = inflow + outflow
            if total > 0:
                netflow_ratio = (outflow - inflow) / total
                score += netflow_ratio * cfg.onchain_netflow_weight
        except SantimentError as exc:
            logger.debug("No on-chain data for %s: %s", symbol, exc)
    components["onchain_netflow_ratio"] = netflow_ratio

    # Direction hint for scoring order: positive = bullish so far
    direction_hint = score

    # ── Funding Rate Mean-Reversion scoring (NEW in v8.0) ─────────────────
    funding_rate: Optional[float] = None
    funding_momentum: Optional[float] = None
    oi_change: Optional[float] = None
    if cfg.funding_rate_weight > 0 or cfg.funding_momentum_weight > 0 or cfg.oi_change_weight > 0:
        try:
            # Fetch funding data (cached 5 min in binance_funding module)
            fr = binance_funding.get_funding_rate(symbol)
            if fr is not None and (cfg.min_abs_funding_rate == 0 or abs(fr) >= cfg.min_abs_funding_rate):
                funding_rate = round(fr * 100, 3)  # Store as percentage (e.g., -0.6%)
                # Score contribution: extreme funding = strong positioning pressure
                # Shorts paying heavily (negative funding) = bullish for LONG
                # Longs paying heavily (positive funding) = bearish for SHORT
                fr_score = abs(fr) * 100 * cfg.funding_rate_weight
                if direction_hint >= 0:  # Bullish context
                    # Negative funding (shorts paying) = bullish
                    score += fr_score if fr < 0 else -fr_score * 0.5
                else:
                    score += fr_score if fr > 0 else -fr_score * 0.5

                # Funding momentum — is funding normalizing?
                mom = binance_funding.get_funding_momentum(symbol)
                if mom is not None and (cfg.min_funding_momentum == 0 or abs(mom) >= cfg.min_funding_momentum):
                    funding_momentum = round(mom * 10000, 2)  # Scaled for display
                    mom_score = abs(mom) * 10000 * cfg.funding_momentum_weight
                    # If direction matches momentum (e.g., LONG + funding rising), bonus
                    if (direction_hint >= 0 and mom > 0) or (direction_hint < 0 and mom < 0):
                        score += mom_score

                # OI change — OI declining = short covering (confirms LONG direction)
                oi = binance_funding.get_oi_change(symbol)
                if oi is not None and (cfg.max_oi_change == 0 or abs(oi) <= cfg.max_oi_change):
                    oi_change = round(oi * 100, 2)  # As percentage
                    oi_score = abs(oi) * 100 * cfg.oi_change_weight
                    # Declining OI (shorts covering) = bullish for LONG
                    if direction_hint >= 0 and oi < 0:
                        score += oi_score
                    elif direction_hint < 0 and oi > 0:
                        score += oi_score

                # Funding interval bonus — shorter intervals = more expensive = stronger signal
                if cfg.funding_interval_weight > 0:
                    interval = binance_funding.get_funding_interval(symbol)
                    if interval > 0:
                        interval_mult = 8.0 / interval  # 8h=1x, 4h=2x, 2h=4x, 1h=8x
                        score += interval_mult * cfg.funding_interval_weight

                # Pre-funding dip bonus — 15-45 min before funding when extreme
                if cfg.pre_funding_dip_weight > 0:
                    data = binance_funding.fetch_funding_rate(symbol)
                    if data and data.get("next_funding_time", 0) > 0:
                        now_ms = datetime.now(timezone.utc).timestamp() * 1000
                        gap_min = (data["next_funding_time"] - now_ms) / 60000
                        if 10 <= gap_min <= 50 and abs(fr) >= cfg.min_abs_funding_rate:
                            score += cfg.pre_funding_dip_weight

                # Interval switch bonus — interval decreased = volatility event
                if cfg.interval_switch_weight > 0:
                    change = binance_funding.detect_interval_change(symbol)
                    if change and change.get("changed"):
                        score += cfg.interval_switch_weight
        except Exception as exc:
            logger.debug("Funding scoring failed for %s: %s", symbol, exc)
    components["funding_rate"] = funding_rate
    components["funding_momentum"] = funding_momentum
    components["oi_change"] = oi_change

    # Extended scoring signals (ADX, OBV, RSI, TR/ATR, price momentum)
    extra_score, extra_components = cfg.compute_extended_score(additional, score, direction_hint)
    score += extra_score
    components.update(extra_components)

    last_close: Optional[float] = None
    try:
        raw_price = screener_row.get("lastPrice")
        if raw_price is not None:
            last_close = float(str(raw_price).replace(",", ""))
    except (TypeError, ValueError):
        pass

    triggered_scans: List[str] = []
    data = None
    try:
        end_date = datetime.now(timezone.utc)
        start_date = end_date - timedelta(days=lookback_days)
        data = _get_market_data_cached(pair, timeframe, lookback_days)
        if not data.empty:
            last_close = float(data["Close"].iloc[-1])
            scan_result = evaluate_scan(data, "all")
            triggered_scans = [name for name, details in scan_result.items() if details.get("triggered")]
            score += len(triggered_scans) * cfg.scanner_hit_weight

            # ATR volatility filter — reject low-volatility setups
            if cfg.min_atr_pct > 0:
                atr_val = _compute_atr_pct(data, period=14)
                if atr_val < cfg.min_atr_pct:
                    components["filtered_out"] = f"ATR%={atr_val:.2f}% < min={cfg.min_atr_pct}%"
                    return _filtered_result(symbol, pair, coin_type, cfg.version, components)

            # Volume divergence — leading indicator (catches moves before trend)
            div_adj = 0.0
            if cfg.volume_divergence_weight > 0 or cfg.smart_money_index_weight > 0 or cfg.low_float_squeeze_weight > 0:
                try:
                    from .volume_divergence import compute_divergence_score, compute_smart_money_index, is_low_float_squeeze, compute_volume_imbalance

                    if cfg.volume_divergence_weight > 0:
                        d_adj, d_details = compute_divergence_score(data)
                        div_adj += d_adj * cfg.volume_divergence_weight
                        components.update(d_details)

                    if cfg.smart_money_index_weight > 0:
                        sm_adj, sm_details = compute_smart_money_index(data)
                        div_adj += sm_adj * cfg.smart_money_index_weight
                        components.update(sm_details)

                    if cfg.low_float_squeeze_weight > 0:
                        is_sqz, sqz_score = is_low_float_squeeze(data, coin_type)
                        if is_sqz:
                            div_adj += sqz_score * cfg.low_float_squeeze_weight
                            components["low_float_squeeze"] = sqz_score

                    # Volume Imbalance — buying vs selling pressure proxy
                    # From the Interpretable Hypothesis-Driven Trading paper
                    if cfg.volume_imbalance_weight > 0:
                        imb = compute_volume_imbalance(data)
                        if direction == "LONG" and imb > 0.3:
                            bonus = imb * cfg.volume_imbalance_weight
                            div_adj += bonus
                            components["volume_imbalance"] = round(bonus, 3)
                        elif direction == "SHORT" and imb < -0.3:
                            bonus = abs(imb) * cfg.volume_imbalance_weight
                            div_adj += bonus
                            components["volume_imbalance"] = round(bonus, 3)
                        else:
                            components["volume_imbalance"] = 0.0

                    if div_adj != 0:
                        score += div_adj
                        components["volume_divergence_total"] = round(div_adj, 2)
                except Exception as exc:
                    logger.debug("Volume divergence computation failed: %s", exc)
    except Exception as exc:
        logger.warning("Could not fetch/scan OHLCV for %s: %s", pair, exc)
    components["backtestingmcp_scanner_hits"] = triggered_scans
    
    # Compute EMA20 position and volume accumulation for alert multi-source
    if data is not None and not data.empty:
        try:
            close = data["Close"].astype(float)
            high = data["High"].astype(float)
            low = data["Low"].astype(float)
            vol = data["Volume"].astype(float)
            ema20 = close.ewm(span=20, adjust=False).mean().iloc[-1]
            last_close = float(close.iloc[-1])
            components["price_above_ema20"] = bool(last_close > ema20)
            # Volume accumulation: volume increasing over last 3 candles
            vol_ma10 = vol.rolling(10).mean().iloc[-1]
            components["volume_relative_10ma"] = round(float(vol.iloc[-1] / vol_ma10) if vol_ma10 > 0 else 1.0, 2)
            vol_3 = vol.iloc[-3:].mean() if len(vol) >= 3 else 0
            components["volume_accumulation"] = bool(vol_3 > vol_ma10) if vol_ma10 > 0 else False

            # ── BB Squeeze Detection (20-period Bollinger) ──
            if cfg.bb_squeeze_min > 0 or cfg.bb_squeeze_weight > 0 or cfg.bb_position_weight > 0:
                bb_period = 20
                if len(close) >= bb_period + 5:
                    bb_sma = close.rolling(bb_period).mean().iloc[-1]
                    bb_std = close.rolling(bb_period).std(ddof=0).iloc[-1]
                    bb_upper = bb_sma + 2 * bb_std
                    bb_lower = bb_sma - 2 * bb_std
                    bb_width = (bb_upper - bb_lower) / bb_sma * 100  # %
                    
                    # BB position (%)
                    bb_pct = (last_close - bb_lower) / (bb_upper - bb_lower) * 100 if bb_std > 0 else 50.0
                    components["bb_position_pct"] = round(bb_pct, 1)
                    components["bb_width_pct"] = round(bb_width, 2)
                    
                    # BB squeeze: compare current BB width to trailing 60-period range
                    bb_widths = ((close.rolling(bb_period).std(ddof=0) * 4) / close.rolling(bb_period).mean() * 100)
                    bb_width_history = bb_widths.iloc[-60:] if len(bb_widths) >= 60 else bb_widths
                    if len(bb_width_history) > 5:
                        bb_min = bb_width_history.min()
                        bb_max = bb_width_history.max()
                        bb_range = bb_max - bb_min if bb_max > bb_min else 1.0
                        bb_percentile = (bb_width - bb_min) / bb_range * 100 if bb_range > 0 else 100.0
                        components["bb_percentile"] = round(bb_percentile, 1)
                        
                        # Was there a squeeze (width near min) that's now expanding?
                        if bb_percentile <= cfg.bb_squeeze_min:
                            components["bb_squeeze_detected"] = True
                        else:
                            components["bb_squeeze_detected"] = False
                        
                        # BB squeeze expansion score: if width was squeezed and expanding
                        if cfg.bb_squeeze_weight > 0:
                            # Check if squeeze happened in the last 10 periods
                            recent_tight = bb_widths.iloc[-10:].min() <= bb_min + bb_range * (cfg.bb_squeeze_min / 100) if bb_range > 0 else False
                            if recent_tight:
                                squeeze_score = min(bb_percentile / 100.0, 3.0) * cfg.bb_squeeze_weight
                                score += squeeze_score
                                components["bb_squeeze_score"] = round(squeeze_score, 2)
                    
                    # BB position score
                    if cfg.bb_position_weight > 0:
                        if direction is None:
                            # No direction yet — use trend bias
                            pass
                        pos_score = 0.0
                        # Near upper band (>80%) for LONG
                        if bb_pct > 80:
                            pos_score = (bb_pct - 80) / 20.0 * cfg.bb_position_weight
                        elif bb_pct < 20:
                            pos_score = -(20 - bb_pct) / 20.0 * cfg.bb_position_weight
                        if pos_score != 0:
                            score += pos_score
                            components["bb_position_score"] = round(pos_score, 2)

            # ── ATR Expansion Ratio ──
            if cfg.atr_expansion_weight > 0 and len(data) >= 28:
                atr_period = 14
                tr = pd.DataFrame({
                    "hl": high - low,
                    "hc": abs(high - close.shift(1)),
                    "lc": abs(low - close.shift(1)),
                }).max(axis=1)
                atr_14 = tr.rolling(atr_period).mean().iloc[-1]
                atr_28_avg = tr.rolling(28).mean().iloc[-1]
                atr_ratio = atr_14 / atr_28_avg if atr_28_avg > 0 else 1.0
                components["atr_expansion_ratio"] = round(atr_ratio, 2)
                if atr_ratio > 1.0:
                    atr_score = min(atr_ratio - 1.0, 2.0) * cfg.atr_expansion_weight
                    score += atr_score
                    components["atr_expansion_score"] = round(atr_score, 2)

            # ── Range-Ratio (HH/LL) precursor — OOS-validated 2026-10 ──
            # Only range-structure survived clean OOS. LONG-biased: reward EITHER
            # compression (few higher highs) OR exhaustion (many lower lows).
            if cfg.range_ratio_weight > 0 and len(data) >= cfg.range_ratio_lookback + 1:
                rr = cfg.range_ratio_lookback
                hh_count = int((high.to_numpy()[-(rr):] > high.to_numpy()[-(rr + 1):-1]).sum())
                ll_count = int((low.to_numpy()[-(rr):] < low.to_numpy()[-(rr + 1):-1]).sum())
                hh_ratio = hh_count / rr if rr > 0 else 0
                ll_ratio = ll_count / rr if rr > 0 else 0
                components["hh_ratio"] = round(hh_ratio, 3)
                components["ll_ratio"] = round(ll_ratio, 3)
                compression = max(cfg.range_hh_max - hh_ratio, 0.0)   # few HH → coiled
                exhaustion = max(ll_ratio - cfg.range_ll_min, 0.0)    # many LL → washed out
                range_intensity = max(compression / cfg.range_hh_max,
                                      exhaustion / (1.0 - cfg.range_ll_min)) if (cfg.range_hh_max > 0 and cfg.range_ll_min < 1.0) else 0.0
                if range_intensity > 0.0:
                    rr_score = min(range_intensity, 1.0) * cfg.range_ratio_weight
                    score += rr_score
                    components["range_ratio_score"] = round(rr_score, 3)
                    components["range_ratio_compression"] = round(compression, 3)
                    components["range_ratio_exhaustion"] = round(exhaustion, 3)

            # ── Multi-precursor validation ──
            if cfg.min_precursors > 0:
                precursor_count = 0
                if components.get("range_ratio_score", 0) > 0:
                    precursor_count += 1
                if components.get("bb_squeeze_score", 0) > 0:
                    precursor_count += 1
                if components.get("atr_expansion_score", 0) > 0:
                    precursor_count += 1
                if (components.get("volume_relative_10ma", 0) or 0) > 1.5:
                    precursor_count += 1
                if components.get("volume_accumulation", False):
                    precursor_count += 1
                if components.get("bb_position_score", 0) > 0:
                    precursor_count += 1
                components["precursor_count"] = precursor_count
                if precursor_count < cfg.min_precursors:
                    components["filtered_out"] = f"precursors={precursor_count} < min={cfg.min_precursors}"
                    # Don't return yet — liquidation may still fire
                    _precursor_passed = False
                else:
                    _precursor_passed = True
            else:
                _precursor_passed = True

            # ── Dynamic ATR adjustment ──
            if cfg.min_atr_pct > 0 and len(data) >= 60:
                tr_adj = pd.DataFrame({
                    "hl": high - low,
                    "hc": abs(high - close.shift(1)),
                    "lc": abs(low - close.shift(1)),
                }).max(axis=1)
                atr_pcts = (tr_adj.rolling(14).mean() / close) * 100
                atr_60 = atr_pcts.iloc[-60:] if len(atr_pcts) >= 60 else atr_pcts
                if len(atr_60) > 10:
                    atr_regime_low = atr_60.quantile(0.25)
                    atr_regime_high = atr_60.quantile(0.75)
                    components["atr_regime_low"] = round(atr_regime_low, 2)
                    components["atr_regime_high"] = round(atr_regime_high, 2)
                    current_atr_pct = atr_pcts.iloc[-1]
                    _effective_min = cfg.min_atr_pct
                    if current_atr_pct < atr_regime_low:
                        _effective_min = cfg.min_atr_pct * 0.7
                        components["atr_regime_adj"] = f"low-vol, min_atr {cfg.min_atr_pct}→{_effective_min:.3f}"
                    if current_atr_pct < _effective_min:
                        components["filtered_out"] = f"ATR%={current_atr_pct:.2f}% < eff min={_effective_min:.2f}%"
                        return _filtered_result(symbol, pair, coin_type, cfg.version, components)

        except Exception as exc:
            logger.debug("OHLCV/BB precursor computation failed for %s: %s", pair, exc)
    
    components["coin_type"] = coin_type

    # ── Liquidation Imbalance Score (from Binance WebSocket / REST) ──────────
    if cfg.liquidation_weight > 0:
        try:
            from ..integrations.binance_liq_ws import get_liquidation_cached
            liq_score, liq_comp = get_liquidation_cached(f"{symbol}USDT")
            if liq_score != 0.0:
                liq_bonus = liq_score * cfg.liquidation_weight
                score += liq_bonus
                components["liquidation_bonus"] = round(liq_bonus, 3)
            components.update(liq_comp)
        except Exception as exc:
            logger.debug("Liquidation scoring failed for %s: %s", symbol, exc)
            components["liq_pressure_score"] = 0.0
            components["liq_long_short_ratio"] = 0.0

    # ── Final precursor count check (including liquidation) ──
    if cfg.min_precursors > 0 and not _precursor_passed:
        # Re-check with liquidation data
        liq_val = abs(components.get("liq_pressure_score", 0))
        if liq_val == 0:
            liq_val = abs(components.get("liquidation_bonus", 0))
        if liq_val > 0.5:
            components["precursor_count"] = components.get("precursor_count", 0) + 1
            if components["precursor_count"] >= cfg.min_precursors:
                components["filtered_out"] = ""  # Clear the filter — liquidation saved it
                _precursor_passed = True
        if not _precursor_passed:
            return _filtered_result(symbol, pair, coin_type, cfg.version, components)

    # ── Chart Pattern Scoring (from altFINS TA scraper) ──────────────────
    chart_pattern_score = 0.0
    if cfg.chart_pattern_weight > 0:
        try:
            # Import the cached pattern data
            from .altfins_pattern_cache import get_pattern_for_symbol
            pattern = get_pattern_for_symbol(symbol)
            if pattern:
                outlook = pattern.get("outlook", "")
                stage = pattern.get("stage", "")
                pattern_type = pattern.get("pattern", "")
                
                # Score based on outlook direction + stage + per-cell success
                # multipliers (defaults reproduce the old flat 2x-split behavior,
                # so existing configs are unchanged).
                stage_u = stage.upper()
                outlook_u = outlook.upper()
                if outlook_u == "BULLISH":
                    mult = (cfg.chart_pattern_breakout_bull_mult
                            if stage_u == "BREAKOUT"
                            else cfg.chart_pattern_emerging_bull_mult)
                    chart_pattern_score = cfg.chart_pattern_weight * mult
                elif outlook_u == "BEARISH":
                    mult = (cfg.chart_pattern_breakout_bear_mult
                            if stage_u == "BREAKOUT"
                            else cfg.chart_pattern_emerging_bear_mult)
                    chart_pattern_score = -cfg.chart_pattern_weight * mult
                
                if chart_pattern_score != 0:
                    score += chart_pattern_score
                    components["chart_pattern"] = {
                        "outlook": outlook,
                        "pattern": pattern_type,
                        "stage": stage,
                        "score_bonus": round(chart_pattern_score, 1),
                    }
        except Exception as exc:
            logger.debug("Chart pattern scoring failed for %s: %s", symbol, exc)

    direction: Optional[str] = None

    # Apply config filters at scoring stage
    trend = components.get("altfins_trend_score", 0)
    if cfg.min_trend_abs_score > 0 and abs(trend) < cfg.min_trend_abs_score:
        components["failed_trend_min"] = f"|trend|={abs(trend):.0f} < min={cfg.min_trend_abs_score}"
    elif cfg.require_non_trend_confirmation and abs(trend) > 0:
        # At least one non-trend source must confirm
        vol = components.get("altfins_volume_relative", 0)
        feed = components.get("altfins_signal_feed")
        scanner = components.get("backtestingmcp_scanner_hits", [])
        netflow = components.get("onchain_netflow_ratio")
        has_confirmation = (
            vol > 1.0
            or (feed == "BULLISH" and trend > 0)
            or (feed == "BEARISH" and trend < 0)
            or len(scanner) > 0
            or (netflow is not None and abs(netflow) > 0.05)
        )
        if not has_confirmation:
            components["failed_confirmation"] = "no non-trend source confirms"

    # Direction assignment with separate SHORT threshold
    # Hard direction restriction: configs like V14.0/V22.0 (LONG-only) and
    # V14.1/V22.1 (SHORT-only) must NEVER produce the opposite direction,
    # even when the composite score strongly favors it. If the raw score
    # would fire the disallowed direction, we zero it (no signal) rather
    # than flip it — the config simply doesn't trade that way.
    short_min = cfg.short_min_abs_score if cfg.short_min_abs_score is not None else cfg.min_abs_score
    allowed = set(cfg.allowed_directions or ["LONG", "SHORT"])
    if "LONG" in allowed and score >= cfg.min_abs_score:
        direction = "LONG"
    elif "SHORT" in allowed and score <= -short_min:
        direction = "SHORT"
    else:
        # Score fired the disallowed direction (or was too weak) → no signal.
        components["direction_blocked"] = (
            f"score {score:+.1f} not in allowed_directions {sorted(allowed)}"
        )

    # ── Regime-aware direction bias ──────────────────────────────────────
    # In BEAR_TRENDING, SHORT signals get a bonus and LONG signals get a penalty
    # In BULL_TRENDING, the reverse applies.
    regime_info = _detect_regime_cached()
    regime = regime_info.get("regime", "UNKNOWN")
    if direction == "SHORT" and regime == "BEAR_TRENDING" and cfg.regime_dir_bear_short_bonus > 0:
        score += cfg.regime_dir_bear_short_bonus
        components["regime_bias"] = f"bear+short={cfg.regime_dir_bear_short_bonus:+.0f}"
    elif direction == "LONG" and regime == "BEAR_TRENDING" and cfg.regime_dir_bear_long_penalty > 0:
        score -= cfg.regime_dir_bear_long_penalty
        components["regime_bias"] = f"bear+long={-cfg.regime_dir_bear_long_penalty:+.0f}"
    elif direction == "LONG" and regime == "BULL_TRENDING" and cfg.regime_dir_bull_long_bonus > 0:
        score += cfg.regime_dir_bull_long_bonus
        components["regime_bias"] = f"bull+long={cfg.regime_dir_bull_long_bonus:+.0f}"
    elif direction == "SHORT" and regime == "BULL_TRENDING" and cfg.regime_dir_bull_short_penalty > 0:
        score -= cfg.regime_dir_bull_short_penalty
        components["regime_bias"] = f"bull+short={-cfg.regime_dir_bull_short_penalty:+.0f}"
    components["regime"] = regime

    return CandidateScore(
        symbol=symbol,
        pair=pair,
        composite_score=round(score, 2),
        direction=direction,
        last_close=last_close,
        components=components,
        config_version=cfg.version,
        coin_type=coin_type,
        rr_ratio=cfg.rr_ratio,
    )


def run_composite_scan(
    timeframe: TimeFrame = TimeFrame.H1,
    lookback_days: int = 30,
    per_side_size: int = 20,
    config: Optional[ScoringConfig] = None,
) -> List[CandidateScore]:
    """Run a full scan cycle using the given config (defaults to ACTIVE_CONFIG)."""
    cfg = config or ACTIVE_CONFIG
    candidates = discover_candidates(per_side_size=per_side_size, config=cfg)

    try:
        feed_index = _signal_feed_index(altfins_client.get_signal_feed(size=100, lookback="last 7 days"))
    except AltfinsError:
        feed_index = {}

    results = [
        score_symbol(symbol, row, feed_index, timeframe, lookback_days, config=cfg)
        for symbol, row in candidates.items()
    ]
    results.sort(key=lambda c: abs(c.composite_score), reverse=True)
    return results


def run_all_versions(
    timeframe: TimeFrame = TimeFrame.H1,
    lookback_days: int = 30,
    per_side_size: int = 20,
    configs: Optional[List[ScoringConfig]] = None,
) -> Dict[str, List[CandidateScore]]:
    """Score candidates against ALL config versions in a single API round-trip.

    This is the parallel multi-version scan:
      1. One altFINS screener call fetches candidates with the union of all
         required display_types across all configs.
      2. One altFINS signal feed call fetches the feed index.
      3. Each config independently scores the same candidate pool.
      4. Returns {version: [CandidateScore, ...]} for every config.

    This is far more efficient than calling run_composite_scan() 14 times
    (which would make 14× altFINS API calls and 14× OHLCV downloads).
    OHLCV data is cached in SQLite after the first download, so only new
    symbols pay a download cost on the first cycle.
    """
    from .scoring_config import ALL_CONFIGS

    all_cfgs: List[ScoringConfig] = configs or list(ALL_CONFIGS.values())

    # ── Step 1: union of all display_types needed across all configs ──────
    all_display_types: List[str] = []
    for cfg in all_cfgs:
        for dt in cfg.get_required_display_types():
            if dt not in all_display_types:
                all_display_types.append(dt)

    # Use the baseline config as the "driver" for discovery (broadest universe)
    # but pass the union of display_types so every config has its fields.
    logger.info("run_all_versions: %d configs, %d display_types, fetching candidates...",
                len(all_cfgs), len(all_display_types))

    # Fetch candidates once with the full display_type union
    candidates: Dict[str, Dict[str, Any]] = {}
    blocked: List[str] = []
    try:
        for direction in ("UP", "DOWN"):
            rows = altfins_client.get_screener_data(
                display_types=all_display_types,
                signal_filter_value=direction,
                size=per_side_size,
            )
            for row in rows:
                symbol = row.get("symbol")
                if not symbol:
                    continue
                if _is_blocked(symbol):
                    blocked.append(symbol)
                else:
                    candidates[symbol.upper()] = row
    except AltfinsError as exc:
        logger.warning("altFINS unavailable (%s); falling back to static universe.", exc)
        for pair in CRYPTO_PAIRS:
            sym = _pair_to_altfins(pair)
            if not _is_blocked(sym):
                candidates[sym] = {}

    if blocked:
        logger.info("run_all_versions: blocked %d stablecoin/stock symbols", len(blocked))
    logger.info("run_all_versions: %d candidates → scoring across %d versions",
                len(candidates), len(all_cfgs))

    # ── Step 2: one signal feed fetch shared by all configs ───────────────
    try:
        feed_index = _signal_feed_index(
            altfins_client.get_signal_feed(size=100, lookback="last 7 days")
        )
    except AltfinsError:
        feed_index = {}

    # ── Step 3: score each config against the shared candidate pool ───────
    results: Dict[str, List[CandidateScore]] = {}
    for cfg in all_cfgs:
        version_scores = [
            score_symbol(symbol, row, feed_index, timeframe, lookback_days, config=cfg)
            for symbol, row in candidates.items()
        ]
        version_scores.sort(key=lambda c: abs(c.composite_score), reverse=True)
        results[cfg.version] = version_scores
        actionable = sum(1 for s in version_scores if s.direction is not None)
        logger.info("  %s → %d actionable signals", cfg.version, actionable)

    return results
