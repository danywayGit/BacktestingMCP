"""
Edge Scanner → Trading-WebHook-Bot bridge.

Multi-config priority system with:
- SHORT signals supported (uses ABS score for ranking)
- Live R:R validation at send time (rejects degraded trades)
- Built-in retry on HTTP failures
- Fresh entry price from Binance at send time
- Min effective R:R floor to reject stale setups
"""
import httpx, json, logging, sqlite3, time, os
from datetime import datetime, timezone
from typing import Optional, Dict, List, Tuple, Set
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

load_dotenv()  # WEBHOOK_KEY lives in gitignored .env (never a literal in code)

# ── Config ──
WEBHOOK_URL = "http://109.123.229.200/webhook"
# Bot webhook key — from gitignored .env, NOT hardcoded (git-secret-guard).
WEBHOOK_KEY = os.environ.get("WEBHOOK_KEY", "")
EXCHANGE = "Binance"
STRATEGY = "EdgeScanner"
DB_PATH = "/home/hermes/BacktestingMCP/data/crypto.db"

# ── Execution mode (account type + market) ──────────────────────────────────
# The edge scanner can route signals to any of 5 execution modes. Each mode
# maps to the bot-valid AccountType (Standard | CopyTrading | Demo | TestNet)
# plus a MarketType (Futures | Spot) so the bot knows where to execute.
#
#   mode               AccountType    MarketType   Meaning
#   testnet            TestNet        Futures      TestNet futures (default)
#   copytrading_futures CopyTrading   Futures      Copy-trading futures account
#   copytrading_spot    CopyTrading   Spot         Copy-trading spot account
#   futures_prod        Standard      Futures      Production futures account
#   spot_prod           Standard      Spot         Production spot account
#
# Override with env var WEBHOOK_EXECUTION_MODE (e.g. in .env or edge_scan.sh).
EXECUTION_MODES = {
    "testnet":               {"account_type": "TestNet",     "market_type": "Futures"},
    "copytrading_futures":   {"account_type": "CopyTrading", "market_type": "Futures"},
    "copytrading_spot":      {"account_type": "CopyTrading", "market_type": "Spot"},
    "futures_prod":          {"account_type": "Standard",    "market_type": "Futures"},
    "spot_prod":             {"account_type": "Standard",    "market_type": "Spot"},
}
import os as _os
_EXECUTION_MODE = _os.getenv("WEBHOOK_EXECUTION_MODE", "testnet").strip().lower()
_EXEC_MODE_CFG = EXECUTION_MODES.get(_EXECUTION_MODE, EXECUTION_MODES["testnet"])
ACCOUNT_TYPE = _EXEC_MODE_CFG["account_type"]     # bot-valid AccountType
MARKET_TYPE = _EXEC_MODE_CFG["market_type"]        # Futures | Spot
# TestNet symbol validation only applies in testnet mode (the testnet
# exchangeInfo symbol list differs from prod).
TESTNET_MODE = (ACCOUNT_TYPE == "TestNet")

CONFIG_PRIORITY = [
    # OHLC-native forward-test (Nov 2026): V25 direction-specific family
    # (tuned on train-60 / OOS-validated on 40%, cost-adjusted). V25.0/25.1
    # MA-cross 12h L/S, V25.2/25.3 Mean-rev 1h L/S, V25.4 Momentum 2h LONG.
    # Higher score floor (8.0) so the low-frequency OHLC signals only send on
    # real setups; quality-over-quantity per Didier. Replaces the both-direction
    # V23.0/V23.1 (now disabled).
    ("25.0", 8.0, "V25.0 MA-Cross LONG"),  ("25.1", 8.0, "V25.1 MA-Cross SHORT"),
    ("25.2", 8.0, "V25.2 MeanRev LONG"),   ("25.3", 8.0, "V25.3 MeanRev SHORT"),
    ("25.4", 8.0, "V25.4 Momentum LONG"),
    # V26 high-frequency volume engines (2026-11-28, OOS-validated + fine exit sweep).
    ("26.0", 8.0, "V26.0 Momentum FAST 1h LONG"), ("26.1", 8.0, "V26.1 Breakout 2h LONG"),
    ("26.2", 8.0, "V26.2 Breakout 4h LONG"),
    # Featured edge (Nov 2026): 1.5 = only stat-confirmed + current-regime winner
    # (6,927 resolved, WR 54.6%, CI-lo 52.6%, 57.3% last-30d). 1.4 = challenger
    # (55% last-30d). 2.2 / 13.0 = proven executed grinders. Deprioritized rest
    # stay Discovery-eligible (regime may rotate back), NOT bet-on.
    ("1.5", 7.0, "V1.5 Conservative R:R"),    ("1.4", 7.0, "V1.4 Scanner-Focused"),
    ("2.2", 7.0, "V2.2 Soft MT Alignment"),   ("13.0", 7.0, "V13.0 Auto-Evolved"),
    ("3.1", 7.0, "V3.1 ADX Trend"),         ("4.1", 7.0, "V4.1 Breakout+Vol"),
    ("5.1", 7.0, "V5.1 AI-focused"),         ("6.1", 7.0, "V6.1 Breakout Momentum"),
    ("2.1", 7.0, "V2.1 MT Alignment"),       ("4.0", 7.0, "V4.0 TR/ATR Breakout"),
    ("8.0", 7.0, "V8.0 Funding Rate"),
    ("6.0", 7.0, "V6.0 Pullback"),           ("3.2", 7.0, "V3.2 Soft ADX"),
    ("5.2", 7.0, "V5.2 Balanced DeFi/AI"),   ("6.2", 7.0, "V6.2 Pullback Strat"),
    ("14.0", 7.0, "V14.0 Precursor BTC/ETH"),("14.1", 7.0, "V14.1 Precursor SHORT BTC/ETH"),
    ("5.0", 7.0, "V5.0 DEFI-focused"),
    ("10.0", 7.0, "V10.0 Chart Patterns"),   ("12.0", 7.0, "V12.0 Optimized Pro V2"),
    ("16.0", 7.0, "V16.0 Vol Squeeze"),      ("11.0", 7.0, "V11.0 Optimized Pro"),
    ("22.0", 7.0, "V22.0 Liquidation LONG"), ("22.1", 7.0, "V22.1 Liquidation SHORT"),
    ("22.2", 7.0, "V22.2 Liquidation Squeeze (agg)"),
    ("1.1", 7.0, "V1.1 Volume-Weighted"), ("1.2", 7.0, "V1.2 Signal-Focused"), ("1.3", 7.0, "V1.3 On-Chain"),
    ("7.2", 7.0, "V7.2 Filtered Quality"), ("7.5", 7.0, "V7.5 LLM Quality Gate"),
    ("7.6", 7.0, "V7.6 LLM Evolved"), ("7.8", 7.0, "V7.8 LLM Evolved v2"),
    ("3.3", 7.0, "V3.3 LLM ADX"), ("3.5", 7.0, "V3.5 LLM ADX v2"), ("6.4", 7.0, "V6.4 Flat Killer"),
    ("20.0", 5.0, "V20.0 Time-of-Day"), ("19.0", 5.0, "V19.0 Ratio Arb"),
    ("18.0", 7.0, "V18.0 Mean Reversion"), ("17.0", 7.0, "V17.0 Liquidation"),
    ("15.0", 7.0, "V15.0 Multi-TF"), ("9.0", 7.0, "V9.0 Vol Imbalance"),
]

MAX_SIGNALS_PER_BATCH = 8
MAX_SCORE_CAP = 15.0
# Hard exclusions at send time: manual list + ALL CoinGecko-confirmed wrapped
# tokens (WBETH, WBTC, ...) + stablecoins. Wrapped derivatives and stablecoins
# never go to the bot.
from src.edge_scanner.scoring_config import WRAPPED_SYMBOLS, STABLECOIN_SYMBOLS  # noqa: E402
EXCLUDED_SYMBOLS = (
    {"BTWUSDT", "EULUSDT", "EIGENUSDT", "MORPHOUSDT", "DGBUSDT"}
    | set(WRAPPED_SYMBOLS) | set(STABLECOIN_SYMBOLS)
)
MAX_SLIPPAGE_PCT = 0.5
MIN_EFFECTIVE_RR = 1.1   # Reject if effective R:R < 1.1 at send time (matches bot's min_risk_reward=1.1)
HTTP_RETRIES = 3
HTTP_RETRY_DELAY = 1.0
# Short cooldown for symbols with a sent-but-unopened signal (B2). A symbol the
# bot did NOT open (rejected at execution: concurrency/validation/slippage) only
# holds its slot for this long, instead of the full 24h tracking horizon.
SIGNAL_COOLDOWN_HOURS = 2.0

# ── Prop-route score floor ───────────────────────────────────────────────
# Prop firms run on smaller (challenge) capital with strict daily drawdown
# caps (5%). Rising the effective signal-conviction threshold from the default
# 7.0 to 8.0 filters the low-confidence tail — fewer, higher-conviction trades.
# Binance testnet keeps the default 7.0 (wider exposure is the point on the
# sandbox). Applied in _route_min_score() below.
PROP_ROUTE_MIN_SCORE = 8.0

# ── Prop symbol blocklist (Oct 2026) ─────────────────────────────────────
# Symbols with net-negative realized PnL across the prop book (6-week ledgers):
# ZEC -165 / ADA -138 (on BOTH firms) / SOL -131 / DOGE -28 / HYPE -30 / UNI -13.
# Excluded from ALL prop routes. Majors-first: keep BTC/ETH/BNB/SOL/LTC/XRP per
# the big-symbol thesis (SOL's Hyro loss was one config's short-sample, not a
# structural bleed on a top-5 major). Quality-over-quantity + data-driven.
PROP_FIRM_EXCLUDED = {"ZEC", "ADA", "HYPE", "DOGE", "UNI"}


def _route_min_score(base_min_score: float, route: str) -> float:
    """Raise the score floor for prop routes (Bybit/Velotrade/Bitfunded)."""
    if route in ("bybit", "velotrade", "bitfunded"):
        return max(base_min_score, PROP_ROUTE_MIN_SCORE)
    return base_min_score


# ── Bybit / HyroTrader dual-route (Aug 2026) ─────────────────────────────
# Binance testnet keeps sending ALL configs (up to 8/batch). The Bybit route
# sends only the BEST configs (Option A — top 3 by WR) to the HyroTrader
# 10k challenge (Demo account). Bot-side enforces: 5 concurrent, 0.5%/trade,
# daily -3% halt, challenge -5% lost, low-cap filter, fail-closed.
# Toggle: set BYBIT_ROUTE=0 in the env to disable the Bybit pass.
BYBIT_ROUTE = _os.getenv("BYBIT_ROUTE", "1").strip().lower() in ("1", "true", "yes", "on")
# Didier (Nov 2026): prop routing PAUSED pending signal quality. ALL prop config
# lists drop 1.3 PERMANENTLY — it is the confirmed account-killer on real money
# (Bybit −284 over 32, Velotrade −70 over 21) despite +58 on testnet. List is now
# the realized per-firm winners: 1.4 (+136 Bybit) / 2.2 (+54 Bybit). Mirror is
# Bybit-driven (select_signals(route="bybit") once, mirrored to all firms).
BYBIT_CONFIGS = ["2.2", "1.4"]
BYBIT_MAX_SIGNALS = 2                    # matches the 2-config set
BYBIT_EXCHANGE = "Bybit"                 # routes to trade_bybit adapter
BYBIT_ACCOUNT_TYPE = "Demo"              # HyroTrader 10k challenge (mainnet demo)

# ── Velotrade / DXtrade route (best ALGO fit: full API, no SL mandate, no
# consistency rule) ─────────────────────────────────────────────────────────
# OFF by default (VELOTRADE_ROUTE=0). Do NOT enable until:
#   1. A Velotrade API key is added to the server DB (exchange='Velotrade').
#   2. The live DXtrade instrument list is verified (symbol mapper below).
# Routes to the trade_dxtrade adapter via Exchange: Velotrade.
VELOTRADE_ROUTE = _os.getenv("VELOTRADE_ROUTE", "0").strip().lower() in ("1", "true", "yes", "on")
# Didier (Nov 2026): 1.3 dropped PERMANENTLY (account-killer). 1.2 is the real
# Velotrade winner (+100 over 10) — NOT in the old list. 2.2 supported across venues.
VELOTRADE_CONFIGS = ["1.2", "2.2"]
VELOTRADE_MAX_SIGNALS = 2
VELOTRADE_EXCHANGE = "Velotrade"           # routes to trade_dxtrade adapter
VELOTRADE_ACCOUNT_TYPE = "Standard"        # live funded account (or set to Demo for testing)
# DXtrade crypto instruments are <BASE>USD with NO slash (BTCUSD, SOLUSD,
# DOGEUSD) — NOT Binance-style baseUSDT and NOT base/USD. Quantities are raw
# coin units. Verified live on account default:130158525 (Aug 2026).
def dx_symbol(base_or_baseusdt: str) -> str:
    b = base_or_baseusdt.upper()
    if b.endswith("USDT"):
        b = b[:-4]
    if b.endswith("USD"):
        b = b[:-3]
    return f"{b}USD"

# ── Bitfunded / TinyTrader route (25k Intermediate Two-Step Stage-1, UserID 44) ─
# OFF by default (BITFUNDED_ROUTE=0). Do NOT enable until:
#   1. The Bitfunded circuit breaker (risk/bitfunded_risk.py) is DEPLOYED on
#      the bot server — daily -4% / max -8%, UTC+8 reset, fail-closed.
#   2. A live dry-run (bridge --dry-run + /api/bitfunded_risk read-only)
#      confirms balance, keys, and the breaker all resolve.
# Stamps Exchange=Bitfunded + AccountType=Standard so the bot's router uses
# the trade_bitfunded adapter on the Danyway_Bitfunded (UserID 44) challenge,
# whose 5% daily / 10% max / 15% weekly RiskLimits and the breaker protect it.
BITFUNDED_ROUTE = _os.getenv("BITFUNDED_ROUTE", "0").strip().lower() in ("1", "true", "yes", "on")
# Didier (Nov 2026): 1.3 dropped PERMANENTLY (account-killer). Mirrors Bybit's
# realized winners (1.4/2.2) since no Bitfunded config-by-config data survived.
BITFUNDED_CONFIGS = ["2.2", "1.4"]
BITFUNDED_MAX_SIGNALS = 2
BITFUNDED_EXCHANGE = "Bitfunded"          # routes to trade_bitfunded adapter
BITFUNDED_ACCOUNT_TYPE = "Standard"       # live simulated account (25k Intermediate Two-Step)
BITFUNDED_USER_ID = 44                    # Danyway_Bitfunded (risk isolation)

# ── Live price cache ──
_live_price_cache: Dict[str, float] = {}
_live_price_cache_time: Optional[datetime] = None
PRICE_CACHE_TTL = 5  # seconds


def _get_live_price(symbol: str) -> Optional[float]:
    """Fetch live mark price from Binance, with short cache."""
    global _live_price_cache, _live_price_cache_time
    now = datetime.now(timezone.utc)
    if _live_price_cache and _live_price_cache_time and \
       (now - _live_price_cache_time).total_seconds() < PRICE_CACHE_TTL and \
       symbol in _live_price_cache:
        return _live_price_cache[symbol]
    try:
        resp = httpx.get(
            f"https://fapi.binance.com/fapi/v1/premiumIndex",
            params={"symbol": f"{symbol}USDT"}, timeout=5,
        )
        if resp.status_code == 200:
            price = float(resp.json().get("markPrice", 0))
            if price > 0:
                _live_price_cache[symbol] = price
                _live_price_cache_time = now
                return price
    except Exception:
        pass
    return None


# ── DB ──
def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_webhook_column():
    db = get_db()
    try:
        db.execute("ALTER TABLE edge_signals ADD COLUMN webhook_sent_at TIMESTAMP")
        db.commit()
        logger.info("Added webhook_sent_at column")
    except sqlite3.OperationalError:
        pass
    finally:
        db.close()


def get_pending_signals_for_config(version: str, min_score: float,
                                   cooldown_symbols: Optional[set] = None) -> List[Dict]:
    """Fetch pending signals for a config version — supports both LONG and SHORT.

    SHORT scores are negative (e.g., -11.3). We use ABS() so that
    |score| >= min_score works for both directions. Direction filtering
    is handled by the caller via the priority config's score sign.

    LIMIT is 50 (was 10) because open-position symbols are filtered in SQL
    (cooldown_symbols) — with LIMIT 10, LONGs always filled the top-10 and
    SHORTs (like MAGMA/GRASS -7.3) never got considered → direction
    starvation. Now open-position symbols are excluded BEFORE the limit.
    """
    db = get_db()
    params: list = [version, min_score]
    cooldown_clause = ""
    if cooldown_symbols:
        placeholders = ",".join("?" for _ in cooldown_symbols)
        cooldown_clause = f"AND symbol NOT IN ({placeholders})"
        params.extend(cooldown_symbols)
    rows = db.execute(f"""
        SELECT id, symbol, direction, entry_price, stop_price, target_price,
               composite_score, config_version, created_at
        FROM edge_signals
        WHERE config_version = ?
          AND outcome IS NULL
          AND ABS(composite_score) >= ?
          AND entry_price > 0
          AND stop_price > 0
          AND target_price > 0
          AND webhook_sent_at IS NULL
          AND created_at > datetime('now', '-2 hours')
          {cooldown_clause}
        ORDER BY ABS(composite_score) DESC
        LIMIT 50
    """, params).fetchall()
    db.close()
    return [dict(r) for r in rows]


def _bot_base() -> str:
    """Base URL of the Trading-WebHook-Bot (same host as the webhook)."""
    return WEBHOOK_URL.rsplit("/", 1)[0] if "/webhook" in WEBHOOK_URL else WEBHOOK_URL


# Short-TTL cache for live-position lookups — positions don't change during a
# single bridge run, and repeated API calls in one run risk a timeout/rate-limit.
_live_pos_cache: Dict[str, tuple] = {}   # exchange -> (timestamp, set)
_LIVE_POS_TTL = 30  # seconds


def get_live_position_symbols(exchange: str = "Binance", user_id: Optional[int] = None) -> set:
    """Query the bot for ACTUAL live open positions on the given exchange.

    Binance → GET /api/positions          (list of {Symbol})
    Bybit   → GET /api/bybit_risk?account_type=Demo&user_id=<hyrotrader uid>
              (open_positions[{symbol}])

    Per-firm users: Bybit/HyroTrader = UserID 43 (Danyway_HyroTrader). Returns
    set of BARE symbols (e.g. {'BTC','ETH'}). On any API failure, returns an
    empty set (fail-open) so a transient bot/network error does not stall the
    entire signal pipeline — the bot's own risk/ownership checks remain the
    authoritative guard against duplicate positions.
    """
    import httpx, time
    base = _bot_base()
    cache_key = f"{exchange}:{user_id or 'default'}"
    _now = time.time()
    if cache_key in _live_pos_cache:
        _ts, _cached = _live_pos_cache[cache_key]
        if _now - _ts < _LIVE_POS_TTL:
            return _cached

    def _get(url, params, timeout=15):
        last = None
        for attempt in range(2):
            try:
                r = httpx.get(url, params=params, timeout=timeout)
                if r.status_code == 200:
                    return r
                last = r
            except Exception as e:
                last = e
            time.sleep(1)
        return last

    try:
        if exchange.lower() == "bybit":
            # Bybit/HyroTrader account is user 43 (Danyway_HyroTrader).
            uid = user_id or 43
            resp = _get(f"{base}/api/bybit_risk",
                        {"key": WEBHOOK_KEY, "account_type": "Demo", "user_id": uid})
            if not isinstance(resp, httpx.Response) or resp.status_code != 200:
                logger.warning("get_live_position_symbols(Bybit): no response")
                return set()
            data = resp.json()
            pos = data.get("open_positions") or []
            result = {str(p.get("symbol", "")).replace("USDT", "").upper() for p in pos if p.get("symbol")}
        elif exchange.lower() == "bitfunded":
            # Bitfunded/TinyTrader account is user 44 (Danyway_Bitfunded).
            uid = user_id or 44
            resp = _get(f"{base}/api/bitfunded_risk",
                        {"key": WEBHOOK_KEY, "account_type": "Standard", "user_id": uid})
            if not isinstance(resp, httpx.Response) or resp.status_code != 200:
                logger.warning("get_live_position_symbols(Bitfunded): no response")
                return set()
            data = resp.json()
            pos = data.get("open_positions") or []
            result = set()
            for p in pos:
                sym = str(p.get("instrument") or p.get("symbol") or "").replace("USDT", "").upper()
                if sym:
                    result.add(sym)
        else:
            # Binance
            resp = _get(f"{base}/api/positions", {"key": WEBHOOK_KEY})
            if not isinstance(resp, httpx.Response) or resp.status_code != 200:
                logger.warning("get_live_position_symbols(Binance): no response")
                return set()
            data = resp.json()
            pos = data.get("positions") or []
            result = {str(p.get("Symbol", "")).replace("USDT", "").upper() for p in pos if p.get("Symbol")}
        _live_pos_cache[cache_key] = (_now, result)
        return result
    except Exception as e:
        logger.warning("get_live_position_symbols(%s) failed (fail-open): %s", exchange, e)
        return set()


def get_open_position_symbols(exchange: str = "Binance") -> set:
    """Symbols to block from re-sending for a given route.

    = LIVE bot positions (B1) UNION recently-sent signals within a short
    cooldown (B2). This replaces the old behaviour of locking a symbol for the
    FULL 24h tracking horizon whenever a signal was sent — which over-blocked
    symbols the bot never actually opened (the root cause of the signal-flow
    collapse). Signals with no live position only hold the symbol for
    SIGNAL_COOLDOWN_HOURS, then the slot frees.

    NOTE: webhook_sent_at is stored in ISO-8601 (e.g. '2026-08-31T00:01:09+00:00'),
    which is NOT comparable to SQLite's `datetime('now',...)` ('YYYY-MM-DD HH:MM:SS')
    via a string `>` — the format mismatch makes such comparisons lexically wrong.
    We therefore do the age filter in Python against parsed datetimes.
    """
    live = get_live_position_symbols(exchange)
    db = get_db()
    rows = db.execute(
        """
        SELECT symbol, webhook_sent_at FROM edge_signals
        WHERE webhook_sent_at IS NOT NULL
          AND outcome IS NULL
        """,
    ).fetchall()
    db.close()
    now = datetime.now(timezone.utc)
    recent = set()
    for r in rows:
        sym = r["symbol"]
        ts = r["webhook_sent_at"]
        try:
            sent = datetime.fromisoformat(ts)
            if sent.tzinfo is None:
                sent = sent.replace(tzinfo=timezone.utc)
            age_h = (now - sent).total_seconds() / 3600.0
        except Exception:
            # Unparseable timestamp — treat as recent to stay safe (block it).
            recent.add(sym)
            continue
        if age_h <= SIGNAL_COOLDOWN_HOURS:
            recent.add(sym)
    open_syms = live | recent
    if open_syms:
        logger.info("Blocked symbols (%s): %s", exchange, ", ".join(sorted(open_syms)))
    return open_syms


def mark_signal_sent(signal_id: int):
    db = get_db()
    db.execute(
        "UPDATE edge_signals SET webhook_sent_at = ? WHERE id = ?",
        (datetime.now(timezone.utc).isoformat(), signal_id)
    )
    db.commit()
    db.close()


# ── Validation ──
def _validate_signal(sig: Dict) -> Tuple[bool, str]:
    entry = sig.get("entry_price", 0)
    stop = sig.get("stop_price", 0)
    target = sig.get("target_price", 0)
    direction = sig.get("direction", "").upper()
    if entry <= 0: return False, "entry is 0 or negative"
    if stop <= 0:  return False, "stop is 0 or negative"
    if target <= 0: return False, "target is 0 or negative"
    if direction == "LONG":
        if stop >= entry:  return False, f"stop ({stop:.4f}) >= entry ({entry:.4f})"
        if target <= entry: return False, f"target ({target:.4f}) <= entry ({entry:.4f})"
    elif direction == "SHORT":
        if stop <= entry:  return False, f"stop ({stop:.4f}) <= entry ({entry:.4f})"
        if target >= entry: return False, f"target ({target:.4f}) >= entry ({entry:.4f})"
    else:
        return False, f"unknown direction: {direction}"
    return True, "ok"


def _check_effective_rr(sig: Dict) -> Tuple[bool, str, Optional[float]]:
    """Check if the signal still has acceptable R:R at the live market price.
    
    Key insight: a signal was good when detected, but by the time we're ready to
    send, the market may have moved so the original TP/SL no longer give a good
    risk/reward. We check the *effective* R:R if we entered at the live price
    with the original TP/SL levels.
    
    For LONG:  risk = entry - stop, reward = target - entry
               If live_price moved toward target, R:R improves → execute.
               If live_price moved toward stop, R:R degrades → reject if < floor.
    For SHORT: risk = stop - entry, reward = entry - target
               Same logic inverted.
    """
    live = _get_live_price(sig["symbol"])
    if live is None:
        return True, "no live price — send anyway", None
    
    entry = sig["entry_price"]
    stop = sig["stop_price"]
    target = sig["target_price"]
    direction = sig["direction"].upper()
    
    # Compute the R:R we'd actually get entering the *existing* TP/SL from live price
    if direction == "LONG":
        if live >= target:
            return False, f"LIVE ${live:.4f} ≥ TARGET ${target:.4f} — setup already completed, skip", None
        risk = live - stop
        reward = target - live
    else:  # SHORT
        if live <= target:
            return False, f"LIVE ${live:.4f} ≤ TARGET ${target:.4f} — setup already completed, skip", None
        risk = stop - live
        reward = live - target
    
    if risk <= 0:
        return False, f"price moved past stop — no risk left", None
    
    eff_rr = reward / risk
    if eff_rr < MIN_EFFECTIVE_RR:
        return False, f"effective R:R {eff_rr:.2f} < {MIN_EFFECTIVE_RR} — too degraded (live=${live:.4f}, entry=${entry:.4f})", eff_rr
    
    return True, f"ok (live=${live:.4f}, eff_RR={eff_rr:.2f})", eff_rr


# Cache the BTC regime trend once per bridge run — 8 configs × up to 8
# candidates each would otherwise create a fresh BacktestingEngine and load
# 10 days of H4 BTC data per candidate check (~50 redundant DB fetches).
_REGIME_CACHE: dict = {}
# Cache the TestNet symbol set once per bridge run.
_TESTNET_SYMBOLS: Optional[set] = None


def _check_market_regime(direction: str, market: str = "BTC") -> Tuple[bool, str]:
    from datetime import datetime, timezone, timedelta
    from src.core.backtesting_engine import BacktestingEngine
    from src.data.timeframe_converter import TimeFrame
    import pandas as pd
    pair = f"{market}USDT"
    try:
        trend = _REGIME_CACHE.get(pair)
        if trend is None:
            engine = BacktestingEngine()
            end = datetime.now(timezone.utc)
            start = end - timedelta(days=10)
            df = engine.get_data(pair, TimeFrame.H4, start, end)
            if df.empty or len(df) < 20:
                _REGIME_CACHE[pair] = "UNKNOWN"
                return True, f"no data for {pair}"
            close = df['Close'].values
            last = float(close[-1])
            ema20 = float(pd.Series(close).ewm(span=20).mean().iloc[-1])
            trend = "UP" if last > ema20 else "DOWN"
            _REGIME_CACHE[pair] = trend
        if trend == "UNKNOWN":
            return True, f"no data for {pair}"
        if direction == "LONG" and trend == "DOWN":
            return False, f"{market} downtrend — LONG blocked"
        elif direction == "SHORT" and trend == "UP":
            return False, f"{market} uptrend — SHORT blocked"
        return True, ""
    except Exception as e:
        logger.warning("Regime check failed: %s", e)
        return True, f"check failed: {e}"


# ── Selection ──
def _with_live_overrides(priority):
    """Merge gate-promoted LIVE configs from config_lifecycle.live_overrides()
    into the routing priority list (as (version, min_score, label) tuples).

    - Configs already in priority keep their existing tuple (not overridden).
    - New live versions get priority slot 0-ish (tried first) with their override
      min_score, so a genuinely-gated config isn't starved by existing entries.
    - Never raises: a corrupt/missing overrides file falls back to base priority.
    """
    try:
        from .config_lifecycle import live_overrides
        ov = live_overrides()
        if not ov:
            return priority
        base_versions = {p[0] for p in priority}
        extra = []
        for ver, info in ov.items():
            if ver in base_versions:
                continue
            ms = float(info.get("min_score", 7.0)) if isinstance(info, dict) else 7.0
            extra.append((ver, ms, f"GATED {ver}"))
        if not extra:
            return priority
        # Fresh gated configs before base priority so they get batch slots.
        return extra + list(priority)
    except Exception:
        return priority


def select_signals(route: str = "binance", skip_symbols: Optional[Set[str]] = None) -> List[Dict]:
    """Select pending signals for a route: 'binance' | 'bybit' | 'velotrade'."""
    route = (route or "binance").lower()
    from src.integrations.binance_symbols import is_on_binance_futures, is_futures_symbol_tradable
    testnet_check = TESTNET_MODE
    # Route → exchange for live-position dedup: Binance and Velotrade both map
    # to the Binance bot positions; Bybit maps to the HyroTrader/Demo positions;
    # Bitfunded maps to the Bitfunded (UserID 44) positions.
    _exchange = "Bybit" if route == "bybit" else ("Bitfunded" if route == "bitfunded" else "Binance")
    cooldown_symbols = get_open_position_symbols(_exchange)
    selected = []
    selected_symbols = set()
    selected_configs = set()
    sent_count = 0

    # Route config: config subset, max batch, mainnet-demo (skip TestNet list).
    # Merge any gate-promoted LIVE configs (config_lifecycle.live_overrides) into
    # the routing priority so auto-evolved configs can go live WITHOUT a source
    # rewrite. Route-subset filters below still apply by version membership.
    priority = _with_live_overrides(CONFIG_PRIORITY)
    max_batch = MAX_SIGNALS_PER_BATCH
    route_label = "BINANCE"
    if route == "bybit":
        priority = [p for p in CONFIG_PRIORITY if p[0] in BYBIT_CONFIGS]
        max_batch = BYBIT_MAX_SIGNALS
        route_label = "BYBIT"
        testnet_check = False
    elif route == "velotrade":
        priority = [p for p in CONFIG_PRIORITY if p[0] in VELOTRADE_CONFIGS]
        max_batch = VELOTRADE_MAX_SIGNALS
        route_label = "VELOTRADE"
        testnet_check = False
    elif route == "bitfunded":
        priority = [p for p in CONFIG_PRIORITY if p[0] in BITFUNDED_CONFIGS]
        max_batch = BITFUNDED_MAX_SIGNALS
        route_label = "BITFUNDED"
        testnet_check = False
    if skip_symbols:
        cooldown_symbols = set(cooldown_symbols) | set(skip_symbols)
    logger.info("  [%s ROUTE] configs=%s max_batch=%d", route_label, [p[0] for p in priority], max_batch)

    for version, min_score, label in priority:
        if sent_count >= max_batch:
            break
        # Prop routes raise the score floor (8.0) to filter low-conviction tail.
        eff_min_score = _route_min_score(min_score, route)
        signals = get_pending_signals_for_config(version, eff_min_score, cooldown_symbols)
        if not signals:
            continue
        for sig in signals:
            if sent_count >= max_batch:
                break
            sym = sig["symbol"]
            if sym in selected_symbols:
                continue
            valid, reason = _validate_signal(sig)
            if not valid:
                logger.info("  %s: REJECTED %s %s — %s", label, sig["direction"], sym, reason)
                continue
            
            # LIVE R:R CHECK — reject if the setup has degraded
            rr_ok, rr_reason, eff_rr = _check_effective_rr(sig)
            if not rr_ok:
                logger.info("  %s: DEGRADED %s %s — %s", label, sig["direction"], sym, rr_reason)
                continue
            logger.info("  %s: %s %s %s", label, sig["direction"], sym, rr_reason)

            from src.edge_scanner.scoring_config import ALL_CONFIGS
            _cfg = ALL_CONFIGS.get(version)
            if _cfg and _cfg.status == "disabled":
                continue
            # Hard direction restriction (belt & suspenders on top of the
            # scoring-stage check): a config like V14.1 (SHORT-only) must
            # never send a LONG even if a pre-existing/legacy signal sneaks
            # through the SQL window.
            if _cfg and _cfg.allowed_directions and \
               sig["direction"].upper() not in {d.upper() for d in _cfg.allowed_directions}:
                logger.info("  %s: DIRECTION BLOCKED %s %s (config allows %s)",
                            label, sig["direction"], sym, _cfg.allowed_directions)
                continue
            if _cfg and _cfg.symbol_whitelist and sym not in _cfg.symbol_whitelist:
                continue
            if _cfg and _cfg.market_regime_filter != "OFF":
                regime_ok, regime_reason = _check_market_regime(sig["direction"], _cfg.market_regime_filter)
                if not regime_ok:
                    logger.info("  %s: REGIME BLOCKED %s %s — %s", label, sig["direction"], sym, regime_reason)
                    continue
            if _cfg and (_cfg.allowed_start_hour > 0 or _cfg.allowed_end_hour < 24):
                current_hour = datetime.now(timezone.utc).hour
                if not (_cfg.allowed_start_hour <= current_hour < _cfg.allowed_end_hour):
                    logger.info("  %s: TIME BLOCKED %s %s", label, sig["direction"], sym)
                    continue
            if sym in EXCLUDED_SYMBOLS:
                continue
            # Prop-firm symbol blocklist (Oct 2026): net-negative bleeders across
            # the prop book are never sent to challenge accounts (quality-over-
            # quantity). Applied on the master mirror (bybit) so all firms inherit it.
            if route in ("bybit", "velotrade", "bitfunded") and sym in PROP_FIRM_EXCLUDED:
                logger.info("  %s: SKIPPED %s %s — on prop-firm blocklist", label, sig["direction"], sym)
                continue
            # Normalize score to positive + cap. The score convention is now
            # ALWAYS positive (direction is carried separately in the DB and
            # webhook Direction field). abs() also protects against any legacy
            # negative rows still in the 2h window.
            sig["composite_score"] = min(abs(sig["composite_score"]), MAX_SCORE_CAP)
            if route == "binance":
                if not is_on_binance_futures(sym):
                    logger.info("  %s: SKIPPED %s %s — not on Binance Futures", label, sig["direction"], sym)
                    continue
                if not is_futures_symbol_tradable(sym):
                    logger.info("  %s: SKIPPED %s %s — not TRADING", label, sig["direction"], sym)
                    continue
            # Bybit/HyroTrader + Velotrade + Bitfunded LOW-CAP HARD RULE (Aug
            # 2026): no symbol with mcap < $300M or 24h vol < $1M/day.
            # Fail-closed — unknown symbols are DENIED. The Binance path is
            # unchanged.
            if route in ("bybit", "velotrade", "bitfunded") or EXCHANGE.lower() in ("bybit", "hyrotrader", "bitfunded"):
                try:
                    from src.edge_scanner.liquidity_filter import is_liquid_for_bybit, is_on_bybit_demo, is_on_bitfunded_universe
                    liq_ok, liq_reason = is_liquid_for_bybit(sym + "USDT")
                    if not liq_ok:
                        logger.info("  %s: SKIPPED %s %s — %s", label, sig["direction"], sym, liq_reason)
                        continue
                    if route == "bybit":
                        # Bybit DEMO universe check — the demo account only
                        # trades a subset of Bybit pairs. Fail-closed: unknown
                        # => deny (prevents bot error 110074 'contract not
                        # live'). Velotrade uses the DXtrade instrument list
                        # instead (checked at the bot, trade_dxtrade).
                        if not is_on_bybit_demo(sym + "USDT"):
                            logger.info("  %s: SKIPPED %s %s — not in Bybit DEMO universe", label, sig["direction"], sym)
                            continue
                    if route == "bitfunded":
                        # Bitfunded instrument-universe check — only symbols
                        # the TinyTrader list upstreams are sent. Fail-closed:
                        # unknown => deny (prevents a trade that Bitfunded
                        # can't place). Public instruments list, no auth.
                        if not is_on_bitfunded_universe(sym + "USDT"):
                            logger.info("  %s: SKIPPED %s %s — not in Bitfunded universe", label, sig["direction"], sym)
                            continue
                except Exception as e:
                    logger.warning("  liquidity_filter error for %s: %s — DENYING (fail-closed)", sym, e)
                    continue
            if testnet_check:
                # Cache the TestNet symbol set once per bridge run (was fetched
                # per candidate — 8+ HTTP calls per cycle).
                global _TESTNET_SYMBOLS
                testnet_syms = _TESTNET_SYMBOLS
                if testnet_syms is None:
                    testnet_syms = set()
                    try:
                        resp = httpx.get("https://testnet.binancefuture.com/fapi/v1/exchangeInfo", timeout=5)
                        if resp.status_code == 200:
                            testnet_syms = {s["symbol"][:-4] for s in resp.json()["symbols"]}
                    except Exception:
                        pass
                    _TESTNET_SYMBOLS = testnet_syms
                if sym not in testnet_syms:
                    logger.info("  %s: SKIPPED %s %s — not on TestNet", label, sig["direction"], sym)
                    continue
            if version in selected_configs:
                continue
            sig["_priority_label"] = label
            sig["_effective_rr"] = eff_rr
            selected.append(sig)
            selected_symbols.add(sym)
            selected_configs.add(version)
            sent_count += 1
            logger.info("  %s: SELECTED %s %s (score=%.1f) [%d/%d]", label, sig["direction"], sym, sig["composite_score"], sent_count, MAX_SIGNALS_PER_BATCH)

    if not selected:
        logger.info("No signals selected")
    return selected


# ── Webhook sender with retry ──
def _compute_tier_multiplier(signal: Dict) -> float:
    try:
        import sqlite3, os
        if not os.path.exists(DB_PATH):
            return 1.0
        conn = sqlite3.connect(DB_PATH)
        cv = signal.get("config_version", "")
        sc = signal.get("composite_score", 0)
        tier1 = 1.0

        # ── Tier 1: use REALIZED bot results first (recent window), fall back
        # to scanner-theoretical WR. Realized is the honest, money-ready signal
        # (see realized_config_stats.py / backtest-vs-execution skill). The
        # bot's closed PnL is pushed here by the nightly realized-stats refresh.
        wr = n = None
        try:
            rr = conn.execute(
                "SELECT wr, n FROM realized_config_stats WHERE config_version=?", (cv,)
            ).fetchone()
            if rr and rr[1] and rr[1] >= 10:
                wr, n = rr[0], rr[1]
        except Exception:
            wr = n = None
        if wr is None:
            wr_row = conn.execute("""
                SELECT (SUM(CASE WHEN outcome='WIN' THEN 1 ELSE 0 END)*1.0/
                       NULLIF(SUM(CASE WHEN outcome='WIN' THEN 1 ELSE 0 END)+SUM(CASE WHEN outcome='LOSS' THEN 1 ELSE 0 END), 0)) as wr,
                       SUM(CASE WHEN outcome='WIN' THEN 1 ELSE 0 END)+SUM(CASE WHEN outcome='LOSS' THEN 1 ELSE 0 END) as n
                FROM edge_signals WHERE config_version=? AND webhook_sent_at IS NOT NULL AND outcome IN ('WIN','LOSS')
            """, (cv,)).fetchone()
            if wr_row and wr_row[1] and wr_row[1] >= 10:
                wr, n = wr_row[0], wr_row[1]
        if wr is not None and n is not None:
            if wr > 0.60: tier1 = 1.2
            elif wr > 0.40: tier1 = 1.0
            elif wr > 0.20: tier1 = 0.7
            else: tier1 = 0.5
        else:
            tier1 = 0.5
        tier2 = 1.3 if sc >= 10.0 else 1.0 if sc >= 8.0 else 0.7 if sc >= 5.0 else 0.5
        tier3 = 1.0
        rr_row = conn.execute("SELECT DISTINCT config_json FROM scoring_configs WHERE version=?", (cv,)).fetchone()
        if rr_row:
            import json
            rr = float(json.loads(rr_row[0]).get("rr_ratio", 1.5))
            tier3 = 1.0 if rr >= 2.0 else 0.8 if rr >= 1.5 else 0.6
        conn.close()
        return round(tier1 * tier2 * tier3, 2)
    except Exception:
        return 1.0


def format_webhook_msg(signal: Dict, route: str = "binance") -> str:
    route = (route or "binance").lower()
    action = "OpenLong" if signal["direction"].upper() == "LONG" else "OpenShort"
    side = "BUY" if signal["direction"].upper() == "LONG" else "SELL"
    # Score is ALWAYS positive; direction is explicit via Action/Side/Direction.
    # Negative scores (old convention) are normalized so the bot never sees
    # a negative Score (bot clamps out-of-range scores → silently wrong sizing).
    score = abs(signal["composite_score"])
    # Bybit/HyroTrader route: stamp Exchange=Bybit + AccountType=Demo so the
    # bot's router executes on the challenge account (activates 5-concurrent,
    # 0.5% risk, daily -3% / challenge -5% breakers, low-cap filter).
    # Velotrade route: stamp Exchange=Velotrade + Standard so the router uses
    # the trade_dxtrade adapter, and map the symbol to DXtrade's <BASE>/USD.
    if route == "bybit":
        exchange, account_type = BYBIT_EXCHANGE, BYBIT_ACCOUNT_TYPE
        symbol = f"{signal['symbol']}USDT"
    elif route == "velotrade":
        exchange, account_type = VELOTRADE_EXCHANGE, VELOTRADE_ACCOUNT_TYPE
        symbol = dx_symbol(signal["symbol"])
    elif route == "bitfunded":
        exchange, account_type = BITFUNDED_EXCHANGE, BITFUNDED_ACCOUNT_TYPE
        symbol = f"{signal['symbol']}USDT"
    else:
        exchange, account_type = EXCHANGE, ACCOUNT_TYPE
        symbol = f"{signal['symbol']}USDT"
    # Map exchange route -> per-challenge user (per-user risk isolation).
    # Signals are routed to a dedicated user per prop firm so risk limits,
    # drawdown baselines, and keys are scoped to that challenge account only.
    _ROUTE_USER = {
        "binance": "Danyway",            # UserID 1 — Binance (Standard/TestNet)
        "bybit": "Danyway_HyroTrader",   # UserID 43 — Bybit Demo 10k
        "velotrade": "Danyway_Velotrade",# UserID 45 — Velotrade 10k
        "bitfunded": "Danyway_Bitfunded",# UserID 44 — Bitfunded 25k Intermediate Two-Step
    }
    route = (route or "binance").lower()
    route_username = _ROUTE_USER.get(route, "Danyway")

    lines = [
        f"Username: {route_username}", f"AccountType: {account_type}", f"MarketType: {MARKET_TYPE}",
        f"Exchange: {exchange}", f"Strategy: {STRATEGY}", f"Action: {action}", f"Side: {side}",
        f"Direction: {signal['direction'].upper()}",
        f"Symbol: {symbol}", f"Entry: {signal['entry_price']}",
        f"StopLoss: {signal['stop_price']}", f"TakeProfit: {signal['target_price']}",
        f"Score: {score}", f"ConfigVersion: {signal['config_version']}",
        f"TierMultiplier: {_compute_tier_multiplier(signal)}",
    ]
    return "\n".join(lines)


_ROUTE_LABEL = {"binance": "Binance", "bybit": "Bybit", "velotrade": "Velotrade", "bitfunded": "Bitfunded"}


def send_signal_to_webhook(signal: Dict, route: str = "binance") -> bool:
    route = (route or "binance").lower()
    msg_str = format_webhook_msg(signal, route=route)
    payload = {"key": WEBHOOK_KEY, "telegram_alert_type": "trading_bot", "msg": msg_str}
    
    last_err = ""
    for attempt in range(HTTP_RETRIES):
        try:
            resp = httpx.post(WEBHOOK_URL, json=payload, timeout=10)
            if resp.status_code == 200:
                logger.info("  ✅ Sent %s %s @ %.2f (score=%.1f, %s, %s, attempt=%d)",
                            signal["direction"], signal["symbol"], signal["entry_price"],
                            signal["composite_score"], signal.get("_priority_label", ""),
                            _ROUTE_LABEL.get(route, route), attempt+1)
                mark_signal_sent(signal["id"])
                return True
            elif resp.status_code == 503:
                last_err = f"HTTP 503 (retry {attempt+1})"
                time.sleep(HTTP_RETRY_DELAY * (attempt + 1))
                continue
            else:
                logger.warning("  ❌ Webhook %d for %s: %s", resp.status_code, signal["symbol"], resp.text[:80])
                return False
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            logger.warning("  ⚠️ Attempt %d/%d failed for %s: %s", attempt+1, HTTP_RETRIES, signal["symbol"], last_err)
            if attempt < HTTP_RETRIES - 1:
                time.sleep(HTTP_RETRY_DELAY * (attempt + 1))
    
    logger.error("  ❌ All %d attempts failed for %s: %s", HTTP_RETRIES, signal["symbol"], last_err)
    return False


# ── Main ──
def run_bridge(dry_run: bool = False) -> int:
    ensure_webhook_column()
    logger.info("=== Webhook Bridge ===")
    logger.info("Configs: %d | Max batch: %d | Min eff R:R: %.1f | Retries: %d | Mode: %s (%s/%s)",
                len(CONFIG_PRIORITY), MAX_SIGNALS_PER_BATCH, MIN_EFFECTIVE_RR, HTTP_RETRIES,
                _EXECUTION_MODE, ACCOUNT_TYPE, MARKET_TYPE)

    # ── Pass 1: Prop-firm MIRROR (Bybit + Velotrade + Bitfunded) ─────────
    # Select the top prop signals ONCE from the shared pool, then MIRROR that
    # SAME selection to every ENABLED prop-firm route. Each firm trades its own
    # separate capital, so the same high-quality setup safely executes on all
    # of them — and each enforces its own per-firm risk / drawdown / open-position
    # dedup bot-side. FIXES the prior starvation: Bybit (pass 1) consumed the
    # 5.1/1.4/1.5 signals so Velotrade (pass 3, after Binance) only saw leftover
    # symbols → near-zero Velotrade throughput despite a healthy account.
    prop_routes = []
    if BYBIT_ROUTE:      prop_routes.append("bybit")
    if VELOTRADE_ROUTE:  prop_routes.append("velotrade")
    if BITFUNDED_ROUTE:  prop_routes.append("bitfunded")

    prop_sent_symbols = set()
    prop_selected = []
    if prop_routes:
        # Master selection driven by Bybit's route (top 5.1/1.4/1.5). select_signals
        # only reads + returns — marking happens per actual send below, so the same
        # selection can be re-mirrored across all enabled firms.
        prop_selected = select_signals(route="bybit")
        if not prop_selected:
            logger.info("Nothing to send (prop mirror)")
        elif dry_run:
            logger.info("=== DRY-RUN — would MIRROR %d signals to %s ===",
                        len(prop_selected), ", ".join(r.upper() for r in prop_routes))
            for sig in prop_selected:
                logger.info("  %s %s @ %.2f (score=%.1f, R:R=%.2f, %s) -> %s",
                            sig["direction"], sig["symbol"], sig["entry_price"],
                            sig["composite_score"], sig.get("_effective_rr", 0),
                            sig.get("_priority_label", ""),
                            ", ".join(r.upper() for r in prop_routes))
                prop_sent_symbols.add(sig["symbol"])
        else:
            for r in prop_routes:
                sent_count = 0
                for sig in prop_selected:
                    if send_signal_to_webhook(sig, route=r):
                        sent_count += 1
                        prop_sent_symbols.add(sig["symbol"])
                logger.info("Sent %d/%d %s signals (mirrored)", sent_count, len(prop_selected), r.upper())
    else:
        logger.info("All prop-firm routes DISABLED")

    # ── Pass 2: Binance (all configs, skips the prop mirror's symbols) ───
    # Runs AFTER the prop mirror so the user's own account never duplicates a
    # symbol already claimed by any prop firm (keep-skip rule). Only symbols
    # SUCCESSFULLY sent are skipped — a FAILED send (all retries exhausted,
    # webhook_sent_at stays NULL) must NOT burn the symbol for Binance.
    selected = select_signals(route="binance", skip_symbols=prop_sent_symbols)
    if not selected:
        logger.info("Nothing to send (Binance)")
    elif dry_run:
        logger.info("=== DRY-RUN — would send %d Binance signals ===", len(selected))
        for sig in selected:
            logger.info("  %s %s @ %.2f (score=%.1f, R:R=%.2f, %s)",
                        sig["direction"], sig["symbol"], sig["entry_price"],
                        sig["composite_score"], sig.get("_effective_rr", 0),
                        sig.get("_priority_label", ""))
    else:
        sent_count = 0
        for sig in selected:
            if send_signal_to_webhook(sig, route="binance"):
                sent_count += 1
        logger.info("Sent %d/%d Binance signals", sent_count, len(selected))

    return len(prop_selected) + len(selected)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    import sys
    dry = "--dry-run" in sys.argv
    count = run_bridge(dry_run=dry)
    print(f"Sent {count} signals{' (dry-run)' if dry else ''}")