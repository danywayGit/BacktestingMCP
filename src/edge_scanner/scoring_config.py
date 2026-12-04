"""
Scoring configuration versioning for the edge scanner.

Every scan cycle uses a named, versioned ScoringConfig. The version is
stored alongside each signal in edge_signals so that win-rate reports can
attribute results to the exact config that generated them.

This is the foundation for Phase 5 (self-evolution): once enough resolved
signals exist, the weights and filters in each version can be compared
objectively and the best-performing config promoted automatically.

Design
------
- ScoringConfig is a frozen dataclass — immutable once created.
- Configs are stored in the SQLite `scoring_configs` table.
- The "active" config is flagged in the DB; only one can be active at a time.
- Changing a weight or filter creates a NEW version. The old version is
  retired but kept for historical win-rate attribution.
- The DB is the single source of truth; module constants bootstrap when empty.

Versioning scheme:  v<major>.<minor>
  major — structural change (new signal source, new scoring formula type)
  minor — weight/filter tuning within the same signal sources

Coin type categories:
  LAYER1, LAYER2, DEFI, MEME, AI, INFRA, GAMING, OTHER

Available altFINS data fields (121 total, key ones used here):
  SHORT_TERM_TREND, MEDIUM_TERM_TREND, LONG_TERM_TREND
  VOLUME_RELATIVE, MARKET_CAP, RSI14, ADX, ATR, TR_VS_ATR
  MACD, MACD_SIGNAL, OBV_TREND, STOCH_RSI
  PRICE_CHANGE_1D/1W/1M, SHORT_TERM_TREND_CHANGE
  EMA50, EMA200, TVL, TOTAL_REVENUE_1W
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global stablecoin blocklist — ALWAYS excluded regardless of config version.
# These tokens have no tradeable edge — their "trend" is just peg maintenance.
# ---------------------------------------------------------------------------
STABLECOIN_SYMBOLS: frozenset[str] = frozenset({
    # USD-pegged
    "USDT", "USDC", "BUSD", "TUSD", "DAI", "FDUSD", "USDP", "GUSD",
    "FRAX", "LUSD", "SUSD", "USDD", "USDG", "PYUSD", "USDB", "CRVUSD",
    "USDE", "SUSDE", "USDC0", "LISUSD", "USD0", "FDUSD", "STABLE",
    "USDBR", "ZUSD", "EURS", "EURT", "USDBC", "USDS", "USDR",
    # Euro/other pegged
    "EURC", "AGEUR", "JEUR",
    # Wrapped/LST (not tradeable on futures as trend signals)
    "WBTC", "WETH", "WBNB", "STETH", "WSTETH", "RETH", "CBETH",
    "LSETH", "METH", "WEETH", "RSETH", "EZETH",
    # Algorithmic / rebasing
    "AMPL", "ESD", "BAC",
})

# ---------------------------------------------------------------------------
# Global wrapped-coin blocklist — ALWAYS excluded regardless of config version.
# Wrapped tokens (WBETH, WBTC, WETH, ...) are derivative wrappers of a base
# asset: their "trend" is just the base asset's price with no independent edge,
# and many aren't even tradeable on Binance Futures.
#
# Generated from CoinGecko (2026-08-29) via scripts/fetch_wrapped_coins.py +
# scripts/build_wrapped_exclusion.py. Collision-safe: a symbol is only excluded
# if it never appears as a non-wrapped asset (so BTC/ETH/SOL/LUNC etc. survive
# even though "Mezo Wrapped BTC" uses symbol BTC on CoinGecko).
# Refresh with:
#   python3 scripts/fetch_wrapped_coins.py && python3 scripts/build_wrapped_exclusion.py
# ---------------------------------------------------------------------------
WRAPPED_SYMBOLS: frozenset[str] = frozenset({
    "AXL-WSTETH", "AXLETH", "BGBTC", "BTCVC", "CBADA", "CBBTC", "CBDOGE", "CBETH",
    "CBLTC", "CBMEGA", "CBTC", "CBXRP", "CDCBTC", "CETH", "DIONE", "ENZOBTC",
    "ETHC", "EXAWETH", "EXAWSTETH", "FLETH", "FWETH", "FWSTETH", "GSNAKE", "GTBTC",
    "GTETH", "KKUB", "LIBERTAS", "OWBTC", "QUIL", "RENBTC", "RSERG", "SOBTC",
    "SOETH", "SVETBTC", "TENSOR", "U1INCH", "UAAVE", "UADA", "UAPE", "UAPT",
    "UATOM", "UAXS", "UBLUR", "UCHZ", "UCRV", "UDOGE", "UEGLD", "UENS",
    "UEOS", "UETC", "UFLOKI", "ULINK", "UNEAR", "USEI", "USUI", "UTAO",
    "UWBTC", "UXRP", "W0G", "W3ULL", "WA7A5", "WAAC", "WAAPLX", "WAARBEZETH",
    "WAARBGHO", "WAARBUSDCN", "WAARBUSDT", "WAARBWETH", "WAARBWSTETH", "WAAVAAUSD", "WAAVABTC.B", "WAAVASAVAX",
    "WAAVAUSDC", "WAAVAUSDT", "WAAVAWAVAX", "WABASEURC", "WABASGHO", "WABASUSDC", "WABASWETH", "WABASWSTETH",
    "WABBVX", "WABTX", "WACE", "WACNX", "WADA", "WAETHLIDOGHO", "WAETHLIDOWETH", "WAETHLIDOWSTETH",
    "WAETHUSDC", "WAETHUSDT", "WAETHWETH", "WAGNOGNO", "WAGNOWETH", "WAGNOWSTETH", "WAMPL", "WAMZNX",
    "WAPLAUSDT0", "WAPPX", "WAREA", "WASONUSDC", "WASTR", "WAVAX", "WAVGOX", "WAXL",
    "WAZNX", "WBACX", "WBAN", "WBASEDOGE", "WBB", "WBCH", "WBCOIN", "WBEAM",
    "WBERA", "WBESC", "WBETH", "WBFC", "WBLT", "WBMSTR", "WBNB", "WBNVDA",
    "WBONE", "WBOT", "WBRK.BX", "WBTC", "WBTCN", "WBTC[HTS]", "WBTSLA", "WBTT",
    "WBUG", "WBUSD", "WCBTC", "WCFX", "WCHZ", "WCMCSAX", "WCOINX", "WCRCLX",
    "WCRMX", "WCRO", "WCRWDX", "WCSCOX", "WCTC", "WCVXX", "WCYBA", "WDAG",
    "WDHRX", "WDOG", "WDOR", "WDOT", "WEDU", "WEETH", "WEGAS", "WEGLD",
    "WEHMND", "WELA", "WELEPHANT", "WETC", "WETH", "WETN", "WEVER", "WFIL",
    "WFIO", "WFLOW", "WFLR", "WFOGO", "WFON", "WFRAGJTO", "WFRAGSOL", "WFRAX",
    "WFRXETH", "WFTM", "WFUSE", "WG", "WGBERA", "WGBTC", "WGHO", "WGLMR",
    "WGLQ", "WGLUE", "WGMEX", "WGNK", "WGOOGLX", "WGRX", "WGSX", "WHBAR",
    "WHDX", "WHLP", "WHLUSD", "WHONX", "WHOODX", "WHYDRA", "WHYPE", "WIBMX",
    "WIKAS", "WILC", "WIMX", "WINTCX", "WIOTA", "WIOTX", "WIP", "WITRY",
    "WJEWEL", "WJNJX", "WJPMX", "WKAS", "WKAVA", "WKCS", "WKLAY", "WKOX",
    "WKROWN", "WLINX", "WLLYX", "WLUNG", "WLYX", "WMANTRA", "WMAS", "WMAX",
    "WMC", "WMCDX", "WMDTX", "WMETAX", "WMETIS", "WMINIMA", "WMNT", "WMPC",
    "WMRKX", "WMRVLX", "WMSFTX", "WMSTRX", "WNAUSD", "WNCG", "WNEAR", "WNEON",
    "WNFLXX", "WNIBI", "WNLOAZND", "WNRG", "WNUSDC", "WNUSDT0", "WNVDAX", "WNVOX",
    "WNWMON", "WNXM", "WOAS", "WOASYS", "WOETH", "WOKB", "WONE", "WOPTIDOGE",
    "WORCLX", "WOUSD", "WPEAQ", "WPEPX", "WPFEX", "WPGX", "WPLS", "WPLTRX",
    "WPLUME", "WPMX", "WPOKT", "WPOL", "WPROS", "WPSG", "WQ", "WQIE",
    "WQOM", "WRBNT", "WRBTC", "WRON", "WRSETH", "WS", "WSCCP", "WSDN",
    "WSEI", "WSHIDO", "WSKHYX", "WSNDKX", "WSOL", "WSOMI", "WSOPH", "WSPCXX",
    "WSRUSD", "WSTASTR", "WSTEAMX", "WSTETH", "WSTLINK", "WSTPEAQ", "WSTUSDT", "WSUPEROETHB",
    "WTAC", "WTAO", "WTLOS", "WTMOX", "WTRX", "WTSLAX", "WTT", "WTTON",
    "WUNHX", "WUNIT0", "WUSDM", "WUSDN", "WVG0", "WVIC", "WVLX", "WVTRU",
    "WWAN", "WWDOGE", "WWMTX", "WXDC", "WXHOPR", "WXOMX", "WXPL", "WXRP",
    "WXTM", "WXTZ", "WYLDS", "WZANO", "WZETA", "WZIL", "WZKCRO", "WZRA",
    "XUSDC", "ZENZEC",
})

def is_wrapped_coin(symbol: str) -> bool:
    """Return True if symbol is a CoinGecko-confirmed wrapped token."""
    return symbol.upper() in WRAPPED_SYMBOLS


# ── Dynamic majors cache (configs with use_dynamic_majors=True) ──────────
# Populated lazily from data/major_symbols.json (weekly cron refresh). TTL 5min
# so a freshly-written list is picked up within the same scan cycle without
# re-reading the file on every symbol.
_dynamic_majors_cache: dict = {'t': 0.0, 'syms': None}


# Tokenized stocks — not on Binance Futures, produce meaningless signals
# Pattern: 4+ chars ending in X where base looks like a stock ticker
_TOKENIZED_STOCK_EXACT: frozenset[str] = frozenset({
    "INTCX", "HOODX", "QQQX", "SPXX", "TQQQX", "ABBVX", "CSCOX",
    "JPMX", "UNHX", "MRVLX", "EDGEX", "STRCX", "BACX", "VTIX",
    "CRWDX", "TBLLX", "DEGENX", "NVOX", "APEX",
    # Binance tokenized US-stock perpetuals (plain tickers, listed as e.g.
    # METAUSDT/NVDAUSDT on both prod and TestNet). These are NOT crypto —
    # they flood the candidate universe, score huge, and are never opened
    # by the bot. Added Nov 2026 per Didier (edge scanner stopped trading).
    # Blocked from the universe so real crypto gets scoring room again.
    "META", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "PLTR", "DIS", "MU",
    "AMD", "COST", "HD", "JNJ", "LLY", "MRK", "V", "KO", "WMT", "CSCO",
    "CVX", "MCD", "PANW", "SONY", "TSM", "AVGO", "ABBV", "AMGN", "HOOD",
    "COIN", "NFLX", "ADBE", "CRM", "ORCL", "GOOG", "GOOGL", "GME", "AMC",
    "SQ", "SHOP", "UBER", "PYPL", "INTC", "QCOM",
    # Short ambiguous tickers that are not real crypto
    "US", "IN", "AT", "BR", "VX", "VR", "MET", "MY", "EV", "B2",
    "VR", "M", "H", "B", "CC",
})

def is_stablecoin_or_stock(symbol: str) -> bool:
    """Return True if symbol should ALWAYS be excluded (stablecoin, tokenized stock, or wrapped token)."""
    s = symbol.upper()
    if s in STABLECOIN_SYMBOLS:
        return True
    if s in _TOKENIZED_STOCK_EXACT:
        return True
    if s in WRAPPED_SYMBOLS:
        return True
    # xStock pattern: 4+ chars, ends in X, base is alphabetic (e.g. INTCX, QQQX)
    # Exceptions: legitimate crypto tokens ending in X
    _CRYPTO_X_OK = {"OX", "INX", "KSX", "HEX", "LEX", "LUMX", "AX", "MX", "SX",
                    # Genuine Binance-futures crypto (verified live TRADING 2026-11):
                    # the suffix-X heuristic must NOT block real crypto contracts.
                    "AVAX", "BEAMX", "DODOX", "DYDX", "FLEX", "FLUX", "FRAX",
                    "IOTX", "POLYX", "PUNDIX", "VKTX"}
    if len(s) >= 4 and s.endswith("X") and s[:-1].isalpha() and s not in _CRYPTO_X_OK:
        return True
    return False

# ---------------------------------------------------------------------------
# Coin type classification
# ---------------------------------------------------------------------------
COIN_TYPE_MAP: dict[str, str] = {
    # Layer 1 blockchains
    "BTC": "LAYER1", "ETH": "LAYER1", "SOL": "LAYER1", "AVAX": "LAYER1",
    "ADA": "LAYER1", "DOT": "LAYER1", "ATOM": "LAYER1", "NEAR": "LAYER1",
    "APT": "LAYER1", "SUI": "LAYER1", "SEI": "LAYER1", "TIA": "LAYER1",
    "INJ": "LAYER1", "TRX": "LAYER1", "XRP": "LAYER1", "BNB": "LAYER1",
    "ALGO": "LAYER1", "XLM": "LAYER1", "VET": "LAYER1", "ETC": "LAYER1",
    "FIL": "LAYER1", "ICP": "LAYER1", "HBAR": "LAYER1", "XTZ": "LAYER1",
    "EOS": "LAYER1", "FLOW": "LAYER1", "EGLD": "LAYER1", "ZIL": "LAYER1",
    "TON": "LAYER1", "KAS": "LAYER1", "XMR": "LAYER1", "ZEC": "LAYER1",
    "KAIA": "LAYER1", "CFX": "LAYER1", "BCH": "LAYER1", "LTC": "LAYER1",
    "BSV": "LAYER1", "DASH": "LAYER1", "XDC": "LAYER1",
    "CLO": "LAYER1",  # Callisto Network
    # Layer 2 / Scaling
    "ARB": "LAYER2", "OP": "LAYER2", "MATIC": "LAYER2", "STRK": "LAYER2",
    "IMX": "LAYER2", "METIS": "LAYER2", "ZRO": "LAYER2", "STX": "LAYER2",
    "MANTA": "LAYER2", "BLAST": "LAYER2", "ZKEVM": "LAYER2",
    "MNT": "LAYER2",  # Mantle
    # DeFi protocols
    "UNI": "DEFI", "AAVE": "DEFI", "CRV": "DEFI", "MKR": "DEFI",
    "SNX": "DEFI", "COMP": "DEFI", "YFI": "DEFI", "SUSHI": "DEFI",
    "JUP": "DEFI", "ORCA": "DEFI", "RAY": "DEFI", "CAKE": "DEFI",
    "GMX": "DEFI", "DYDX": "DEFI", "PENDLE": "DEFI", "LDO": "DEFI",
    "EIGEN": "DEFI", "ENA": "DEFI", "ETHFI": "DEFI", "RUNE": "DEFI",
    "WLD": "DEFI", "JTO": "DEFI", "KMNO": "DEFI", "ONDO": "DEFI",
    "ZRX": "DEFI", "BAL": "DEFI", "1INCH": "DEFI", "PERP": "DEFI",
    "OKB": "DEFI",  # OKX exchange token
    "DEXE": "DEFI",  # DeXe Protocol
    "AERO": "DEFI",  # Aerodrome DEX
    "XVS": "DEFI",  # Venus Protocol (lending)
    "VELODROME": "DEFI",  # Velodrome DEX
    "HYPE": "DEFI",  # Hyperliquid
    "SUN": "DEFI",  # Sun Token (TRON DeFi)
    "JITOSOL": "DEFI",  # Liquid staking on Solana
    "ALLO": "DEFI",  # Allo protocol
    "BLESS": "DEFI",  # Bless ecosystem
    # Meme coins
    "DOGE": "MEME", "SHIB": "MEME", "PEPE": "MEME", "FLOKI": "MEME",
    "BONK": "MEME", "WIF": "MEME", "BOME": "MEME", "MEW": "MEME",
    "NEIRO": "MEME", "TURBO": "MEME", "MOG": "MEME", "BRETT": "MEME",
    "APE": "MEME", "BABYDOGE": "MEME", "LADYS": "MEME", "CHEEMS": "MEME",
    "MEME": "MEME", "COQ": "MEME",
    "POPCAT": "MEME", "TRUTH": "MEME", "FOLKS": "MEME",
    "CATI": "MEME", "GSX": "MEME",
    "GPS": "MEME",
    # AI / Data tokens
    "FET": "AI", "AGIX": "AI", "RENDER": "AI", "TAO": "AI",
    "OCEAN": "AI", "NMR": "AI", "GRT": "AI", "CTXC": "AI",
    "AIOZ": "AI", "RSS3": "AI", "VOXEL": "AI", "ARKM": "AI",
    "MYRIA": "AI", "ALT": "AI",
    "IO": "AI",  # io.net (decentralized GPU)
    "COAI": "AI", "SKYAI": "AI", "UAI": "AI", "AIO": "AI",
    "GRASS": "AI",  # Grass Foundation (data scraping for AI)
    "HANA": "AI",
    # Infrastructure / Oracle / Bridge / Interop
    "LINK": "INFRA", "KSM": "INFRA", "API3": "INFRA", "BAND": "INFRA",
    "TRB": "INFRA", "PYTH": "INFRA", "W": "INFRA", "AXL": "INFRA",
    "CELR": "INFRA", "HOP": "INFRA", "ACX": "INFRA",
    "SYN": "INFRA",  # Synapse (cross-chain bridge)
    "GEOD": "INFRA",  # Geodnet (decentralized GPS)
    "BICO": "INFRA",  # Biconomy (relayer infra)
    "DBR": "INFRA",  # deBridge (cross-chain)
    "SQD": "INFRA",  # Subsquid (indexing)
    "PHA": "INFRA",  # Phala Network (privacy cloud)
    "AWE": "INFRA",
    "BP": "INFRA",
    "BTT": "INFRA",  # BitTorrent (file sharing network)
    # Gaming / NFT / Metaverse
    "AXS": "GAMING", "SAND": "GAMING", "MANA": "GAMING", "ENJ": "GAMING",
    "GALA": "GAMING", "PIXEL": "GAMING", "PRIME": "GAMING", "ILV": "GAMING",
    "BEAM": "GAMING", "RON": "GAMING",
    "ZEREBRO": "GAMING",  # Zerebro (gaming ecosystem)
    "CARDS": "GAMING",
    # RWA / Tokenized Assets
    "ONDO": "DEFI",  # ONDO Finance (RWA)
}

def get_coin_type(symbol: str) -> str:
    """Return coin type category, defaulting to 'OTHER'."""
    return COIN_TYPE_MAP.get(symbol.upper(), "OTHER")

# ── Market-cap tier presets (mcap_tier field) ─────────────────────────────
# Named bands that map to min/max_market_cap_usd. Used when a config sets
# `mcap_tier="mid"` instead of raw USD numbers. Raw USD bounds, when set,
# always take precedence over a tier (explicit numbers win).
MCAP_TIERS: dict[str, tuple[float, float]] = {
    "micro": (50_000_000, 0.0),   # >= 50M
    "small": (200_000_000, 0.0),  # >= 200M
    "mid":   (500_000_000, 0.0),  # >= 500M
    "large": (1_000_000_000, 0.0),
    "mega":  (10_000_000_000, 0.0),
}

def resolve_mcap_bounds(min_mc: float, max_mc: float, tier: Optional[str]) -> tuple[float, float]:
    """Resolve the effective (min, max) market-cap bounds from explicit USD
    values and/or a named tier. Explicit USD values win over the tier."""
    lo, hi = min_mc, max_mc
    if tier:
        t = (tier or "").lower()
        if t in MCAP_TIERS:
            t_lo, t_hi = MCAP_TIERS[t]
            # apply tier only where an explicit bound is not already set
            lo = lo if lo > 0 else t_lo
            hi = hi if hi > 0 else t_hi
    return lo, hi

# ---------------------------------------------------------------------------
# Helper parsers for altFINS data fields
# ---------------------------------------------------------------------------

_TREND_RE = re.compile(r"(Strong\s+)?(Up|Down)\s*\((\d+)/10\)", re.IGNORECASE)

def parse_trend_score_extended(label: str) -> float:
    """Parse any altFINS trend label into a signed -10..+10 float."""
    if not isinstance(label, str):
        return 0.0
    m = _TREND_RE.search(label)
    if not m:
        return 0.0
    _, direction, magnitude = m.groups()
    score = float(magnitude)
    return score if direction.lower() == "up" else -score

def parse_float(value, default: float = 0.0) -> float:
    """Safe float parse for altFINS values that may contain commas or %."""
    try:
        return float(str(value).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return default

def parse_adx(value) -> float:
    """ADX is always positive (0-100). Returns 0 if missing."""
    return max(0.0, parse_float(value, 0.0))

def parse_obv_trend(value) -> float:
    """OBV_TREND comes as a percentage string like '104.45%' or '-12.3%'.
    Returns a signed float: positive = rising OBV (accumulation)."""
    return parse_float(value, 0.0)

def parse_rsi(value) -> float:
    """RSI 0-100. Returns 50 (neutral) if missing."""
    v = parse_float(value, 50.0)
    return max(0.0, min(100.0, v))

def parse_market_cap(value) -> float:
    """Parse market cap which may come as '1,250,963,823,334' or similar."""
    return parse_float(value, 0.0)

def parse_price_change_pct(value) -> float:
    """Parse price change like '-0.06%' or '12.5%'."""
    s = str(value).replace("%", "").replace(",", "").strip()
    try:
        return float(s)
    except (ValueError, TypeError):
        return 0.0

# ---------------------------------------------------------------------------
# ScoringConfig
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScoringConfig:
    """Immutable scoring configuration snapshot.

    All fields that influence which signals get logged or how they're
    scored live here — so win-rate attribution is always exact and
    reproducible for any past version.
    """

    # ── Identity ──────────────────────────────────────────────────────────
    version: str = "v1.0"
    description: str = ""

    # ── Scoring formula ───────────────────────────────────────────────────
    # Core weights
    trend_weight: float = 0.4
    """Weight for SHORT_TERM_TREND score (-10..+10 → multiplied)."""

    volume_relative_weight: float = 2.0
    """Per unit of (relative_volume - 1), directionally signed."""

    volume_relative_cap: float = 3.0
    """Cap on volume excess contribution (prevents single spike dominating)."""

    signal_feed_weight: float = 3.0
    """altFINS analyst signal feed: +/- this value."""

    scanner_hit_weight: float = 2.5
    """Per triggered BacktestingMCP TA breakout scanner."""

    onchain_netflow_weight: float = 2.0
    """Santiment exchange-flow net ratio in [-1, 1]."""

    # Extended scoring signals (0.0 = disabled)
    adx_weight: float = 0.0
    """ADX trend strength bonus. ADX > 25 = trending market.
    Score contribution: (adx - 25) * adx_weight if trending, else 0."""

    obv_trend_weight: float = 0.0
    """OBV trend % change. Positive = accumulation bias (bullish).
    Score contribution: obv_trend_pct * obv_trend_weight (capped ±1.0)."""

    medium_term_trend_weight: float = 0.0
    """MEDIUM_TERM_TREND score (-10..+10) extra multiplier.
    Adds directional confirmation across timeframes."""

    rsi_momentum_weight: float = 0.0
    """RSI momentum bonus. RSI 50-70 (bullish momentum zone) adds score.
    RSI 30-50 (bearish momentum zone) subtracts. Extremes (overbought/oversold) ignored."""

    price_change_1w_weight: float = 0.0
    """1-week price change % contribution. Captures recent price momentum.
    Score = clamp(price_change_1w_pct / 10, -1, 1) * weight."""

    tr_vs_atr_weight: float = 0.0
    """TR/ATR ratio — measures if current volatility exceeds average range.
    TR/ATR > 1.5 signals a breakout candle. Score = (tr_vs_atr - 1) * weight."""

    # ── Entry thresholds ──────────────────────────────────────────────────
    allowed_directions: List[str] = field(default_factory=lambda: ["LONG", "SHORT"])
    """Direction restriction for this config. Options: ["LONG"], ["SHORT"], or
    both (default). Enforced at direction assignment in composite.py — a config
    with ["LONG"] never produces SHORT signals even if the composite score is
    strongly negative (and vice versa). Use for direction-specialized configs
    like V14.1 / V22.1 (SHORT-only) and V14.0 / V22.0 (LONG-only).
    NOTE: this is a HARD restriction at the scoring stage — it does not just
    bias the score, it zeroes the opposite direction entirely."""

    min_abs_score: float = 3.0
    """Minimum |composite_score| to log a signal for tracking."""

    short_min_abs_score: Optional[float] = None
    """Separate lower threshold for SHORT signals. None = uses min_abs_score.
    Set to e.g. 3.5 to make SHORT signals easier to fire (fewer SHORT sources)."""

    min_trend_abs_score: float = 0.0
    """Minimum absolute SHORT_TERM_TREND score required. 0 = no filter.
    Set to 5.0 to require at least "Up (5/10)" for LONG or "Down (5/10)" for SHORT."""

    require_non_trend_confirmation: bool = False
    """If True, at least one non-trend source must confirm the direction:
    volume_relative > 1.0 OR signal feed match OR scanner hit OR on-chain match.
    Prevents signals based on trend alone."""

    # ── Volume Divergence (leading indicator) ──────────────────────────────
    volume_divergence_weight: float = 0.0
    """Weight for volume-price divergence score. Non-zero enables early-entry
    divergence detection that catches moves before the consensus trend forms."""

    smart_money_index_weight: float = 0.0
    """Weight for smart-money accumulation index. Based on up-volume vs
    down-volume imbalance. Detects buy/sell pressure."""

    low_float_squeeze_weight: float = 0.0
    """Weight for low-float volume squeeze detection. High scores for
    AI/AGENT/MEME coins with sudden volume spikes."""

    volume_imbalance_weight: float = 0.0
    """Weight for volume imbalance (buy vs sell pressure). 0.0 = disabled.

    Based on the Interpretable Hypothesis-Driven Trading paper (Paper 2).
    Computes buying vs selling pressure from OHLCV data.
    Positive = bullish (confirms LONG), negative = bearish (confirms SHORT).
    """

    # ── Chart Pattern Scoring (from altFINS TA scraper) ──────────────────
    chart_pattern_weight: float = 0.0
    """Weight for chart pattern detection from altFINS technical-analysis page.
    Bullish patterns: Bullish Flag, Falling Wedge, Resistance Breakout, etc.
    Bearish patterns: Channel Down, Descending Triangle, etc.
    Breakout stage patterns get higher score than Emerging.
    Pattern direction + breakout stage = confidence boost for signal direction."""

    chart_pattern_breakout_bull_mult: float = 2.0
    """Multiplier on chart_pattern_weight for BREAKOUT·BULLISH (our best realized
    cell: 64.6% WR, n=181). Default 2.0 matches the old hardcoded value."""

    chart_pattern_emerging_bull_mult: float = 1.0
    """Multiplier for EMERGING·BULLISH. Realized ~52% (≈breakeven). Old default 1.0."""

    chart_pattern_emerging_bear_mult: float = 1.0
    """Multiplier (sign-inverted by direction) for EMERGING·BEARISH. Realized ~36%
    (drag). Lowering to 0.2 suppresses this dead cell."""

    chart_pattern_breakout_bear_mult: float = 2.0
    """Multiplier (sign-inverted) for BREAKOUT·BEARISH. Realized ~59%. Default 2.0."""

    # ── Volatility Squeeze (BB contraction → expansion) ────────────────────
    bb_squeeze_min: float = 0.0
    """Minimum Bollinger Band width percentile to consider a squeeze.
    Lower values = tighter squeeze. 0 = disabled.
    Squeeze detected when BB width is below this percentile vs trailing history,
    then triggers when BB width expands above the squeeze threshold."""

    bb_squeeze_weight: float = 0.0
    """Weight for BB squeeze expansion score. When BB width was tight and
    starts expanding (pre-breakout pattern), adds score proportional to
    the width increase. 0 = disabled."""

    atr_expansion_weight: float = 0.0
    """Weight for ATR expansion ratio. When current ATR is higher than the
    trailing 28-period average ATR, the ratio predicts imminent volatility.
    Score: min(expansion_ratio - 1.0, 2.0) * weight. 0 = disabled."""

    bb_position_weight: float = 0.0
    """Weight for BB position scoring. When close is near the upper band
    (>80%) in a LONG direction, or near the lower band (<20%) in a SHORT
    direction, adds score. Catches momentum continuation setups."""

    # ── Range-Ratio (HH/LL) precursor — OOS-validated 2026-10 ──────────────
    range_ratio_weight: float = 0.0
    """Weight for the HH/LL range-structure precursor. This is the ONLY family
    that survived clean out-of-sample validation (BTC LL-ratio exhaustion → LONG;
    ETH HH-ratio compression). Rewards EITHER: low hh_ratio (few higher highs =
    coiling/compression) OR high ll_ratio (many lower lows = seller exhaustion).
    Score = max(compression, exhaustion, 0) * weight, LONG-biased. 0 = disabled."""

    range_ratio_lookback: int = 60
    """Candles over which hh_ratio / ll_ratio are computed (matches research K)."""

    range_hh_max: float = 0.45
    """Compression threshold: hh_ratio <= this = few higher highs (coiled)."""

    range_ll_min: float = 0.50
    """Exhaustion threshold: ll_ratio >= this = many lower lows (washed out)."""

    min_precursors: int = 0
    """Minimum number of distinct precursor types that must fire for a
    signal to be valid. 0 = disabled (all signals pass). Set to 2 or 3
    to require multi-precursor confirmation, reducing false positives."""

    # ── Liquidation Data (from Binance liquidation engine) ──────────────────
    liquidation_weight: float = 0.0
    """Weight for liquidation imbalance score. When massive SHORT liquidations
    occur (short squeeze), price is likely to move UP. When massive LONG
    liquidations occur, price is likely to move DOWN.
    Score = imbalance ratio * volume scale * weight.
    Range: typically -3.0 to +3.0 before weight multiplication."""

    # ── Mean Reversion (RSI extremes) ──────────────────────────────────────
    mean_reversion_weight: float = 0.0
    """Weight for mean reversion signal. Enters when RSI is extreme:
    RSI < 30 = oversold → LONG signal (expect bounce)
    RSI > 70 = overbought → SHORT signal (expect pullback)
    Opposite of momentum trading."""

    # ── Liquidation Proximity ──────────────────────────────────────────────
    liquidation_proximity_weight: float = 0.0
    """Weight for proximity to recent liquidation levels (price extremes).
    When price is near recent swing lows (support) for LONGs or recent swing
    highs (resistance) for SHORTs, adds score bonus."""

    # ── Time-of-Day Filter ─────────────────────────────────────────────────
    allowed_start_hour: int = 0
    """Earliest hour (UTC) to allow signal entry. 0 = no filter.
    Used with allowed_end_hour to create a trading window."""
    allowed_end_hour: int = 24
    """Latest hour (UTC) to allow signal entry. 24 = no filter.
    Trading window: [allowed_start_hour, allowed_end_hour)."""

    # ── Funding Rate Mean-Reversion (leading indicator) ─────────────────────
    funding_rate_weight: float = 0.0
    """Weight for extreme funding rate signal. Funding rate < -0.006 (LONG)
    or > +0.006 (SHORT) adds score proportional to extremity.
    Score contribution: |funding_rate| * 100 * weight (e.g., 0.008 * 100 * 5 = +4)."""

    funding_momentum_weight: float = 0.0
    """Weight for funding rate momentum (rate of change). When funding is
    extreme and normalizing, adds bonus: +score for LONG if funding rising,
    +score for SHORT if funding falling."""

    oi_change_weight: float = 0.0
    """Weight for open interest change confirmation. OI declining = short
    covering (bullish for LONG). OI rising = short adding (bearish)."""

    min_abs_funding_rate: float = 0.0
    """Minimum absolute funding rate to activate funding scoring.
    0.006 = 0.6% extreme threshold. 0 = no filter."""

    min_funding_momentum: float = 0.0
    """Minimum funding rate change per hour to contribute score.
    0.00003 = +0.003%/hour. 0 = no filter."""

    max_oi_change: float = 0.0
    """Maximum absolute OI change fraction to allow funding scoring.
    0.02 = 2% max OI increase. 0 = no filter."""

    # ── Funding Interval & Pre-Funding Dip (added Jun 2026) ──────────────
    funding_interval_weight: float = 0.0
    """Weight for funding interval bonus. Shorter intervals (1h) are more
    expensive than longer (8h). Scaled: score = (8/interval) × weight.
    8h = 1×, 4h = 2×, 2h = 4×, 1h = 8×."""

    pre_funding_dip_weight: float = 0.0
    """Weight for pre-funding dip entry bonus. When funding is extreme
    and next funding is 15-45 min away, adds score bonus for the expected
    dip/settlement bounce. Higher = more aggressive dip capture."""

    interval_switch_weight: float = 0.0
    """Weight for funding interval switch signal. When a symbol's funding
    interval decreases (e.g., 4h→1h), it signals a volatility event.
    Adds score bonus proportional to the interval change magnitude."""

    # ── Risk management (target/stop computation) ──────────────────────────
    atr_stop_mult: float = 3.0
    """ATR multiplier for stop loss placement. stop = entry ± (ATR × mult).
    Raised to 3.0 from 1.5: stops were too tight (0.7% on ETH = noise stops).
    3.0×ATR gives ~1.4% on ETH, reducing noise stops while keeping R:R."""

    rr_ratio: float = 2.0
    """Risk-to-reward ratio. target = entry ± (stop_distance × RR).
    SWING strategies optimized to 1.5-2.5. Higher = more ambitious targets."""

    # ── Exit geometry type (Nov 2026) ────────────────────────────────────────
    # How stop/target prices are derived. All exits resolve to a FIXED
    # stop_price + target_price at signal time (the only thing the bridge/bot
    # can execute) unless exit_type marks a DYNAMIC exit, which the backtest
    # simulates bar-by-bar and the trailing engine executes live.
    exit_type: str = "atr_rr"
    """Selects the stop/target geometry:
      atr_rr      (default) stop = entry ± ATR×atr_stop_mult; target = stop×rr_ratio
      pct_rr      stop = entry ± entry×exit_pct_pct/100;      target = stop×rr_ratio
      ema_atr     stop = ATR×atr_stop_mult UNDER the exit_ema level (LONG) / ABOVE (SHORT);
                  target = stop_dist×rr_ratio
      ema_opposite stop = ATR under exit_ema; target = at the OPPOSITE exit_ema2 level
      mtf_regime  stop = ATR×atr_stop_mult; target = stop×rr_ratio, but entry is
                  gated by the higher-TF regime (allowed_direction must agree)
      ema_cross_dynamic  (DYNAMIC) SL fixed; position CLOSED when price crosses
                  back through exit_ema (LONG: close<cross; SHORT: close>cross)
      time_exit   (DYNAMIC) SL fixed; position auto-closed after max_hold_bars
    The dynamic types use a simulation path in the backtest + the trailing
    engine live; the fixed types are plain price pairs deployable now."""

    exit_ema: int = 0
    """EMA period used by ema_atr / ema_opposite / ema_cross_dynamic exits.
     0 = unused."""

    exit_ema2: int = 0
    """Second EMA (opposite band) for ema_opposite. 0 = fall back to exit_ema."""

    exit_pct_pct: float = 0.0
    """Percent stop for pct_rr (e.g. 1.5 = 1.5%). 0 = unused."""

    max_hold_bars: int = 0
    """Max bars before forced exit for time_exit / as a cap on any dynamic exit.
     0 = unlimited."""

    exit_params: dict = field(default_factory=dict)
    """Free-form extra params for an exit_type (e.g. {"ema": 50, "cross_cut": 0.5}
    for advanced geometry). Leave empty for the standard named fields above."""

    # ── Alert thresholds ────────────────────────────────────────────────────
    alert_min_score: float = 7.0
    """Minimum absolute composite score to trigger a Telegram alert."""

    alert_require_multi_source: bool = True
    """Alerts require >= 2 independent sources confirming direction."""

    # ── Filters ───────────────────────────────────────────────────────────
    min_market_cap_usd: float = 0.0
    """Minimum market cap in USD. 0 = no filter.
    Bands: micro=50M, small=200M, mid=500M, large=1B, mega=10B."""

    max_market_cap_usd: float = 0.0
    """Maximum market cap in USD. 0 = no filter.
    Use to target small/mid cap only (e.g. max=2B)."""

    mcap_tier: Optional[str] = None
    """Named market-cap tier preset. Maps to min/max_market_cap_usd at
    scoring time. Options: 'micro'(>=50M), 'small'(>=200M), 'mid'(>=500M),
    'large'(>=1B), 'mega'(>=10B). None = use raw USD fields only.
    If both a tier AND raw USD bounds are set, the RAW bounds take precedence
    (explicit numbers win over a preset)."""

    min_volume_relative: float = 0.0
    """Minimum relative volume vs 10-bar average. 0 = no filter.
    1.0 = at least average. 1.5 = 50% above average. 2.0 = double average."""

    min_atr_pct: float = 0.0
    """Minimum ATR% (14-period ATR / close). 0 = no filter.
    Filters out low-volatility symbols that tend to produce FLAT resolutions.
    0.3 for 1h, 0.5 for active pairs, 1.0+ for volatile pairs."""

    max_atr_pct: float = 0.0
    """Maximum ATR% (ceiling). 0 = no filter.
    Combined with min_atr_pct this forms a volatility BAND: a config can target
    low-vol only (min=0, max=0.2), mid-vol (0.2<atr<0.5), or high-vol only
    (min=0.5). 0.0 = open-ended ceiling."""

    min_adx: float = 0.0
    """Minimum ADX for trending market confirmation. 0 = no filter.
    25 = weakly trending. 40 = strongly trending."""

    # ── Regime-aware direction bias ──────────────────────────────────────
    regime_dir_bear_short_bonus: float = 0.0
    """Bonus score added to SHORT signals when market regime is BEAR_TRENDING.
    In a bear market short trades naturally perform better. 2.0 = +2 score.
    0.0 = disabled."""

    regime_dir_bear_long_penalty: float = 0.0
    """Penalty subtracted from LONG signals when market regime is BEAR_TRENDING.
    In a bear market long trades are risky. 2.0 = -2 score.
    0.0 = disabled."""

    regime_dir_bull_long_bonus: float = 0.0
    """Bonus score added to LONG signals when market regime is BULL_TRENDING.
    0.0 = disabled."""

    regime_dir_bull_short_penalty: float = 0.0
    """Penalty subtracted from SHORT signals when market regime is BULL_TRENDING.
    0.0 = disabled."""

    min_rsi: float = 0.0
    """Minimum RSI14. 0 = no filter."""

    max_rsi: float = 0.0
    """Maximum RSI14. 0 = no filter. Use 70 to avoid overbought entries."""

    coin_type_filter: List[str] = field(default_factory=lambda: ["ANY"])
    """Coin type whitelist. ['ANY'] = no filter.
    Options: LAYER1, LAYER2, DEFI, MEME, AI, INFRA, GAMING, OTHER."""

    exclude_coin_types: List[str] = field(default_factory=list)
    """Coin types to always exclude (applied on top of coin_type_filter)."""

    market_regime_filter: str = "OFF"
    """Market regime filter: 'OFF' (no filter), 'BTC' (check BTC trend), 'ETH' (check ETH trend).
    When set, LONG signals are blocked if the market is in a downtrend (price < EMA20),
    and SHORT signals are blocked if the market is in an uptrend (price > EMA20).
    Uses BTCUSDT or ETHUSDT 1h EMA20 as the trend indicator."""

    require_multi_timeframe_alignment: bool = False
    """If True, require SHORT_TERM and MEDIUM_TERM trend to agree in direction.
    Eliminates counter-trend entries but reduces signal count significantly."""

    # ── Metadata ──────────────────────────────────────────────────────────
    display_types_extra: List[str] = field(default_factory=list)
    """Additional altFINS display_types to fetch for this config's scoring.
    These are fetched alongside the base fields in each scan cycle."""

    symbol_whitelist: List[str] = field(default_factory=list)
    """Explicit symbol whitelist. Empty list = no filter (use coin_type_filter).
    Example: ['BTCUSDT', 'ETHUSDT'] = only these symbols."""

    use_dynamic_majors: bool = False
    """When True, filter to the DYNAMIC major-crypto symbol list written weekly
    by scripts/update_major_symbols.py → data/major_symbols.json (top-N USDT-M
    perp majors by 24h quote volume, junk/stocks/exotic excluded). This lets a
    config self-update its universe weekly without code edits. When the list
    is unavailable/empty it falls back to symbol_whitelist (or no filter)."""

    # ── OHLC-native signal source (V23+/V24+ family, Nov 2026) ──────────────
    # These configs are NOT driven by altFINS composite scoring. They are pure
    # OHLC strategies (MA-cross, mean-reversion, momentum, breakout, trend,
    # range-ratio) generated from resampled 1h candles by the ohlc-strategy
    # engine (src/edge_scanner/ohlc_strategies.py). The composite path IGNORES
    # these configs (burgertype != composite); the bridge reads their signals
    # from edge_signals like any other.
    burgertype: str = "composite"
    """Signal source: 'composite' (altFINS scoring, default) or 'ohlc' (OHLC
    native strategy engine). Gate used by the scanner/bridge to route a config
    to the right generator."""

    ohlc_strategy: str = ""
    """OHLC strategy type when burgertype='ohlc': 'ma_cross'|'meanrev'|
    'momentum'|'breakout'|'trend'|'rangeratio'. Empty = not an OHLC config."""

    ohlc_tf_hours: int = 0
    """OHLC timeframe in hours they base TF is resampled 1h -> {2,4,6,12,24}."""

    ohlc_params: dict = field(default_factory=dict)
    """OHLC strategy parameters (tuned, OOS-validated 2026-11-05). See
    STRATEGY_OPTIMIZATION.md §13 for the validated values per strategy."""

    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: str = ""

    status: str = "enabled"
    """Config lifecycle status:
       'active'   — Currently the ACTIVE_CONFIG (generates Telegram alerts)
       'enabled'  — Runs in scan, logs to DB, no Telegram alerts
       'disabled' — Not scanned, kept for historical records only
    """

    @property
    def is_active(self) -> bool:
        return self.status == "active"

    @property
    def is_enabled(self) -> bool:
        return self.status in ("active", "enabled")

    @property
    def is_disabled(self) -> bool:
        return self.status == "disabled"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ScoringConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def get_required_display_types(self) -> List[str]:
        """Return the complete list of altFINS display_types needed for this config."""
        base = ["SHORT_TERM_TREND", "VOLUME_RELATIVE", "MARKET_CAP"]
        if self.adx_weight > 0 or self.min_adx > 0:
            base.append("ADX")
        if self.obv_trend_weight > 0:
            base.append("OBV_TREND")
        if self.medium_term_trend_weight > 0 or self.require_multi_timeframe_alignment:
            base.append("MEDIUM_TERM_TREND")
        if self.rsi_momentum_weight > 0 or self.min_rsi > 0 or self.max_rsi > 0:
            base.append("RSI14")
        if self.price_change_1w_weight > 0:
            base.append("PRICE_CHANGE_1W")
        if self.tr_vs_atr_weight > 0 or self.min_atr_pct > 0 or self.max_atr_pct > 0:
            base += ["TR_VS_ATR", "ATR"]
        # display_types_extra skipped here — use only known altFINS display types
        base += [dt for dt in self.display_types_extra
                 if dt not in ("VOLUME_DIVERGENCE", "SMART_MONEY_INDEX", "LOW_FLOAT_SQUEEZE",
                              "CAPITAL_GAINS", "FUNDING_RATE")]
        return list(dict.fromkeys(base))  # deduplicate, preserve order

    def passes_filters(self, symbol: str, screener_row: dict) -> tuple[bool, str]:
        """Check if a symbol passes this config's filters.
        Returns (passes: bool, reason: str). reason is '' if passes=True."""
        additional = screener_row.get("additionalData", {}) if screener_row else {}

        # Market cap filters (raw USD + optional named tier)
        lo, hi = resolve_mcap_bounds(self.min_market_cap_usd,
                                     self.max_market_cap_usd, self.mcap_tier)
        if lo > 0 or hi > 0:
            mc = parse_market_cap(additional.get("MARKET_CAP", 0))
            if mc > 0:
                if lo > 0 and mc < lo:
                    return False, f"mcap=${mc/1e6:.0f}M < min=${lo/1e6:.0f}M"
                if hi > 0 and mc > hi:
                    return False, f"mcap=${mc/1e6:.0f}M > max=${hi/1e6:.0f}M"

        # Volume filter
        if self.min_volume_relative > 0:
            vol = parse_float(additional.get("VOLUME_RELATIVE", 0))
            if vol < self.min_volume_relative:
                return False, f"vol_rel={vol:.2f} < min={self.min_volume_relative}"

        # Volatility band — min AND max ATR%
        # atr_pct = ATR / price from screener data. Price may live in the
        # additionalData payload or the row's top-level lastPrice field.
        atr_pct = 0.0
        atr_raw = parse_float(additional.get("ATR", 0))
        price = parse_float(additional.get("LAST_PRICE", additional.get("PRICE", 0)))
        if price <= 0 and screener_row:
            price = parse_float(screener_row.get("lastPrice", 0))
        if screener_row and price <= 0:
            price = parse_float(screener_row.get("last_price", 0))
        if atr_raw > 0 and price > 0:
            atr_pct = (atr_raw / price) * 100.0
        if self.min_atr_pct > 0 and 0 < atr_pct < self.min_atr_pct:
            return False, f"atr%={atr_pct:.2f} < min={self.min_atr_pct}"
        if self.max_atr_pct > 0 and atr_pct > self.max_atr_pct:
            return False, f"atr%={atr_pct:.2f} > max={self.max_atr_pct}"

        # ADX filter
        if self.min_adx > 0:
            adx = parse_adx(additional.get("ADX", 0))
            if adx < self.min_adx:
                return False, f"ADX={adx:.1f} < min={self.min_adx}"

        # RSI filters
        rsi = parse_rsi(additional.get("RSI14", 50))
        if self.min_rsi > 0 and rsi < self.min_rsi:
            return False, f"RSI={rsi:.1f} < min={self.min_rsi}"
        if self.max_rsi > 0 and rsi > self.max_rsi:
            return False, f"RSI={rsi:.1f} > max={self.max_rsi}"

        # Multi-timeframe alignment
        if self.require_multi_timeframe_alignment:
            st = parse_trend_score_extended(additional.get("SHORT_TERM_TREND", ""))
            mt = parse_trend_score_extended(additional.get("MEDIUM_TERM_TREND", ""))
            if st != 0 and mt != 0 and (st > 0) != (mt > 0):
                return False, f"ST/MT trend misaligned (st={st:.0f} mt={mt:.0f})"

        # Coin type filters
        coin_type = get_coin_type(symbol)
        if "ANY" not in self.coin_type_filter and coin_type not in self.coin_type_filter:
            return False, f"coin_type={coin_type} not in {self.coin_type_filter}"
        if coin_type in self.exclude_coin_types:
            return False, f"coin_type={coin_type} excluded"

        # Symbol whitelist — strip USDT suffix for comparison
        check_symbol = symbol.replace("USDT", "")
        whitelist_clean = [s.replace("USDT", "") for s in (self.symbol_whitelist or [])]
        if self.use_dynamic_majors:
            dyn = self._dynamic_majors()
            if dyn:
                whitelist_clean = list(dyn)  # dynamic list REPLACES static whitelist
        if whitelist_clean and check_symbol not in whitelist_clean:
            return False, f"symbol {check_symbol} not in whitelist: {whitelist_clean}"

        return True, ""

    def _dynamic_majors(self) -> Optional[frozenset]:
        """Load the dynamic major-crypto symbol set from data/major_symbols.json
        (written weekly by scripts/update_major_symbols.py). Cached ~5 min.
        Returns None if unavailable/empty (caller falls back to static whitelist
        or no filter)."""
        import json as _json, os as _os, time as _time
        now = _time.time()
        if now - _dynamic_majors_cache['t'] < 300:
            return _dynamic_majors_cache['syms']
        _dynamic_majors_cache['t'] = now
        _dynamic_majors_cache['syms'] = None
        try:
            p = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                              '..', '..', 'data', 'major_symbols.json')
            with open(p) as f:
                data = _json.load(f)
            bare = data.get('symbols_bare') or []
            if bare:
                _dynamic_majors_cache['syms'] = frozenset(bare)
        except Exception:
            pass
        return _dynamic_majors_cache['syms']

    def compute_extended_score(self, additional: dict, base_score: float, direction_hint: float) -> tuple[float, dict]:
        """Compute extended signal contributions beyond the base 5 sources.

        Returns (extra_score, extra_components).
        direction_hint: positive = bullish context, negative = bearish.
        """
        extra = 0.0
        components: dict = {}

        # ADX momentum bonus — rewards strongly trending markets
        if self.adx_weight > 0:
            adx = parse_adx(additional.get("ADX", 0))
            if adx > 25:
                adx_contrib = min((adx - 25) / 75, 1.0) * self.adx_weight
                extra += adx_contrib if direction_hint >= 0 else -adx_contrib
            components["adx"] = adx

        # OBV trend — on-balance volume confirms price direction
        if self.obv_trend_weight > 0:
            obv_pct = parse_obv_trend(additional.get("OBV_TREND", 0))
            obv_contrib = max(-1.0, min(1.0, obv_pct / 100)) * self.obv_trend_weight
            extra += obv_contrib
            components["obv_trend_pct"] = obv_pct

        # Medium-term trend alignment bonus
        if self.medium_term_trend_weight > 0:
            mt = parse_trend_score_extended(additional.get("MEDIUM_TERM_TREND", ""))
            extra += mt * self.medium_term_trend_weight
            components["medium_term_trend"] = mt

        # RSI momentum zone (not overbought/oversold extremes)
        if self.rsi_momentum_weight > 0:
            rsi = parse_rsi(additional.get("RSI14", 50))
            if 45 <= rsi <= 70:
                # Bullish momentum zone — score proportional to how far above 50
                extra += ((rsi - 50) / 20) * self.rsi_momentum_weight
            elif 30 <= rsi < 45:
                # Bearish momentum zone
                extra -= ((50 - rsi) / 20) * self.rsi_momentum_weight
            # RSI < 30 or > 70 (extremes): no contribution — don't chase
            components["rsi14"] = rsi

        # 1-week price change momentum
        if self.price_change_1w_weight > 0:
            pct = parse_price_change_pct(additional.get("PRICE_CHANGE_1W", 0))
            contribution = max(-1.0, min(1.0, pct / 10)) * self.price_change_1w_weight
            extra += contribution
            components["price_change_1w_pct"] = pct

        # TR/ATR ratio — breakout detection
        if self.tr_vs_atr_weight > 0:
            ratio = parse_float(additional.get("TR_VS_ATR", 0))
            if ratio > 0:
                contrib = max(0.0, min(1.0, (ratio - 1) / 2)) * self.tr_vs_atr_weight  # assume max 3.0 for normalization
                extra += contrib
            components["tr_vs_atr"] = ratio

        return extra, components

# ---------------------------------------------------------------------------
# Configuration definitions
# ---------------------------------------------------------------------------

CONFIG_V1_0 = ScoringConfig(
    version="1.0",
    description="Baseline: Original scoring formula with equal weights [DISABLED — replaced by V1.4/V1.5]",
    status="disabled",
    trend_weight=1.0,
    volume_relative_weight=1.0,
    signal_feed_weight=1.0,
    scanner_hit_weight=1.0,
    onchain_netflow_weight=1.0,
    # Alert thresholds
    alert_min_score=4.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

CONFIG_V1_1 = ScoringConfig(
    version="1.1",
    description="Volume-weighted: Higher weight for volume relative (2.0) [DISABLED Nov 2026 — realized bleeder: +$31 all-time but −$244 over last-30d, WR 39%]",
    status="disabled",
    trend_weight=1.0,
    volume_relative_weight=2.0,
    signal_feed_weight=1.0,
    scanner_hit_weight=1.0,
    onchain_netflow_weight=1.0,
    # Alert thresholds
    alert_min_score=4.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

CONFIG_V1_2 = ScoringConfig(
    version="1.2",
    description="Signal-focused: Higher weight for signal feed (2.0)",
    trend_weight=1.0,
    volume_relative_weight=1.0,
    signal_feed_weight=2.0,
    scanner_hit_weight=1.0,
    onchain_netflow_weight=1.0,
    # Alert thresholds
    alert_min_score=4.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

CONFIG_V1_3 = ScoringConfig(
    version="1.3",
    description="On-chain focused: Higher weight for on-chain netflow (2.0)",
    trend_weight=1.0,
    volume_relative_weight=1.0,
    signal_feed_weight=1.0,
    scanner_hit_weight=1.0,
    onchain_netflow_weight=2.0,
    # Alert thresholds
    alert_min_score=4.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

CONFIG_V1_4 = ScoringConfig(
    version="1.4",
    description="Scanner-focused: Higher weight for scanner hits (2.0). Active config.",
    trend_weight=1.0,
    volume_relative_weight=1.0,
    signal_feed_weight=1.0,
    scanner_hit_weight=2.0,
    onchain_netflow_weight=1.0,
    # Risk management
    atr_stop_mult=3.0,
    rr_ratio=1.3,
    # Alert thresholds
    alert_min_score=4.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    market_regime_filter="BTC",
    # Metadata
    display_types_extra=[],
)

# ── CONFIG_V1_5 — Conservative R:R (1.2) ──
# Lower risk-reward ratio based on analysis: average peak is ~49% of target.
CONFIG_V1_5 = ScoringConfig(
    version="1.5",
    description="Conservative R:R (1.2): Lower R:R for higher TP hit rate.",
    rr_ratio=1.2,
    alert_min_score=4.0,
    display_types_extra=[],
)

# ── CONFIG_V10_0 — Chart Pattern Strategy ──
# Uses altFINS technical-analysis page to detect chart patterns.
# Scores coins based on pattern type, outlook, and stage.
# Breakout > Emerging. Bullish/Bearish direction + pattern confirmation.
CONFIG_V10_0 = ScoringConfig(
    version="10.0",
    description="Chart Pattern Hunter: Scores coins with confirmed altFINS chart patterns (Bullish Flag, Falling Wedge, etc.). Breakout stage > Emerging.",
    # Low trend/volume weights — patterns are the primary signal
    trend_weight=0.2,
    volume_relative_weight=0.5,
    signal_feed_weight=1.0,
    scanner_hit_weight=0.5,
    # Pattern scoring (requires scraper data)
    chart_pattern_weight=5.0,
    # ATR filter — patterns need volatility
    min_atr_pct=0.15,
    # R:R
    rr_ratio=1.3,
    # Filters
    min_abs_score=4.0,
    alert_min_score=4.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    display_types_extra=[],
)

# ── CONFIG_V10_1 — Chart Pattern, success-weighted cells ──
# Same pattern scanner as 10.0 but weights each (stage,outlook) cell by OUR
# realized success (Nov 2026, n=335): Breakout/Bull 64.6% (2x), Emerging/Bull
# ~52% (0.5x, ≈breakeven — don't push), Emerging/Bear 36% (0.2x — kill the
# drag), Breakout/Bear 59% (1x). Pattern TYPE itself stays unweighted (n too
# thin per type to bank alone). CANDIDATE — must beat 10.0 OUT-OF-SAMPLE before
# it routes; disabled until the OOS gate passes it.
CONFIG_V10_1 = ScoringConfig(
    version="10.1",
    description="Chart Pattern, success-weighted cells: re-weights (stage,outlook) by realized WR. Breakout/Bull 2x, Emerg/Bull 0.5x, Emerg/Bear 0.2x, Brkout/Bear 1x. CANDIDATE — awaits OOS vs 10.0.",
    status="disabled",
    # Same low trend/volume — patterns are the primary signal
    trend_weight=0.2,
    volume_relative_weight=0.5,
    signal_feed_weight=1.0,
    scanner_hit_weight=0.5,
    # Pattern scoring (requires scraper data)
    chart_pattern_weight=5.0,
    # Success-weighted per-cell multipliers
    chart_pattern_breakout_bull_mult=2.0,
    chart_pattern_emerging_bull_mult=0.5,
    chart_pattern_emerging_bear_mult=0.2,
    chart_pattern_breakout_bear_mult=1.0,
    # ATR filter — patterns need volatility
    min_atr_pct=0.15,
    # R:R
    rr_ratio=1.3,
    # Filters
    min_abs_score=4.0,
    alert_min_score=4.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    display_types_extra=[],
)

# Multi-timeframe alignment configs
CONFIG_V2_0 = ScoringConfig(
    version="2.0",
    description="Multi-timeframe: Requires ST and MT trend alignment [DISABLED — replaced by V2.2]",
    status="disabled",
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    medium_term_trend_weight=0.3,
    require_multi_timeframe_alignment=True,
    # Alert thresholds
    alert_min_score=5.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=["MEDIUM_TERM_TREND"],
)

CONFIG_V2_1 = ScoringConfig(
    version="2.1",
    description="Multi-timeframe + Volume: MT alignment + higher volume weight",
    trend_weight=0.3,
    volume_relative_weight=0.3,
    signal_feed_weight=0.2,
    scanner_hit_weight=0.1,
    onchain_netflow_weight=0.1,
    medium_term_trend_weight=0.3,
    require_multi_timeframe_alignment=True,
    # Alert thresholds
    alert_min_score=5.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=["MEDIUM_TERM_TREND"],
)

# ── CONFIG_V2_2 — Soft Multi-Timeframe (bonus, not gate) ──
# Replaces V2.0: removes the binary `require_multi_timeframe_alignment` gate
# that caused 90.1% flat rate. MT alignment is still rewarded via
# medium_term_trend_weight but no longer required.
CONFIG_V2_2 = ScoringConfig(
    version="2.2",
    description="Soft MT Alignment: MT trend bonus (no binary gate) + volatility filter + regime bias",
    trend_weight=0.35,
    volume_relative_weight=0.2,
    signal_feed_weight=0.25,
    scanner_hit_weight=0.15,
    onchain_netflow_weight=0.05,
    medium_term_trend_weight=0.3,
    require_multi_timeframe_alignment=False,
    # Quality filters from V7.x
    min_atr_pct=0.2,
    min_adx=18,
    min_volume_relative=0.5,
    # Volume divergence for early entry
    volume_divergence_weight=2.0,
    # Regime-aware direction bias
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=1.5,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=1.5,
    # Alert thresholds
    alert_min_score=5.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=["MEDIUM_TERM_TREND", "VOLUME_DIVERGENCE"],
)

# ADX momentum configs
CONFIG_V3_0 = ScoringConfig(
    version="3.0",
    description="ADX filter: Requires ADX >= 25 for trending market [DISABLED — replaced by V3.2]",
    status="disabled",
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    adx_weight=0.3,
    min_adx=25,
    # Alert thresholds
    alert_min_score=5.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=["ADX"],
)

CONFIG_V3_1 = ScoringConfig(
    version="3.1",
    description="Strong ADX filter: Requires ADX >= 40 for strong trend",
    status="disabled",  # DISABLED Sep 2026 (Didier): realized 40% WR, 0.83 payoff, -$46 since 21 Aug
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    adx_weight=0.3,
    min_adx=40,
    # Alert thresholds
    alert_min_score=5.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=["ADX"],
)

# ── CONFIG_V3_2 — Soft ADX Trend (bonus, not gate) ──
# Replaces V3.0: lowers min_adx from 25 -> 18 (soft filter, not hard gate).
# ADX above threshold still adds score via adx_weight but no longer blocks.
# Adds volume divergence confirmation + regime-aware direction bias.
CONFIG_V3_2 = ScoringConfig(
    version="3.2",
    description="Soft ADX Trend: ADX bonus (no hard gate) + volume divergence + regime bias",
    trend_weight=0.35,
    volume_relative_weight=0.2,
    signal_feed_weight=0.25,
    scanner_hit_weight=0.15,
    onchain_netflow_weight=0.05,
    adx_weight=0.3,
    min_adx=18,
    # Non-trend confirmation: ADX alone isn't enough
    require_non_trend_confirmation=True,
    # Quality filters from V7.x
    min_atr_pct=0.2,
    min_volume_relative=0.5,
    # Volume divergence for confirmation
    volume_divergence_weight=2.0,
    # Regime-aware direction bias
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=1.5,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=1.5,
    # Alert thresholds
    alert_min_score=5.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=["ADX", "VOLUME_DIVERGENCE"],
)

# Breakout intensity configs
CONFIG_V4_0 = ScoringConfig(
    version="4.0",
    description="TR/ATR breakout: Rewards high volatility expansion",
    status="disabled",  # DISABLED Sep 2026 (Didier): realized 17.6% WR, -$118 since 21 Aug — worst on book
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    tr_vs_atr_weight=0.3,
    # Alert thresholds
    alert_min_score=5.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=["TR_VS_ATR", "ATR"],
)

CONFIG_V4_1 = ScoringConfig(
    version="4.1",
    description="TR/ATR + Volume: Breakout with volume confirmation",
    trend_weight=0.3,
    volume_relative_weight=0.3,
    signal_feed_weight=0.2,
    scanner_hit_weight=0.1,
    onchain_netflow_weight=0.1,
    tr_vs_atr_weight=0.3,
    # Alert thresholds
    alert_min_score=5.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=["TR_VS_ATR", "ATR"],
)

# Coin-type specific configs
CONFIG_V5_0 = ScoringConfig(
    version="5.0",
    description="DEFI-focused: Filters to DEFI coins only",
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["DEFI"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

CONFIG_V5_1 = ScoringConfig(
    version="5.1",
    description="AI-focused: Filters to AI coins only",
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["AI"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

CONFIG_V5_2 = ScoringConfig(
    version="5.2",
    description="Balanced DeFi/AI: 50/50 split between DEFI and AI",
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["DEFI", "AI"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

# CEO suggested pattern configs
CONFIG_V6_0 = ScoringConfig(
    version="6.0",
    description="Pullback opportunity: Looks for pullbacks in uptrends",
    trend_weight=0.3,
    volume_relative_weight=0.2,
    signal_feed_weight=10.0,  # Heavy weight on signal feed
    scanner_hit_weight=0.1,
    onchain_netflow_weight=0.1,
    max_rsi=70.0,
    min_volume_relative=1.0,
    min_market_cap_usd=50_000_000,
    medium_term_trend_weight=0.3,
    # Alert thresholds
    alert_min_score=7.0,
    alert_require_multi_source=True,
    # Filters
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=["MEDIUM_TERM_TREND", "RSI14"],
    status="disabled",  # DISABLED Aug 2026: measured weak (PF ~1.8 but n=19, WR 40%)
)

CONFIG_V6_1 = ScoringConfig(
    version="6.1",
    description="Breakout momentum: Looks for breakouts with volume confirmation",
    trend_weight=0.3,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    scanner_hit_weight=10.0,  # Heavy weight on scanner hits
    onchain_netflow_weight=0.1,
    min_volume_relative=1.5,
    min_market_cap_usd=100_000_000,
    # Alert thresholds
    alert_min_score=7.0,
    alert_require_multi_source=True,
    # Filters
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
    status="disabled",  # DISABLED Aug 2026: measured weak (WR 45%, PF 0.94)
)

# ── CONFIG_V6_2 — Pullback Strategy (63.6% WR) ──
# Catches pullbacks in trending markets. Uses moderate trend + volume confirmation.
# Best performing config by WR. Originally defined but removed from file — restored.
CONFIG_V6_2 = ScoringConfig(
    version="6.2",
    description="Pullback strategy: Catches pullbacks in trending markets with volume confirmation. 63.6% WR.",
    trend_weight=0.35,
    volume_relative_weight=0.25,
    signal_feed_weight=0.25,
    scanner_hit_weight=0.1,
    onchain_netflow_weight=0.1,
    min_volume_relative=0.5,
    # Alert thresholds
    alert_min_score=7.0,
    alert_require_multi_source=False,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

# ── CONFIG_V6_3 — Pullback v2 (reduced flats, maintained WR) ──
# Based on V6.2 analysis: 64% flat rate from low-score, low-vol signals.
# Improvements:
#   - min_abs_score=4.0 rejects signals that are 100% flat (all V6.2 flats were below 5)
#   - min_atr_pct=0.2 avoids low-volatility traps (flats show near-zero return)
#   - min_volume_relative=1.0 increased from 0.5 (flats had lower volume)
#   - volume_divergence_weight=2.0 adds confirmation from buying pressure
#   - min_adx=15 filters out non-trending markets (pullbacks need trends)
CONFIG_V6_3 = ScoringConfig(
    version="6.3",
    description="Pullback v2: Reduced flats [DISABLED — 14.3% WR, EV=-3.50%]",
    status="disabled",
    trend_weight=0.35,
    volume_relative_weight=0.25,
    signal_feed_weight=0.20,
    scanner_hit_weight=0.10,
    onchain_netflow_weight=0.05,
    volume_divergence_weight=2.0,
    min_volume_relative=1.0,
    min_abs_score=4.0,
    min_adx=15,
    min_atr_pct=0.2,
    # Alert thresholds
    alert_min_score=7.0,
    alert_require_multi_source=False,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

# ── CONFIG_V6_4 — Flat Killer: Tight stop + close target ──
# Analysis showed 0% flat rate for signals resolving <15h.
CONFIG_V6_4 = ScoringConfig(
    version="6.4",
    description="Flat Killer: Tight stop (1.5×ATR) + close target (R:R 1.2) + high vol filter.",
    status="disabled",  # DISABLED Sep 2026 (Didier): realized -$99 since 21 Aug incl duplicate CRV; R-capture 0 for near-plan RR
    trend_weight=0.35,
    volume_relative_weight=0.25,
    signal_feed_weight=0.20,
    scanner_hit_weight=0.10,
    onchain_netflow_weight=0.05,
    volume_divergence_weight=2.0,
    atr_stop_mult=3.0,
    rr_ratio=1.2,
    min_volume_relative=1.2,
    min_atr_pct=0.3,
    min_adx=20,
    min_abs_score=4.0,
    alert_min_score=7.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
)

# ── CONFIG_V11_0 — Optimized Pro: best of all analysis ──
# Built from the deep analysis findings:
# 1. Score sweet spot 10-12 has 59.4% WR (vs 22% for 12+)
# 2. Chart patterns add confirmation (chart_pattern_weight)
# 3. Tight but reasonable stops (atr_stop_mult=3.0)
# 4. High min_abs_score=8.0 filters to only the best signals
# 5. Volume divergence + ADX filter out flat-inducing signals
# 6. R:R 1.2 for higher TP hit rate (V1.5 proved this works)
CONFIG_V11_0 = ScoringConfig(
    version="11.0",
    description="Optimized Pro: Built from deep analysis. 59.4% WR sweet spot (10-12 score), pattern confirmation, high-volume filters.",
    # Weights — moderate, patterns add confirmation
    trend_weight=0.3,
    volume_relative_weight=0.3,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=2.0,
    chart_pattern_weight=5.0,
    # Risk management
    atr_stop_mult=3.0,
    rr_ratio=1.2,
    # Filters — only high-conviction signals
    min_abs_score=7.0,
    short_min_abs_score=7.0,
    min_atr_pct=0.2,
    min_volume_relative=1.0,
    min_adx=15,
    require_non_trend_confirmation=True,
    market_regime_filter="BTC",
    # Alert thresholds
    alert_min_score=8.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
)

# ── CONFIG_V12_0 — Optimized Pro V2: parameter-optimized ──
# Built from 1296-parameter grid search against historical data.
# Best parameters: min_abs_score=9.0, rr_ratio=1.0, atr_stop_mult=3.0
# Yielded: 46.7% WR, +0.95% expectancy, 55.6% flat rate (135 signals)
CONFIG_V12_0 = ScoringConfig(
    version="12.0",
    description="Optimized Pro V2: Parameter-optimized via 1296-combo grid search. min_abs_score=9.0, rr_ratio=1.0, pattern confirmation.",
    # Weights
    trend_weight=0.3,
    volume_relative_weight=0.3,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=2.0,
    chart_pattern_weight=5.0,
    # Risk management — optimizer-proven
    atr_stop_mult=3.0,
    rr_ratio=1.0,
    # Filters — only highest-conviction signals
    min_abs_score=9.0,
    short_min_abs_score=9.0,
    min_atr_pct=0.15,
    min_volume_relative=0.5,
    min_adx=0,
    require_non_trend_confirmation=True,
    market_regime_filter="BTC",
    # Alert thresholds
    alert_min_score=9.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
)

# ── CONFIG_V13_0 — Auto-Evolved: LLM-suggested parameters ──
# Generated by auto-evolver. Uses higher ADX (25), RSI range (25-65),
# volume divergence + smart money index for confirmation.
CONFIG_V13_0 = ScoringConfig(
    version="13.0",
    description="Auto-Evolved: LLM-suggested. High ADX (25), RSI range (25-65), volume divergence + SMI confirmation.",
    # Weights
    trend_weight=0.5,
    volume_relative_weight=0.2,
    signal_feed_weight=0.2,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=4.0,
    smart_money_index_weight=3.0,
    # Risk management
    atr_stop_mult=3.0,
    rr_ratio=1.2,
    # Filters
    min_abs_score=8.0,
    short_min_abs_score=8.0,
    min_adx=25,
    min_atr_pct=0.5,
    min_volume_relative=0.5,
    require_non_trend_confirmation=True,
    market_regime_filter="BTC",
    # Alert thresholds
    alert_min_score=8.0,
    alert_require_multi_source=True,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
)

# ── CONFIG_V14_0 — Precursor Pattern Strategy (validated) ──
# Built from the full research pipeline:
# Phase 1-4: 234 events detected, 991 features extracted, 23 validated precursors
# Key validated findings (out-of-sample):
#   - BTC: Volume ratio >1.1x (d=0.59), Volume z-score >0.3 (d=0.58)
#   - BTC: Lower lows ratio >0.48 (d=1.16) — seller exhaustion before moves
#   - ETH: ATR >0.37% (d=0.70), BB width >1.42 (d=0.49)
#   - ETH: Higher highs ratio <0.45 (d=-0.71) — range compression
#   - Both: RSI 45-50 (neutral, not oversold) before moves
# Window: 30h (120 × 15m) | Lookback: 60h (240 × 15m)
CONFIG_V14_0 = ScoringConfig(
    version="14.0",
    description="Precursor Pattern: Validated ATR expansion + volume spike + BB squeeze before moves. BTC/ETH only. Uses market_data OHLCV precursors (not 5% move triggers).",
    status="enabled",
    # Precursor research validated BULLISH setups (ATR expansion + volume spike
    # + BB squeeze → UP move). Hard-restrict to LONG so bearish precursors
    # never mint SHORT signals from this config.
    allowed_directions=["LONG"],
    # Weights from validated precursors
    trend_weight=0.2,
    volume_relative_weight=3.0,  # Volume ratio >1.1x is key predictor (validated)
    signal_feed_weight=0.0,
    scanner_hit_weight=0.0,
    volume_divergence_weight=2.0,
    # Bollinger Band squeeze + position (new: wired into composite)
    bb_squeeze_min=20.0,  # BB width percentile — squeeze detected when BB < 20th %ile
    bb_squeeze_weight=2.0,  # Score for squeeze expansion after tight BB
    bb_position_weight=0.5,  # Score boost when close near upper/lower band
    # ATR expansion ratio (validated precursor: ATR accelerates before moves)
    atr_expansion_weight=1.5,  # Score for ATR expansion ratio >1.0x
    # Risk management
    atr_stop_mult=3.0,
    rr_ratio=1.0,
    # Filters from validated precursors — lowered for BTC low-vol regimes
    min_abs_score=5.0,
    min_atr_pct=0.20,  # BTC pre-move ATR was 0.23-0.30%; 0.20 catches low-vol squeezes
    min_volume_relative=0.5,  # altFINS data lags; 0.5 catches real spikes
    require_non_trend_confirmation=False,
    market_regime_filter="BTC",
    # Alert thresholds
    alert_min_score=5.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
    symbol_whitelist=["BTCUSDT", "ETHUSDT"],  # Precursor research was BTC/ETH only
    # Multi-precursor validation
    min_precursors=2,  # Require ≥2 precursor types to fire (reduces false positives)
    # Liquidation imbalance
    liquidation_weight=1.5,  # Short squeeze = bullish, long liquidation = bearish
)

# ── CONFIG_V14_1 — Precursor Pattern SHORT-focus ──
# Same precursor logic as V14.0 but biased toward SHORT signals:
# - BB position near lower band (<20%) scores higher
# - Volume divergence bearish detection weighted
# - ATR expansion in bearish context
# - Higher market regime penalty for LONG
# Designed to catch major breakdowns and reversals
CONFIG_V14_1 = ScoringConfig(
    version="14.1",
    description="Precursor Pattern SHORT: ATR expansion + volume spike + BB squeeze for bearish BTC/ETH. Same precursors as V14.0 but biased for SHORT setups.",
    status="enabled",
    # Designed as the SHORT counterpart of V14.0 — hard-restrict so bullish
    # precursors never mint LONG signals from this config.
    allowed_directions=["SHORT"],
    # Weights — lower trend weight, favor volume divergence for bearish detection
    trend_weight=0.2,
    volume_relative_weight=3.0,
    signal_feed_weight=0.0,
    scanner_hit_weight=0.0,
    volume_divergence_weight=3.0,  # Higher — catches bearish volume divergence
    # Bollinger Band squeeze + position
    bb_squeeze_min=20.0,
    bb_squeeze_weight=2.0,
    bb_position_weight=1.0,  # Higher — near lower band (<20%) = bearish continuation
    # ATR expansion
    atr_expansion_weight=1.5,
    # Risk management
    atr_stop_mult=3.0,
    rr_ratio=1.0,
    # Filters
    min_abs_score=5.0,
    short_min_abs_score=5.0,  # Same threshold for SHORT signals
    min_atr_pct=0.20,
    min_volume_relative=0.5,
    require_non_trend_confirmation=False,
    market_regime_filter="BTC",
    # Regime direction bias — favor SHORT in bear trends, penalize LONG
    regime_dir_bear_short_bonus=3.0,  # Extra bonus for SHORT in bear market
    regime_dir_bear_long_penalty=5.0,  # Big penalty for LONG in bear market
    # Alert thresholds
    alert_min_score=5.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
    symbol_whitelist=["BTCUSDT", "ETHUSDT"],
    # Multi-precursor validation
    min_precursors=2,
    # Liquidation imbalance — SHORT squeezes are especially powerful
    liquidation_weight=2.0,  # Higher weight for SHORT bias (short squeezes = violent upside)
)

# ── CONFIG_V14_0_0 — Precursor Pattern LONG · BTC (re-eval 2026-09-19) ──
# Split family 14.D.S: D=0 LONG, D=1 SHORT; S=0 BTC, S=1 ETH. This config = LONG/BTC.
# Cloned from V14.0 (LONG). Thresholds set to BTC LONG pre-move p25 from
# pattern_discovery_combined.json (2026-09-14): ATR p25 0.52%, volume p25 0.64.
# Weights = V14.0 values. CANDIDATE — disabled until OOS validation enables it.
CONFIG_V14_0_0 = ScoringConfig(
    version="14.0.0",
    description="Precursor Pattern LONG·BTC (re-eval 2026-09-19): BTC-only, per-pair thresholds. CANDIDATE — disabled until OOS validation.",
    status="disabled",
    allowed_directions=["LONG"],
    trend_weight=0.2,
    volume_relative_weight=3.0,
    signal_feed_weight=0.0,
    scanner_hit_weight=0.0,
    volume_divergence_weight=2.0,
    bb_squeeze_min=20.0,
    bb_squeeze_weight=2.0,
    bb_position_weight=0.5,
    atr_expansion_weight=1.5,
    atr_stop_mult=3.0,
    rr_ratio=1.0,
    min_abs_score=5.0,
    min_atr_pct=0.35,          # BTC LONG pre-move ATR p25 = 0.52%
    min_volume_relative=0.60,  # BTC LONG pre-move volume p25 = 0.64
    require_non_trend_confirmation=False,
    market_regime_filter="BTC",
    alert_min_score=5.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
    symbol_whitelist=["BTCUSDT"],
    min_precursors=2,
    liquidation_weight=1.5,
)

# ── CONFIG_V14_0_1 — Precursor Pattern LONG · ETH (re-eval 2026-09-19) ──
# LONG/ETH. Cloned from V14.0. Thresholds from ETH LONG pre-move data (2026-09-14):
# ATR p25 0.68%, volume p25 0.63. CANDIDATE — disabled until OOS validation.
CONFIG_V14_0_1 = ScoringConfig(
    version="14.0.1",
    description="Precursor Pattern LONG·ETH (re-eval 2026-09-19): ETH-only, per-pair thresholds. CANDIDATE — disabled until OOS validation.",
    status="disabled",
    allowed_directions=["LONG"],
    trend_weight=0.2,
    volume_relative_weight=3.0,
    signal_feed_weight=0.0,
    scanner_hit_weight=0.0,
    volume_divergence_weight=2.0,
    bb_squeeze_min=20.0,
    bb_squeeze_weight=2.0,
    bb_position_weight=0.5,
    atr_expansion_weight=1.5,
    atr_stop_mult=3.0,
    rr_ratio=1.0,
    min_abs_score=5.0,
    min_atr_pct=0.40,          # ETH LONG pre-move ATR p25 = 0.68%
    min_volume_relative=0.60,  # ETH LONG pre-move volume p25 = 0.63
    require_non_trend_confirmation=False,
    market_regime_filter="BTC",
    alert_min_score=5.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
    symbol_whitelist=["ETHUSDT"],
    min_precursors=2,
    liquidation_weight=1.5,
)

# ── CONFIG_V14_1_0 — Precursor Pattern SHORT · BTC (re-eval 2026-09-19) ──
# SHORT/BTC. Cloned from V14.1 (SHORT). Thresholds from BTC SHORT pre-move data
# (2026-09-14): ATR p25 0.62%, volume p25 0.55. CANDIDATE — disabled until OOS.
CONFIG_V14_1_0 = ScoringConfig(
    version="14.1.0",
    description="Precursor Pattern SHORT·BTC (re-eval 2026-09-19): BTC-only, per-pair thresholds. CANDIDATE — disabled until OOS validation.",
    status="disabled",
    allowed_directions=["SHORT"],
    trend_weight=0.2,
    volume_relative_weight=3.0,
    signal_feed_weight=0.0,
    scanner_hit_weight=0.0,
    volume_divergence_weight=3.0,
    bb_squeeze_min=20.0,
    bb_squeeze_weight=2.0,
    bb_position_weight=1.0,
    atr_expansion_weight=1.5,
    atr_stop_mult=3.0,
    rr_ratio=1.0,
    min_abs_score=5.0,
    short_min_abs_score=5.0,
    min_atr_pct=0.45,          # BTC SHORT pre-move ATR p25 = 0.62%
    min_volume_relative=0.55,  # BTC SHORT pre-move volume p25 = 0.55
    require_non_trend_confirmation=False,
    market_regime_filter="BTC",
    regime_dir_bear_short_bonus=3.0,
    regime_dir_bear_long_penalty=5.0,
    alert_min_score=5.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
    symbol_whitelist=["BTCUSDT"],
    min_precursors=2,
    liquidation_weight=2.0,
)

# ── CONFIG_V14_1_1 — Precursor Pattern SHORT · ETH (re-eval 2026-09-19) ──
# SHORT/ETH. Cloned from V14.1. Thresholds from ETH SHORT pre-move data (2026-09-14):
# ATR p25 0.77%, volume p25 0.59. CANDIDATE — disabled until OOS validation.
CONFIG_V14_1_1 = ScoringConfig(
    version="14.1.1",
    description="Precursor Pattern SHORT·ETH (re-eval 2026-09-19): ETH-only, per-pair thresholds. CANDIDATE — disabled until OOS validation.",
    status="disabled",
    allowed_directions=["SHORT"],
    trend_weight=0.2,
    volume_relative_weight=3.0,
    signal_feed_weight=0.0,
    scanner_hit_weight=0.0,
    volume_divergence_weight=3.0,
    bb_squeeze_min=20.0,
    bb_squeeze_weight=2.0,
    bb_position_weight=1.0,
    atr_expansion_weight=1.5,
    atr_stop_mult=3.0,
    rr_ratio=1.0,
    min_abs_score=5.0,
    short_min_abs_score=5.0,
    min_atr_pct=0.55,          # ETH SHORT pre-move ATR p25 = 0.77%
    min_volume_relative=0.55,  # ETH SHORT pre-move volume p25 = 0.59
    require_non_trend_confirmation=False,
    market_regime_filter="BTC",
    regime_dir_bear_short_bonus=3.0,
    regime_dir_bear_long_penalty=5.0,
    alert_min_score=5.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
    symbol_whitelist=["ETHUSDT"],
    min_precursors=2,
    liquidation_weight=2.0,
)

# ── CONFIG_V14_0_1_1 — Range-Ratio LONG · ETH (OOS-validated, 2026-10-14) ──
# The TRADEABLE version of the validated precursor. Only range-structure survived
# clean OOS (ETH HH-ratio compression). range_ratio_weight is primary; ATR/volume/BB
# (OOS-failed) are demoted. DISABLED — paper-trade on TestNet before enabling.
CONFIG_V14_0_1_1 = ScoringConfig(
    version="14.0.1.1",
    description="Range-Ratio LONG·ETH: compression-led (HH-ratio lowered pre-move), 60h lookback, per-pair ETH floors. Forward-validation (enabled, not active).",
    status="enabled",
    allowed_directions=["LONG"],
    trend_weight=0.2,
    volume_relative_weight=0.5,
    signal_feed_weight=0.0,
    scanner_hit_weight=0.0,
    volume_divergence_weight=0.5,
    bb_squeeze_min=20.0,
    bb_squeeze_weight=0.5,
    bb_position_weight=0.3,
    atr_expansion_weight=0.5,
    range_ratio_weight=3.0,   # primary precursor (validated)
    range_ratio_lookback=240, # ETH HH-ratio strongest OOS at K=240 (60h); compression window
    range_hh_max=0.46,        # fires when hh_ratio <= 0.46 (ETH pre-move 0.45 < ctrl 0.46)
    range_ll_min=0.55,        # LL not ETH's signal — make exhaustion rare
    atr_stop_mult=3.0,
    rr_ratio=1.2,
    min_abs_score=5.0,
    min_atr_pct=0.35,         # ETH higher-vol (pre-move ATR ~0.40%)
    min_volume_relative=0.30,
    require_non_trend_confirmation=False,
    market_regime_filter="BTC",
    alert_min_score=5.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
    symbol_whitelist=["ETHUSDT"],
    min_precursors=1,           # range-ratio alone can fire (it's the validated one)
    liquidation_weight=1.0,
)

# ── CONFIG_V14_0_0_1 — Range-Ratio LONG · BTC (OOS-validated, 2026-10-14) ──
# LONG·BTC range-ratio (BTC LL-ratio exhaustion survived OOS). Same pattern.
CONFIG_V14_0_0_1 = ScoringConfig(
    version="14.0.0.1",
    description="Range-Ratio LONG·BTC: exhaustion-led (LL-ratio elevated pre-move), 30h lookback, per-pair BTC floors. Forward-validation (enabled, not active).",
    status="enabled",
    allowed_directions=["LONG"],
    trend_weight=0.2,
    volume_relative_weight=0.5,
    signal_feed_weight=0.0,
    scanner_hit_weight=0.0,
    volume_divergence_weight=0.5,
    bb_squeeze_min=20.0,
    bb_squeeze_weight=0.5,
    bb_position_weight=0.3,
    atr_expansion_weight=0.5,
    range_ratio_weight=3.0,
    range_ratio_lookback=120, # BTC LL-ratio strongest OOS at K=120 (30h); exhaustion window
    range_hh_max=0.42,        # compression tighter — HH not BTC's primary signal
    range_ll_min=0.45,        # exhaustion fires when ll_ratio >= 0.45 (BTC pre-move 0.47 vs ctrl 0.45)
    atr_stop_mult=3.0,
    rr_ratio=1.2,
    min_abs_score=5.0,
    min_atr_pct=0.18,         # BTC lower-vol (pre-move ATR ~0.32%; dynamic ATR relaxes further)
    min_volume_relative=0.30,
    require_non_trend_confirmation=False,
    market_regime_filter="BTC",
    alert_min_score=5.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
    symbol_whitelist=["BTCUSDT"],
    min_precursors=1,
    liquidation_weight=1.0,
)

# ── CONFIG_V14_0_2 — Price-Action Range-Ratio FILTER on EMA50 base (2026-12) ──
# Pure OHLC, no external feed (Didier-directed). The only v14 shape that survived
# OOS after the 2026-12 multi-year test: direction from EMA50 base (current trend),
# range-ratio precursor (range structure, future-trend) gates WHETHER a fresh
# transition fires (compression->LONG in uptrend, exhaustion->SHORT in downtrend).
# OOS robust (aggregate + per-symbol BTC & ETH positive, train+OOS both >0):
#   EMA50/120h/K240/hh0.45/ll0.50: FULL +0.70R(n871) / 2y +0.61R / 1y +0.95R
#   EMA50/72h /K240/hh0.45/ll0.50: FULL +0.51R / 3y+0.18 / 2y+0.36 / 1y+0.08.
# ENVIRONMENT: this is the SIGNAL-validated shape; live EXIT (ATR SL/TP vs the
# 72-120h-hold used in OOS) is NOT yet validated -> forward-test on TestNet only,
# no live bridge until resolved execution confirms 30+ trades / Wilson CI>0.
CONFIG_V14_0_2 = ScoringConfig(
    version="14.0.2",
    description="Price-action range-ratio FILTER on EMA50 base (pure OHLC, 2-sided). OOS robust 2026-12. Forward-test (enabled, not active).",
    status="enabled",
    burgertype="ohlc", ohlc_strategy="rangeratio_filter", ohlc_tf_hours=1,
    ohlc_params={"ema": 50, "K": 240, "hh": 0.45, "ll": 0.50},
    allowed_directions=["LONG", "SHORT"],
    atr_stop_mult=5.0, rr_ratio=2.0,
    min_abs_score=8.0, short_min_abs_score=8.0, alert_min_score=8.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    symbol_whitelist=["BTC", "ETH"],
    notes="OOS(2026-12, 1h, 15bp): EMA50+K240/hh.45/ll.50 filter, hold-120h metric. BTC OOS +0.56R(n417) train+0.26; ETH OOS +0.82R(n454) train+0.75. Exit geometry ATR-based (unvalidated vs hold) -> TestNet forward-test only.",
)

# ── CONFIG_V14_0_3 — Price-Action Range-Ratio FILTER on EMA50 base · tighter exit ──
# Same OOS-validated SIGNAL as 14.0.2 (identical, because the 72h-hold and 120h-hold
# profiles share signal params; the difference lives in EXIT geometry). Registered as a
# separate enabled config purely to forward-test WHICH ATR exit captures the move live:
#  14.0.2 = wide 5xATR/RR2.0  (cruder, holds through noise)
#  14.0.3 = tight 3xATR/RR1.5 (faster, cuts losers sooner)
# Both pure OHLC, both enabled/forward-test only, no live bridge until resolved
# execution confirms 30+ trades / Wilson CI>0 on the winning exit shape.
CONFIG_V14_0_3 = ScoringConfig(
    version="14.0.3",
    description="Price-action range-ratio FILTER on EMA50 base, TIGHT exit (3xATR/RR1.5). OOS-signal same as 14.0.2. Forward-test (enabled, not active).",
    status="enabled",
    burgertype="ohlc", ohlc_strategy="rangeratio_filter", ohlc_tf_hours=1,
    ohlc_params={"ema": 50, "K": 240, "hh": 0.45, "ll": 0.50},
    allowed_directions=["LONG", "SHORT"],
    atr_stop_mult=3.0, rr_ratio=1.5,
    min_abs_score=8.0, short_min_abs_score=8.0, alert_min_score=8.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    symbol_whitelist=["BTC", "ETH"],
    notes="Exit-profile comparison twin of 14.0.2. Same signal; tight 3xATR/RR1.5 exit to A/B which ATR geometry works live. TestNet forward-test only; signal OOS-validated (BTC +0.56R/ETH +0.82R), exit NOT yet validated.",
)

# ── CONFIG_V15_0 — Multi-Timeframe Alignment ──
# Requires 1h, 4h, and 1d trends to all agree in direction.
# Catches only the strongest, most confirmed trends.
# Fewer signals but higher win rate.
CONFIG_V15_0 = ScoringConfig(
    version="15.0",
    description="Multi-TF Alignment: Requires 1h+4h+1d trend alignment. Fewer signals, stronger confirmation.",
    trend_weight=0.3,
    volume_relative_weight=0.3,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    require_multi_timeframe_alignment=True,
    rr_ratio=1.3,
    atr_stop_mult=3.0,
    min_abs_score=6.0,
    min_volume_relative=0.5,
    display_types_extra=[],
)

# ── CONFIG_V16_0 — Volatility Squeeze ──
# Enters when Bollinger Bands contract (squeeze) then expand.
# Based on precursor research: BB width expansion precedes 5%+ moves.
CONFIG_V16_0 = ScoringConfig(
    version="16.0",
    description="Volatility Squeeze: BB contraction → expansion. Catches explosive breakouts.",
    trend_weight=0.2,
    volume_relative_weight=0.3,
    signal_feed_weight=0.2,
    scanner_hit_weight=0.1,
    volume_divergence_weight=2.0,
    bb_squeeze_min=20.0,
    rr_ratio=1.3,
    atr_stop_mult=3.0,
    min_abs_score=6.0,
    min_atr_pct=0.2,
    display_types_extra=[],
    status="disabled",  # DISABLED Aug 2026: measured losing (WR 47%, PF 0.72)
)

# ── CONFIG_V17_0 — Liquidation Proximity ──
# Enters when price is near recent swing extremes (support/resistance).
# Plays the bounce from liquidation clusters.
CONFIG_V17_0 = ScoringConfig(
    version="17.0",
    description="Liquidation Proximity: Enters near recent swing extremes, plays the bounce.",
    trend_weight=0.2,
    volume_relative_weight=0.3,
    signal_feed_weight=0.2,
    scanner_hit_weight=0.1,
    onchain_netflow_weight=0.2,
    liquidation_proximity_weight=3.0,
    rr_ratio=1.2,
    atr_stop_mult=3.0,
    min_abs_score=6.0,
    min_atr_pct=0.15,
    display_types_extra=[],
)

# ── CONFIG_V18_0 — Mean Reversion ──
# Enters when RSI is extreme: RSI < 30 (oversold → LONG) or RSI > 70 (overbought → SHORT).
# Opposite of momentum trading. Expects price to revert to the mean.
CONFIG_V18_0 = ScoringConfig(
    version="18.0",
    description="Mean Reversion: RSI extremes. Oversold→LONG, Overbought→SHORT. Counters momentum.",
    trend_weight=0.1,
    volume_relative_weight=0.3,
    signal_feed_weight=0.1,
    scanner_hit_weight=0.0,
    mean_reversion_weight=5.0,
    rr_ratio=1.0,
    atr_stop_mult=3.0,
    min_abs_score=6.0,
    min_atr_pct=0.15,
    display_types_extra=[],
)

# ── CONFIG_V19_0 — BTC/ETH Ratio Arb ──
# Special: trades the BTC/ETH ratio, not individual symbols.
# Enters when the ratio deviates from its rolling mean by >1 std.
# LONG = ratio mean-reverts up (BTC outperforms) or event-driven.
CONFIG_V19_0 = ScoringConfig(
    version="19.0",
    description="BTC/ETH Ratio Arb: Trades the ratio when it deviates from rolling mean. Pairs strategy.",
    trend_weight=0.0,
    volume_relative_weight=0.0,
    signal_feed_weight=0.0,
    scanner_hit_weight=0.0,
    rr_ratio=1.3,
    atr_stop_mult=3.0,
    min_abs_score=5.0,
    display_types_extra=[],
)

# ── CONFIG_V20_0 — Time-of-Day Strategy ──
# Only enters trades during specific UTC hours when big moves historically occur.
# Precursor research showed clustering around certain hours.
CONFIG_V20_0 = ScoringConfig(
    version="20.0",
    description="Time-of-Day: Only enters during historically active hours. Filters by time.",
    trend_weight=0.3,
    volume_relative_weight=0.3,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    allowed_start_hour=0,
    allowed_end_hour=6,
    rr_ratio=1.3,
    atr_stop_mult=3.0,
    min_abs_score=5.0,
    display_types_extra=[],
)

# ── CONFIG_V22_0 — Liquidation Squeeze LONG (simple redesign 2026-09-19) ──
# SIMPLE: liquidation is the star, volume confirms, direction restricted LONG.
# Everything else stripped — no BB squeeze, no ATR expansion, no precursors,
# no regime gates, no trend. Target = REAL short-squeeze cascades (7–30% moves).
# Wide 4×ATR stop survives the whip to a far 6.0R target (captures the sizeable
# squeeze runs you've observed on BTC/ETH/BNB).
CONFIG_V22_0 = ScoringConfig(
    version="22.0",
    description="Liquidation Squeeze LONG (simple): short-squeeze cascade → LONG. Liquidation + volume only. Wide stop, high RR, majors-only. [DISABLED Nov 2026 — realized −$74 all-time, WR 43.8%, −$38 last-30d]",
    status="disabled",
    # Short squeeze (SHORT liqs dominate) drives price UP → enter LONG.
    # Hard-restrict LONG so long-squeeze readings never mint SHORTs here.
    allowed_directions=["LONG"],
    # Majors-only universe: dynamic weekly list (data/major_symbols.json).
    use_dynamic_majors=True,
    # ══ SIMPLE: liquidation is THE driver, volume confirms. Nothing else ══
    liquidation_weight=6.0,      # STAR — the squeeze IS the signal
    volume_relative_weight=2.0,  # panic volume confirms the cascade
    trend_weight=0.0,
    signal_feed_weight=0.0,
    scanner_hit_weight=0.0,
    onchain_netflow_weight=0.0,
    volume_divergence_weight=0.0,
    bb_squeeze_weight=0.0,
    bb_position_weight=0.0,
    atr_expansion_weight=0.0,
    chart_pattern_weight=0.0,
    # ══ Risk (backtest-validated 2026-09-24): TIGHT stop + RR 1.2 ══
    # Majors-only signal-replay (250 signals): stop 1.5×ATR + RR 1.2 is best
    # (EV +0.05, WR 48%); RR 1.5 +0.016, RR 3+ strongly negative (whipsaw).
    atr_stop_mult=1.5,
    rr_ratio=1.2,
    # Filters
    min_abs_score=5.0,
    min_atr_pct=0.0,             # no ATR gate — the squeeze event IS the entry
    min_volume_relative=0.5,
    require_non_trend_confirmation=False,
    market_regime_filter="OFF",
    alert_min_score=5.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
    symbol_whitelist=[],
    min_precursors=0,            # liquidation alone suffices — no extra gates
)

# ── CONFIG_V22_1 — Liquidation Squeeze SHORT (simple redesign 2026-09-19) ──
# SIMPLE mirror of 22.0 for the SHORT side: long-squeeze cascade (LONG liqs
# dominate) drives price DOWN → SHORT. Liquidation star + volume confirm only.
# Wide stop + high RR to ride a 7–30% squeeze.
CONFIG_V22_1 = ScoringConfig(
    version="22.1",
    description="Liquidation Squeeze SHORT (simple): long-squeeze cascade → SHORT. Liquidation + volume only. Wide stop, high RR, majors-only. [DISABLED Nov 2026 — realized −$57 all-time, WR 36.7%, high-volume bleeder]",
    status="disabled",
    # Long squeeze (LONG liqs dominate) drives price DOWN → enter SHORT.
    # Hard-restrict SHORT so short-squeeze readings never mint LONGs here.
    allowed_directions=["SHORT"],
    # Majors-only universe: dynamic weekly list (data/major_symbols.json).
    use_dynamic_majors=True,
    # ══ SIMPLE: liquidation is THE driver, volume confirms. Nothing else ══
    liquidation_weight=6.0,      # STAR — the squeeze IS the signal
    volume_relative_weight=2.0,  # panic volume confirms the cascade
    trend_weight=0.0,
    signal_feed_weight=0.0,
    scanner_hit_weight=0.0,
    onchain_netflow_weight=0.0,
    volume_divergence_weight=0.0,
    bb_squeeze_weight=0.0,
    bb_position_weight=0.0,
    atr_expansion_weight=0.0,
    chart_pattern_weight=0.0,
    # ══ Risk (backtest-validated 2026-09-19): TIGHT stop + RR 2.0 ══
    # Majors-only signal-replay: stop 1.5×ATR + RR 2.0 is best (EV +0.22);
    # wide stops / extreme RR are strongly negative.
    atr_stop_mult=1.5,
    rr_ratio=2.0,
    # Filters
    min_abs_score=5.0,
    short_min_abs_score=5.0,
    min_atr_pct=0.0,             # no ATR gate — the squeeze event IS the entry
    min_volume_relative=0.5,
    require_non_trend_confirmation=False,
    market_regime_filter="OFF",
    alert_min_score=5.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
    symbol_whitelist=[],
    min_precursors=0,            # liquidation alone suffices — no extra gates
)

# ── CONFIG_V22_2 — Liquidation Squeeze (aggressive variant, majors-only) ──
# Same simple liquidation-driven design as 22.0/22.1 but an even WIDER stop +
# higher RR, for A/B on the big-move thesis. Direction from imbalance (no hard
# restriction): lets BOTH squeeze directions through in one config to compare
# against the two restricted ones. NEW 2026-09-19 — for testnet comparison.
CONFIG_V22_2 = ScoringConfig(
    version="22.2",
    description="Liquidation Squeeze (aggressive): ANY direction, wider 6×ATR stop, rr 8.0, liquidation-driven. Majors-only, testnet A/B. [DISABLED — merged both-direction replaced by separate 22.0 LONG + 22.1 SHORT per Didier; both-direction design dilutes EV]",
    status="disabled",
    # Direction comes from the imbalance sign inside the event trigger; allow both.
    allowed_directions=["LONG", "SHORT"],
    use_dynamic_majors=True,
    # ══ SIMPLE: liquidation + volume ══
    liquidation_weight=6.0,
    volume_relative_weight=2.0,
    trend_weight=0.0,
    signal_feed_weight=0.0,
    scanner_hit_weight=0.0,
    onchain_netflow_weight=0.0,
    volume_divergence_weight=0.0,
    bb_squeeze_weight=0.0,
    bb_position_weight=0.0,
    atr_expansion_weight=0.0,
    chart_pattern_weight=0.0,
    # ══ Risk: widest stop, highest RR ══
    atr_stop_mult=6.0,           # ~3.4–5.6% on majors — maximal whip survivorship
    rr_ratio=8.0,                # target ≈ 27–45% — the tail-ride thesis
    min_abs_score=5.0,
    short_min_abs_score=5.0,
    min_atr_pct=0.0,
    min_volume_relative=0.5,
    require_non_trend_confirmation=False,
    market_regime_filter="OFF",
    alert_min_score=5.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
    symbol_whitelist=[],
    min_precursors=0,
)

# Quality Gate configs - NEW in v7.0
CONFIG_V7_0 = ScoringConfig(
    version="7.0",
    description="Filtered_Quality_Gate [DISABLED — only 17 signals, 50% WR, replaced by better configs]",
    status="disabled",
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    # Quality filters - NEW in v7.0
    min_abs_score=5.0,           # Increased from 3.0 - require stronger signal
    min_trend_abs_score=5,                 # Require at least moderate trend strength (5/10)
    require_non_trend_confirmation=True,   # Already True in v6.x but explicit
    min_volume_relative=0.5,     # Require at least 0.5x average volume
    min_adx=20,                  # Require ADX >= 20 for trend strength
    # RSI range for momentum - avoid extreme overbought/oversold
    min_rsi=30,
    max_rsi=70,
    # Volatility filter — reject low-vol setups to avoid FLAT resolutions
    min_atr_pct=0.3,
    # Regime-aware direction bias — SHORT favored in bear, LONG favored in bull
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
    # Alert thresholds
    alert_min_score=7.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    # Coin type filters (defaults)
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

CONFIG_V7_2 = ScoringConfig(
    version="7.2",
    status="disabled",  # DISABLED Sep 2026 (Didier): WR 46.2% < 50%
    description="V7.0_Filtered_Quality_Gate + Volume Divergence Early Entry: Adds volume-price divergence detection as a leading indicator. Adds smart-money index and low-float squeeze detection.",
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    # Extended scoring signals (0.0 = disabled)
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    # Risk management (target/stop computation)
    atr_stop_mult=4.0,
    rr_ratio=2.5,
    # Quality filters - NEW in v7.0
    min_abs_score=5.0,
    min_trend_abs_score=5,
    require_non_trend_confirmation=True,
    min_volume_relative=0.5,
    min_adx=20,
    # RSI range for momentum - avoid extreme overbought/oversold
    min_rsi=30,
    max_rsi=70,
    # Volatility filter — reject low-vol setups to avoid FLAT resolutions
    min_atr_pct=0.3,
    # Regime-aware direction bias — SHORT favored in bear, LONG favored in bull
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
    # Alert thresholds
    alert_min_score=7.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    # Coin type filters (defaults)
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

CONFIG_V7_3 = ScoringConfig(
    version="7.3",
    status="disabled",  # DISABLED Sep 2026 (Didier): WR 33.3% < 50%
    description="Wide Stop, Wide Target: Higher ATR stop multiplier (2.0) and RR (2.5) for more room in volatile moves",
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    # Extended scoring signals (0.0 = disabled)
    volume_divergence_weight=0.0,
    smart_money_index_weight=0.0,
    low_float_squeeze_weight=0.0,
    # Risk management (target/stop computation) - WIDER STOP/TARGET
    atr_stop_mult=4.0,
    rr_ratio=2.5,
    # Quality filters - NEW in v7.0
    min_abs_score=5.0,
    min_trend_abs_score=5,
    require_non_trend_confirmation=True,
    min_volume_relative=0.5,
    min_adx=20,
    # RSI range for momentum - avoid extreme overbought/oversold
    min_rsi=30,
    max_rsi=70,
    # Volatility filter — reject low-vol setups to avoid FLAT resolutions
    min_atr_pct=0.3,
    # Regime-aware direction bias — SHORT favored in bear, LONG favored in bull
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
    # Alert thresholds
    alert_min_score=7.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    # Coin type filters (defaults)
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

CONFIG_V7_4 = ScoringConfig(
    version="7.4",
    status="disabled",  # DISABLED Sep 2026 (Didier): WR 46.7% < 50%
    description="Wide Stop, Tight Target: Higher ATR stop multiplier (2.0) but tighter RR (1.5) for higher win rate, lower reward",
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    # Extended scoring signals (0.0 = disabled)
    volume_divergence_weight=0.0,
    smart_money_index_weight=0.0,
    low_float_squeeze_weight=0.0,
    # Risk management (target/stop computation) - WIDE STOP, TIGHT TARGET
    atr_stop_mult=4.0,
    rr_ratio=2.5,
    # Quality filters - NEW in v7.0
    min_abs_score=5.0,
    min_trend_abs_score=5,
    require_non_trend_confirmation=True,
    min_volume_relative=0.5,
    min_adx=20,
    # RSI range for momentum - avoid extreme overbought/oversold
    min_rsi=30,
    max_rsi=70,
    # Volatility filter — reject low-vol setups to avoid FLAT resolutions
    min_atr_pct=0.3,
    # Regime-aware direction bias — SHORT favored in bear, LONG favored in bull
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
    # Alert thresholds
    alert_min_score=7.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    # Coin type filters (defaults)
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
)

CONFIG_V8_0 = ScoringConfig(
    version="8.0",
    description="Funding Rate Mean-Reversion: Uses extreme funding rates as primary entry signal. Requires |funding| > 0.006 + rising momentum + OI confirmation. Tighter stops and faster exits.",
    # Core weights — reduced reliance on altFINS, funding is primary
    trend_weight=0.3,
    volume_relative_weight=0.2,
    signal_feed_weight=0.2,
    scanner_hit_weight=0.1,
    onchain_netflow_weight=0.1,
    # Extended scoring signals (0.0 = disabled)
    volume_divergence_weight=0.0,
    smart_money_index_weight=0.0,
    low_float_squeeze_weight=0.0,
    # Funding Rate Mean-Reversion — PRIMARY signal source
    funding_rate_weight=5.0,
    funding_momentum_weight=5.0,  # Increased from 3.0 per paper: momentum explains 50%+ of gap
    oi_change_weight=2.0,
    min_abs_funding_rate=0.0005,  # 0.05% — catches current market max (INJ -0.055%). Original 0.6% (0.006) was 10x too high for current vol
    min_funding_momentum=0.0,
    max_oi_change=0.02,
    # Funding interval & pre-funding dip (added Jun 2026)
    funding_interval_weight=2.0,
    pre_funding_dip_weight=3.0,
    interval_switch_weight=5.0,
    # Risk management — tighter, faster for funding-driven moves
    atr_stop_mult=3.0,
    rr_ratio=1.5,
    # Quality filters — lighter, funding rate is the confirmation
    min_abs_score=5.0,
    min_trend_abs_score=3,
    require_non_trend_confirmation=False,
    min_volume_relative=0.0,
    min_adx=0,
    # RSI range — no filter (funding works in all regimes)
    min_rsi=0,
    max_rsi=0,
    # Volatility filter — no ATR filter (funding can work in low vol)
    min_atr_pct=0.0,
    # Regime-aware direction bias
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
    # Alert thresholds
    alert_min_score=7.0,
    alert_require_multi_source=False,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    # Metadata
    display_types_extra=[],
    status="disabled",  # DISABLED Aug 2026: measured losing (WR 44%, PF 0.58)
)

# ── CONFIG_V9_0 — Volume Imbalance (Paper 2: Interpretable Hypothesis-Driven Trading) ──
# Volume Imbalance is the PRIMARY signal: buying vs selling pressure proxy.
# Configs with imbalance > 0.3 (buying) get LONG bonus, < -0.3 (selling) get SHORT bonus.
# Lighter trend/gate filters — imbalance IS the confirmation.
CONFIG_V9_0 = ScoringConfig(
    version="9.0",
    description="Volume Imbalance: Uses buy vs sell pressure as primary signal. Requires vol imbalance > 0.3 (LONG) or < -0.3 (SHORT) + ATR > 0.3% for volatility.",
    # Core weights — moderate, imbalance is primary
    trend_weight=0.3,
    volume_relative_weight=0.2,
    signal_feed_weight=0.2,
    scanner_hit_weight=0.1,
    onchain_netflow_weight=0.1,
    # Extended scoring signals
    volume_divergence_weight=0.0,
    smart_money_index_weight=0.0,
    low_float_squeeze_weight=0.0,
    # Volume Imbalance — PRIMARY signal source (Paper 2)
    volume_imbalance_weight=5.0,
    # Risk management
    atr_stop_mult=3.0,
    rr_ratio=1.2,
    # Quality filters — moderate
    min_abs_score=5.0,
    min_trend_abs_score=3,
    require_non_trend_confirmation=False,
    min_volume_relative=0.0,
    min_adx=0,
    # RSI range — no filter (imbalance works in all regimes)
    min_rsi=0,
    max_rsi=0,
    # Volatility filter — paper says micro-structure signals need volatility
    min_atr_pct=0.3,
    # Regime-aware direction bias
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
    # Alert thresholds
    alert_min_score=7.0,
    alert_require_multi_source=False,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
)

# Active config — change via CLI: python -m src.cli.main edge activate-config --version v1.1
# All signals logged will carry this version in the config_version column.

# ── CONFIG_V7_5 — Auto-generated 2026-07-01 19:47 ──
CONFIG_V7_5 = ScoringConfig(
    version="7.5",
    description="LLM-quality-gate: Relaxed filters from V7.0 for broader coverage, volume divergence confirmation. 47.6% WR (profitable at 1.54 R:R).",
    status="disabled",  # DISABLED Sep 2026 (Didier): WR 45.0% < 50%
    min_abs_score=6.5,
    min_adx=18,
    min_rsi=25,
    max_rsi=75,
    min_atr_pct=0.2,
    atr_stop_mult=4.0,
    rr_ratio=2.5,
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.35,
    scanner_hit_weight=0.2,
    onchain_netflow_weight=0.1,
    # Extended scoring
    volume_divergence_weight=3.5,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    # Regime bias
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
    # Alert thresholds
    alert_min_score=7.0,
    alert_require_multi_source=True,
    # Filters
    min_market_cap_usd=0.0,
    max_market_cap_usd=0.0,
    coin_type_filter=["ANY"],
    exclude_coin_types=[],
    display_types_extra=[],
)



# ── CONFIG_V7_6 — Auto-generated 2026-07-08 19:08 ──
CONFIG_V7_6 = ScoringConfig(
    version="7.6",
    description="LLM-evolved: Further relaxed filters with multi-factor weights. 42.3% WR (profitable at 1.55 R:R).",
    status="disabled",  # DISABLED Sep 2026 (Didier): WR 42.2% < 50%
    min_abs_score=6.5,
    min_adx=18,
    min_rsi=28,
    max_rsi=72,
    min_atr_pct=0.2,
    atr_stop_mult=4.0,
    rr_ratio=2.5,
    trend_weight=0.35,
    volume_relative_weight=0.25,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V7_7 — Auto-generated 2026-07-12 14:00 ──
CONFIG_V7_7 = ScoringConfig(
    version="7.7",
    description="LLM-evolved: relaxed ADX/ATR/RSI filters [DISABLED — 20.0% WR, losing money]",
    status="disabled",
    min_abs_score=6.5,
    min_adx=18,
    min_rsi=25,
    max_rsi=75,
    min_atr_pct=0.25,
    atr_stop_mult=3.0,
    rr_ratio=2.0,
    trend_weight=0.35,
    volume_relative_weight=0.25,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V7_8 — Auto-generated 2026-07-19 14:00 ──
CONFIG_V7_8 = ScoringConfig(
    version="7.8",
    status="disabled",  # DISABLED Sep 2026 (Didier): WR 45.0% < 50%
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=6.5,
    min_adx=22,
    min_rsi=30,
    max_rsi=70,
    min_atr_pct=0.3,
    atr_stop_mult=4.0,
    rr_ratio=2.5,
    trend_weight=0.45,
    volume_relative_weight=0.2,
    signal_feed_weight=0.25,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V3_3 — Auto-generated 2026-07-26 14:00 ──
CONFIG_V3_3 = ScoringConfig(
    version="3.3",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=7.5,
    min_adx=23,
    min_rsi=32,
    max_rsi=68,
    min_atr_pct=0.35,
    atr_stop_mult=3.0,
    rr_ratio=2.0,
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.5,
    smart_money_index_weight=2.5,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=2.5,
    regime_dir_bear_long_penalty=2.5,
    regime_dir_bull_long_bonus=2.5,
    regime_dir_bull_short_penalty=2.5,
)



# ── CONFIG_V3_4 — Auto-generated 2026-08-02 14:00 ──
CONFIG_V3_4 = ScoringConfig(
    version="3.4",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=8.0,
    min_adx=25,
    min_rsi=35,
    max_rsi=65,
    min_atr_pct=0.5,
    atr_stop_mult=3.0,
    rr_ratio=2.0,
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=4.0,
    smart_money_index_weight=3.0,
    low_float_squeeze_weight=2.5,
    regime_dir_bear_short_bonus=3.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=3.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V3_5 — Auto-generated 2026-08-09 14:02 ──
CONFIG_V3_5 = ScoringConfig(
    version="3.5",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=8.0,
    min_adx=25,
    min_rsi=25,
    max_rsi=65,
    min_atr_pct=0.4,
    atr_stop_mult=2.0,
    rr_ratio=2.0,
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.2,
    onchain_netflow_weight=0.2,
    volume_divergence_weight=4.0,
    smart_money_index_weight=3.0,
    low_float_squeeze_weight=2.0,
    regime_dir_bear_short_bonus=3.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=3.0,
    regime_dir_bull_short_penalty=2.0,
)

# ── CONFIG_V3_6 — Bridge-Active: first V3.x that actually sends signals ──
# V3.0-3.5 all had 0 sent signals (buried in bridge priority).
# V3.6 uses the best of V3.3-3.5 (volume divergence, regime bias) but
# with a lower threshold and added to the bridge priority.
# Key changes from V3.5:
#   - Lower min_abs_score (7.0 → 5.0) to actually get signals through
#   - Lower min_adx (25 → 18) — soft filter, not hard gate
#   - Added to bridge priority at threshold 7.0
CONFIG_V3_6 = ScoringConfig(
    version="3.6",
    description="Bridge-Active ADX: [DISABLED — 0% WR last week, EV=-4.79%]",
    status="disabled",
    min_abs_score=5.0,
    min_adx=18,
    min_rsi=25,
    max_rsi=65,
    min_atr_pct=0.3,
    atr_stop_mult=3.0,
    rr_ratio=1.5,
    volume_relative_weight=1.0,
    signal_feed_weight=0.2,
    onchain_netflow_weight=0.2,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.0,
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V1_6 — Auto-generated 2026-08-16 14:00 ──
CONFIG_V1_6 = ScoringConfig(
    version="1.6",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=8.0,
    min_adx=25,
    min_rsi=35,
    max_rsi=65,
    min_atr_pct=0.5,
    atr_stop_mult=1.5,
    rr_ratio=2.0,
    trend_weight=0.5,
    volume_relative_weight=0.2,
    signal_feed_weight=0.2,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=4.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=3.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=3.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V1_7 — Auto-generated 2026-08-23 14:01 ──
CONFIG_V1_7 = ScoringConfig(
    version="1.7",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=7.5,
    min_adx=25,
    min_rsi=32,
    max_rsi=68,
    min_atr_pct=0.3,
    atr_stop_mult=1.5,
    rr_ratio=2.0,
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V1_8 — Auto-generated 2026-08-30 16:01 ──
CONFIG_V1_8 = ScoringConfig(
    version="1.8",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=8.0,
    min_adx=25,
    min_rsi=35,
    max_rsi=65,
    min_atr_pct=0.5,
    atr_stop_mult=1.5,
    rr_ratio=2.0,
    trend_weight=0.5,
    volume_relative_weight=0.1,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V1_9 — Auto-generated 2026-09-06 16:00 ──
CONFIG_V1_9 = ScoringConfig(
    version="1.9",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=8.0,
    min_adx=25,
    min_rsi=25,
    max_rsi=65,
    min_atr_pct=0.5,
    atr_stop_mult=2.0,
    rr_ratio=2.0,
    trend_weight=0.5,
    volume_relative_weight=0.2,
    signal_feed_weight=0.2,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=4.0,
    smart_money_index_weight=3.0,
    low_float_squeeze_weight=2.0,
    regime_dir_bear_short_bonus=3.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=3.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V1_10 — Auto-generated 2026-09-13 16:00 ──
CONFIG_V1_10 = ScoringConfig(
    version="1.10",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=8.0,
    min_adx=25,
    min_rsi=25,
    max_rsi=65,
    min_atr_pct=0.5,
    atr_stop_mult=1.5,
    rr_ratio=2.0,
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V1_11 — Auto-generated 2026-09-20 16:00 ──
CONFIG_V1_11 = ScoringConfig(
    version="1.11",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=8.0,
    min_adx=25,
    min_rsi=25,
    max_rsi=75,
    min_atr_pct=0.5,
    atr_stop_mult=2.0,
    rr_ratio=2.0,
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V1_12 — Auto-generated 2026-09-27 16:00 ──
CONFIG_V1_12 = ScoringConfig(
    version="1.12",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=7.5,
    min_adx=25,
    min_rsi=35,
    max_rsi=65,
    min_atr_pct=0.5,
    atr_stop_mult=1.5,
    rr_ratio=2.5,
    trend_weight=0.35,
    volume_relative_weight=0.15,
    signal_feed_weight=0.35,
    onchain_netflow_weight=0.15,
    volume_divergence_weight=4.0,
    smart_money_index_weight=3.0,
    low_float_squeeze_weight=2.0,
    regime_dir_bear_short_bonus=3.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=3.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V1_13 — Auto-generated 2026-10-04 16:00 ──
CONFIG_V1_13 = ScoringConfig(
    version="1.13",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=8.0,
    min_adx=25,
    min_rsi=35,
    max_rsi=65,
    min_atr_pct=0.5,
    atr_stop_mult=1.5,
    rr_ratio=2.0,
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=2.0,
    regime_dir_bear_short_bonus=2.5,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.5,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V1_14 — Auto-generated 2026-10-11 16:00 ──
CONFIG_V1_14 = ScoringConfig(
    version="1.14",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=7.5,
    min_adx=25,
    min_rsi=35,
    max_rsi=65,
    min_atr_pct=0.4,
    atr_stop_mult=1.5,
    rr_ratio=2.0,
    trend_weight=0.4,
    volume_relative_weight=0.1,
    signal_feed_weight=0.4,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=2.5,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.5,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V1_15 — Auto-generated 2026-10-18 16:01 ──
CONFIG_V1_15 = ScoringConfig(
    version="1.15",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=8.0,
    min_adx=25,
    min_rsi=35,
    max_rsi=65,
    min_atr_pct=0.4,
    atr_stop_mult=1.5,
    rr_ratio=2.0,
    trend_weight=0.45,
    volume_relative_weight=0.2,
    signal_feed_weight=0.25,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.5,
    smart_money_index_weight=2.5,
    low_float_squeeze_weight=2.0,
    regime_dir_bear_short_bonus=3.0,
    regime_dir_bear_long_penalty=2.5,
    regime_dir_bull_long_bonus=3.0,
    regime_dir_bull_short_penalty=2.5,
)



# ── CONFIG_V1_16 — Auto-generated 2026-10-25 15:00 ──
CONFIG_V1_16 = ScoringConfig(
    version="1.16",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=8.0,
    min_adx=25,
    min_rsi=35,
    max_rsi=65,
    min_atr_pct=0.5,
    atr_stop_mult=1.5,
    rr_ratio=2.0,
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=3.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=3.0,
    regime_dir_bull_short_penalty=2.0,
)

# ── CONFIG_V14_0_1_2 — auto-evolved precursor (re-eval 2026-11-02) ──
# Auto-generated by v14_evolve.py from OOS-validated precursors. DISABLED candidate.
# Validated on clean net-move events; based-on features: ATR %. | ENGINE-GAP features: ATR %
CONFIG_V14_0_1_2 = ScoringConfig(
    version="14.0.1.2",
    description="auto-evolved precursor LONG·ETH (re-eval 2026-11-02). DISABLED candidate.",
    status="disabled",
    allowed_directions=['LONG'],
    symbol_whitelist=["ETHUSDT"],
)

# ── CONFIG_V23_0 — MA-Cross Swing (12h) — OOS-validated 2026-11-05 ──
# OHLC-native (burgertype=ohlc): EMA 10/50 cross on resampled 12h, long+short.
# OOS: +0.24R, WR ~60%, n107, avg win +6.19% / avg loss -4.48%. Tier: ENABLED.
CONFIG_V23_0 = ScoringConfig(
    version="23.0",
    description="MA-Cross Swing (12h): EMA10/50 cross, resampled 12h OHLC, 1.5xATR stop/RR1.5. OOS +0.24R WR60% n107. [DISABLED — superseded by V25.0/V25.1 direction split]",
    status="disabled",
    burgertype="ohlc",
    ohlc_strategy="ma_cross",
    ohlc_tf_hours=12,
    ohlc_params={"fast": 10, "slow": 50},
    allowed_directions=["LONG", "SHORT"],
    atr_stop_mult=1.5,
    rr_ratio=1.5,
    min_abs_score=8.0,
    short_min_abs_score=8.0,
    alert_min_score=8.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    symbol_whitelist=["BTC", "ETH", "BNB"],
    notes="OOS-validated 2026-11-05 (STRATEGY_OPTIMIZATION.md §13). Forward-test target.",
)

# ── CONFIG_V23_1 — Mean-Reversion (1h) — OOS-validated 2026-11-05 ──
# OHLC-native RSI 30/70 mean-reversion on 1h, 1.5xATR stop / RR 1.5.
# OOS: +0.24R, WR ~55%, n111, avg win +1.88% / avg loss -1.38%. Tier: ENABLED.
CONFIG_V23_1 = ScoringConfig(
    version="23.1",
    description="Mean-Reversion (1h): RSI14 30/70 over EMA50, 1h OHLC, 1.5xATR stop/RR1.5. OOS +0.24R WR55% n111. [DISABLED — superseded by V25.2/V25.3 direction split]",
    status="disabled",
    burgertype="ohlc",
    ohlc_strategy="meanrev",
    ohlc_tf_hours=1,
    ohlc_params={"rsi": 14, "oversold": 30, "overbought": 70},
    allowed_directions=["LONG", "SHORT"],
    atr_stop_mult=1.5,
    rr_ratio=1.5,
    min_abs_score=8.0,
    short_min_abs_score=8.0,
    alert_min_score=8.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    symbol_whitelist=["BTC", "ETH", "BNB"],
    notes="OOS-validated 2026-11-05 (STRATEGY_OPTIMIZATION.md §13). Forward-test target.",
)

# ── V23.x / V24.x — REGISTERED but DISABLED candidates ──
# Same OOS-validated params; disabled pending forward-validation of V23.0/23.1.
CONFIG_V23_2 = ScoringConfig(
    version="23.2",
    description="MA-Cross (6h): EMA20/100, 1.5xATR/RR1.0. OOS +0.11R WR56% n129. CANDIDATE (disabled).",
    status="disabled",
    burgertype="ohlc", ohlc_strategy="ma_cross", ohlc_tf_hours=6,
    ohlc_params={"fast": 20, "slow": 100},
    atr_stop_mult=1.5, rr_ratio=1.0,
    symbol_whitelist=["BTC", "ETH", "BNB"],
)
CONFIG_V24_0 = ScoringConfig(
    version="24.0",
    description="Momentum (1h): ROC5 thr1.5 vol1.2, 5xATR/RR2.0. OOS +0.23R WR41% n205. CANDIDATE (disabled).",
    status="disabled",
    burgertype="ohlc", ohlc_strategy="momentum", ohlc_tf_hours=1,
    ohlc_params={"roc": 5, "thr": 1.5, "vol": 1.2},
    atr_stop_mult=5.0, rr_ratio=2.0,
    symbol_whitelist=["BTC", "ETH", "BNB"],
)
CONFIG_V24_1 = ScoringConfig(
    version="24.1",
    description="Momentum (2h): ROC8 thr1.0 vol1.2, 5xATR/RR2.0. OOS +0.16R WR39% n90. CANDIDATE (disabled).",
    status="disabled",
    burgertype="ohlc", ohlc_strategy="momentum", ohlc_tf_hours=2,
    ohlc_params={"roc": 8, "thr": 1.0, "vol": 1.2},
    atr_stop_mult=5.0, rr_ratio=2.0,
    symbol_whitelist=["BTC", "ETH", "BNB"],
)
CONFIG_V24_2 = ScoringConfig(
    version="24.2",
    description="Breakout (1h): Donchian20, 5xATR/RR2.0. OOS +0.08R WR36% n255. CANDIDATE (disabled).",
    status="disabled",
    burgertype="ohlc", ohlc_strategy="breakout", ohlc_tf_hours=1,
    ohlc_params={"chan": 20, "vol": 0.0},
    atr_stop_mult=5.0, rr_ratio=2.0,
    symbol_whitelist=["BTC", "ETH", "BNB"],
)
CONFIG_V24_3 = ScoringConfig(
    version="24.3",
    description="Range-Ratio (1h): K60 hh0.45 ll0.50 precursor, 5xATR/RR2.0. OOS +0.15R WR39% n99. CANDIDATE (disabled).",
    status="disabled",
    burgertype="ohlc", ohlc_strategy="rangeratio", ohlc_tf_hours=1,
    ohlc_params={"K": 60, "hh": 0.45, "ll": 0.50},
    atr_stop_mult=5.0, rr_ratio=2.0,
    symbol_whitelist=["BTC", "ETH", "BNB"],
)

# ── V25 family — DIRECTION-SPECIFIC OHLC (tuned 2026-11-05, Didier-approved) ──
# Each carries ONE direction with its own tuned signal + exit geometry. The
# original both-direction V23.0/V23.1 are disabled (never deleted) because a
# single compromise set of params can't serve both sides; per-direction tuning
# roughly doubled aggregate OOS EV. Tuned on train-60, OOS-validated on 40%.
# All ready to forward-test on TestNet; nothing proven until 100+ live trades.
CONFIG_V25_0 = ScoringConfig(
    version="25.0",
    description="MA-Cross LONG (12h): EMA5/50, 2xATR/RR1.5, LONG-only. OOS EV +0.349R (n76). [ENABLED — forward-test]",
    status="enabled",
    burgertype="ohlc", ohlc_strategy="ma_cross", ohlc_tf_hours=12,
    ohlc_params={"fast": 5, "slow": 50},
    allowed_directions=["LONG"],
    atr_stop_mult=2.0, rr_ratio=1.5,
    min_abs_score=8.0, short_min_abs_score=8.0, alert_min_score=8.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    symbol_whitelist=["BTC", "ETH", "BNB"],
    notes="Tuned 2026-11-05 (results/_v23_tune.json). OOS +0.349R / n76. Forward-test target.",
)
CONFIG_V25_1 = ScoringConfig(
    version="25.1",
    description="MA-Cross SHORT (12h): EMA10/150, 3xATR/RR2.0, SHORT-only. OOS EV +0.385R (n26). [ENABLED — forward-test]",
    status="enabled",
    burgertype="ohlc", ohlc_strategy="ma_cross", ohlc_tf_hours=12,
    ohlc_params={"fast": 10, "slow": 150},
    allowed_directions=["SHORT"],
    atr_stop_mult=3.0, rr_ratio=2.0,
    min_abs_score=8.0, short_min_abs_score=8.0, alert_min_score=8.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    symbol_whitelist=["BTC", "ETH", "BNB"],
    notes="Tuned 2026-11-05. OOS +0.385R / n26 (thinnest — promising, unproven). Forward-test target.",
)
CONFIG_V25_2 = ScoringConfig(
    version="25.2",
    description="Mean-Reversion LONG (1h): RSI14 30/70, 3xATR/RR2.0, LONG-only. OOS EV +0.286R (n63). [ENABLED — forward-test]",
    status="enabled",
    burgertype="ohlc", ohlc_strategy="meanrev", ohlc_tf_hours=1,
    ohlc_params={"rsi": 14, "oversold": 30, "overbought": 70},
    allowed_directions=["LONG"],
    atr_stop_mult=3.0, rr_ratio=2.0,
    min_abs_score=8.0, short_min_abs_score=8.0, alert_min_score=8.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    symbol_whitelist=["BTC", "ETH", "BNB"],
    notes="Tuned 2026-11-05 (results/_exit_tune.json). Wide-stop re-tune: 1.0xATR was cutting inside noise (flat +0.01%); 3xATR/RR2.0 OOS +0.286R / n63. Forward-test target.",
)
CONFIG_V25_3 = ScoringConfig(
    version="25.3",
    description="Mean-Reversion SHORT (1h): RSI14 30/70, 1.5xATR/RR1.5, SHORT-only. OOS EV +0.479R (n49). [ENABLED — forward-test]",
    status="enabled",
    burgertype="ohlc", ohlc_strategy="meanrev", ohlc_tf_hours=1,
    ohlc_params={"rsi": 14, "oversold": 30, "overbought": 70},
    allowed_directions=["SHORT"],
    atr_stop_mult=1.5, rr_ratio=1.5,
    min_abs_score=8.0, short_min_abs_score=8.0, alert_min_score=8.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    symbol_whitelist=["BTC", "ETH", "BNB"],
    notes="Tuned 2026-11-05. OOS +0.479R / n49 — strongest single edge. Forward-test target.",
)
CONFIG_V25_4 = ScoringConfig(
    version="25.4",
    description="Momentum LONG (2h): ROC8 thr1.0 vol1.2, 5xATR/RR2.5, LONG-only. OOS EV +0.426R (n88). [ENABLED — forward-test]",
    status="enabled",
    burgertype="ohlc", ohlc_strategy="momentum", ohlc_tf_hours=2,
    ohlc_params={"roc": 8, "thr": 1.0, "vol": 1.2},
    allowed_directions=["LONG"],
    atr_stop_mult=5.0, rr_ratio=2.5,
    min_abs_score=8.0, short_min_abs_score=8.0, alert_min_score=8.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    symbol_whitelist=["BTC", "ETH", "BNB"],
    notes="Tuned 2026-11-05. OOS +0.426R / n88 (SHORT dead — NOT enabled). Forward-test target.",
)

# ── V26 family (2026-11-28): high-frequency OHLC volume engines ─────────────
# Tuned on train-60 / OOS-validated on 40% (strategy_search pass-2) + a finer
# exit sweep (scripts/exit_sweep_v26.py). Robust plateau cells chosen (OOS high
# AND train≈OOS), NOT the OOS spike (multiple-comparison overfit). All LONG-only
# as validated; shorts were thinner. Wide ATR stops (4–5x) are where the edge
# lives — narrow stops get chopped to ~0 by noise + 15bp cost. Score floor 8.0
# keeps quality-over-quantity. Nothing proven until 100+ live TestNet trades.
CONFIG_V26_0 = ScoringConfig(
    version="26.0",
    description="Momentum FAST LONG (1h): ROC5 thr1.5 vol1.2, 5xATR/RR2.5. OOS EV +0.199R (n163). [ENABLED — forward-test]",
    status="enabled",
    burgertype="ohlc", ohlc_strategy="momentum", ohlc_tf_hours=1,
    ohlc_params={"roc": 5, "thr": 1.5, "vol": 1.2},
    allowed_directions=["LONG"],
    atr_stop_mult=5.0, rr_ratio=2.5,
    min_abs_score=8.0, short_min_abs_score=8.0, alert_min_score=8.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    symbol_whitelist=["BTC", "ETH", "BNB"],
    notes="Tuned 2026-11-28 (strategy_search pass-2 + exit_sweep_v26). Robust plateau SL5x/RR2.5 OOS +0.199 n163, train +0.200 (consistent). Volume engine. Forward-test target.",
)
CONFIG_V26_1 = ScoringConfig(
    version="26.1",
    description="Breakout LONG (2h): Donchian50 vol1.5, 5xATR/RR2.0. OOS EV +0.243R (n144). [ENABLED — forward-test]",
    status="enabled",
    burgertype="ohlc", ohlc_strategy="breakout", ohlc_tf_hours=2,
    ohlc_params={"chan": 50, "vol": 1.5},
    allowed_directions=["LONG"],
    atr_stop_mult=5.0, rr_ratio=2.0,
    min_abs_score=8.0, short_min_abs_score=8.0, alert_min_score=8.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    symbol_whitelist=["BTC", "ETH", "BNB"],
    notes="Tuned 2026-11-28. Robust plateau SL5x/RR2.0 OOS +0.243 n144, train +0.225 (consistent). Highest EV 2h. Forward-test target.",
)
CONFIG_V26_2 = ScoringConfig(
    version="26.2",
    description="Breakout LONG (4h): Donchian30 vol0, 4xATR/RR2.5. OOS EV +0.289R (n102). [ENABLED — forward-test]",
    status="enabled",
    burgertype="ohlc", ohlc_strategy="breakout", ohlc_tf_hours=4,
    ohlc_params={"chan": 30, "vol": 0.0},
    allowed_directions=["LONG"],
    atr_stop_mult=4.0, rr_ratio=2.5,
    min_abs_score=8.0, short_min_abs_score=8.0, alert_min_score=8.0,
    alert_require_multi_source=False,
    coin_type_filter=["ANY"],
    symbol_whitelist=["BTC", "ETH", "BNB"],
    notes="Tuned 2026-11-28. Robust plateau SL4x/RR2.5 OOS +0.289 n102, train +0.228 (consistent). Medium-frequency complement. Forward-test target.",
)



# ── CONFIG_V1_17 — Auto-generated 2026-11-08 15:05 ──
CONFIG_V1_17 = ScoringConfig(
    version="1.17",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=7.5,
    min_adx=25,
    min_rsi=30,
    max_rsi=70,
    min_atr_pct=0.3,
    atr_stop_mult=1.5,
    rr_ratio=2.0,
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=2.5,
    regime_dir_bear_long_penalty=2.5,
    regime_dir_bull_long_bonus=2.5,
    regime_dir_bull_short_penalty=2.5,
)



# ── CONFIG_V1_18 — Auto-generated 2026-11-15 15:00 ──
CONFIG_V1_18 = ScoringConfig(
    version="1.18",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=7.5,
    min_adx=25,
    min_rsi=30,
    max_rsi=70,
    min_atr_pct=0.3,
    atr_stop_mult=1.5,
    rr_ratio=2.0,
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=2.0,
    regime_dir_bear_long_penalty=2.0,
    regime_dir_bull_long_bonus=2.0,
    regime_dir_bull_short_penalty=2.0,
)



# ── CONFIG_V1_19 — Auto-generated 2026-11-22 15:00 ──
CONFIG_V1_19 = ScoringConfig(
    version="1.19",
    description="LLM-evolved: win-rate optimized config, tightened filters for higher quality",
    min_abs_score=7.5,
    min_adx=25,
    min_rsi=30,
    max_rsi=70,
    min_atr_pct=0.35,
    atr_stop_mult=1.5,
    rr_ratio=2.0,
    trend_weight=0.4,
    volume_relative_weight=0.2,
    signal_feed_weight=0.3,
    onchain_netflow_weight=0.1,
    volume_divergence_weight=3.0,
    smart_money_index_weight=2.0,
    low_float_squeeze_weight=1.5,
    regime_dir_bear_short_bonus=2.5,
    regime_dir_bear_long_penalty=2.5,
    regime_dir_bull_long_bonus=2.5,
    regime_dir_bull_short_penalty=2.5,
)



ACTIVE_CONFIG = CONFIG_V1_4

ALL_CONFIGS: dict[str, ScoringConfig] = {
    c.version: c for c in [
        # Baseline variants
        CONFIG_V1_0, CONFIG_V1_1, CONFIG_V1_2, CONFIG_V1_3, CONFIG_V1_4, CONFIG_V1_5, CONFIG_V10_0, CONFIG_V10_1, CONFIG_V11_0, CONFIG_V12_0, CONFIG_V13_0, CONFIG_V14_0, CONFIG_V14_1, CONFIG_V14_0_0, CONFIG_V14_0_1, CONFIG_V14_1_0, CONFIG_V14_1_1, CONFIG_V14_0_1_1, CONFIG_V14_0_0_1, CONFIG_V14_0_2, CONFIG_V14_0_3, CONFIG_V15_0, CONFIG_V16_0, CONFIG_V17_0, CONFIG_V18_0, CONFIG_V19_0, CONFIG_V20_0, CONFIG_V22_0, CONFIG_V22_1, CONFIG_V22_2,
        # Multi-timeframe (all kept for records)
        CONFIG_V2_0, CONFIG_V2_1, CONFIG_V2_2,
        # ADX momentum (all kept for records)
        CONFIG_V3_0, CONFIG_V3_1, CONFIG_V3_2, CONFIG_V3_3, CONFIG_V3_5, CONFIG_V3_6,
        # Breakout intensity
        CONFIG_V4_0, CONFIG_V4_1,
        # Coin-type specific
        CONFIG_V5_0, CONFIG_V5_1, CONFIG_V5_2,
        # CEO suggested patterns
        CONFIG_V6_0, CONFIG_V6_1, CONFIG_V6_2, CONFIG_V6_3, CONFIG_V6_4,
        # Quality Gate (LLM-evolved series)
        CONFIG_V7_0, CONFIG_V7_2, CONFIG_V7_3, CONFIG_V7_4, CONFIG_V7_5, CONFIG_V7_6, CONFIG_V7_7,
        CONFIG_V7_8,
        # Funding Rate Mean-Reversion
        CONFIG_V8_0,
        # Volume Imbalance (Paper 2)
        CONFIG_V9_0,
    
        CONFIG_V1_6,

        CONFIG_V1_7,

        CONFIG_V1_8,

        CONFIG_V1_9,

        CONFIG_V1_10,

        CONFIG_V1_11,

        CONFIG_V1_12,

        CONFIG_V1_13,

        CONFIG_V1_14,

        CONFIG_V1_15,

        CONFIG_V1_16,

        # OHLC-native family (V23/V24) — 2026-11-05
        CONFIG_V23_0, CONFIG_V23_1, CONFIG_V23_2,
        CONFIG_V24_0, CONFIG_V24_1, CONFIG_V24_2, CONFIG_V24_3,
        # V25 direction-specific OHLC (tuned 2026-11-05, forward-test)
        CONFIG_V25_0, CONFIG_V25_1, CONFIG_V25_2, CONFIG_V25_3, CONFIG_V25_4,
        # V26 high-frequency OHLC volume engines (tuned 2026-11-28, forward-test)
        CONFIG_V26_0, CONFIG_V26_1, CONFIG_V26_2,

        CONFIG_V1_17,

        CONFIG_V1_18,

        CONFIG_V1_19,
]
}


def get_enabled_configs() -> dict[str, ScoringConfig]:
    """Return only configs that should actively run in scans (excludes disabled)."""
    return {v: c for v, c in ALL_CONFIGS.items() if c.is_enabled}


def get_disabled_configs() -> dict[str, ScoringConfig]:
    """Return only disabled configs (kept for historical records)."""
    return {v: c for v, c in ALL_CONFIGS.items() if c.is_disabled}


def get_active_config() -> ScoringConfig:
    """Return the currently active config (generates Telegram alerts).

    Single source of truth: ACTIVE_CONFIG. Never scan status fields —
    only ACTIVE_CONFIG is authoritative for alert generation.
    """
    return ACTIVE_CONFIG