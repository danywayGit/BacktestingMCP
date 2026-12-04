"""config_lifecycle.py — gated auto-wire for evolved scoring configs.

Closes the manual-wiring gap: an LLM-evolved config registers itself into
ALL_CONFIGS as status='enabled' (scanned + logged, NEVER routed to the
exchange), accumulates real forward-validated signals, and is promoted to
LIVE routing only when it provably earns it.

Design rules (Didier, Oct 2026):
  * Backtest = hypothesis. NEVER a promotion gate. Only REAL forward-resolved
    signals (webhook_sent_at IS NOT NULL AND outcome in WIN/LOSS) count.
  * Promotion gate = Wilson score interval: n >= 30 AND ci_lower > 0.
  * Configs are never deleted — only disabled/demoted, with an audit reason.
  * Every register/promote/demote writes an audit line (traceable, root-cause).

Safety: being in ALL_CONFIGS with status='enabled' NEVER causes execution.
The bridge routes ONLY via CONFIG_PRIORITY ∪ live_overrides.json. This module
never edits scoring_config.py's routing — it writes live_overrides.json, which
select_signals() merges at read time. No source rewriting, no race.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

REPO = Path("/home/hermes/BacktestingMCP")
DB_PATH = REPO / "data" / "crypto.db"
OVERRIDES_PATH = REPO / "data" / "live_overrides.json"
AUDIT_PATH = REPO / "data" / "config_lifecycle_audit.jsonl"

# Promotion gate thresholds (option C — strictest safe bar)
MIN_REAL_TRADES = 30          # n >= this before ANY live promotion considered
MIN_EXPECTANCY = 0.0          # expectancy must be strictly > 0 (positive-EV with R:R)
SIGNIFICANCE_LEVEL = 0.10    # z-test p-value: candidate must beat active (p < this)

# _ROUTE_USER mirrors webhook_bridge for audit metadata
ROUTE_USER = {
    "binance": "Danyway",
    "bybit": "Danyway_HyroTrader",
    "velotrade": "Danyway_Velotrade",
    "bitfunded": "Danyway_Bitfunded",
}


# ── Wilson score interval ──────────────────────────────────────────────────
def wilson(lower_success: float, n: float, z: float = 1.96) -> Dict[str, float]:
    """Two-sided Wilson score interval. Returns dict with wr %, ci_low, ci_high."""
    if n <= 0:
        return {"n": 0, "wr": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    p = lower_success / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    # Standard Wilson margin: z*sqrt((p(1-p) + z^2/(4n)) / n) / (1 + z^2/n)
    margin = z * abs(p * (1 - p) + z * z / (4 * n)) ** 0.5 / (n ** 0.5 * denom)
    return {
        "n": n,
        "wr": round(p * 100, 1),
        "ci_low": round(max(0.0, center - margin) * 100, 1),
        "ci_high": round(min(1.0, center + margin) * 100, 1),
    }


# ── Audit trail ────────────────────────────────────────────────────────────
def audit(event: str, version: str, reason: str, **meta) -> None:
    """Append one JSON-lines audit record. Never raises (logging must not break trade)."""
    try:
        AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "config_version": version,
            "reason": reason,
            "meta": meta,
        }
        with open(AUDIT_PATH, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception as e:  # noqa: BLE001
        logger.error("Audit write failed: %s", e)


def read_audit(limit: int = 50) -> list[dict]:
    """Read recent audit records (newest last)."""
    if not AUDIT_PATH.exists():
        return []
    lines = AUDIT_PATH.read_text().strip().splitlines()
    return [json.loads(l) for l in lines[-limit:]]


# ── live_overrides.json (the only file promotion writes) ──────────────────
def _load_overrides() -> dict:
    if not OVERRIDES_PATH.exists():
        return {"versions": {}}
    try:
        return json.loads(OVERRIDES_PATH.read_text())
    except Exception:
        return {"versions": {}}


def _save_overrides(data: dict) -> None:
    OVERRIDES_PATH.parent.mkdir(parents=True, exist_ok=True)
    OVERRIDES_PATH.write_text(json.dumps(data, indent=2) + "\n")


def live_overrides() -> dict:
    """Map version -> {"min_score": float, "promoted_at": iso}. Read-only."""
    return _load_overrides().get("versions", {})


def is_live(version: str) -> bool:
    return version in live_overrides()


def set_live(version: str, min_score: float = 7.0, reason: str = "") -> bool:
    """Add version to live routing. Safe append — no source rewrite."""
    ov = _load_overrides()
    ov.setdefault("versions", {})[version] = {
        "min_score": float(min_score),
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
    }
    _save_overrides(ov)
    audit("promote_live", version, reason, min_score=min_score)
    logger.info("Promoted %s → LIVE (min_score=%s)", version, min_score)
    return True


def remove_live(version: str, reason: str = "") -> bool:
    """Remove version from live routing (demote). Never deletes the config."""
    ov = _load_overrides()
    if version in ov.get("versions", {}):
        del ov["versions"][version]
        _save_overrides(ov)
        audit("demote_live", version, reason)
        logger.info("Demoted %s (removed from live routing)", version)
        return True
    audit("demote_live_skip", version, reason + " (not live)")
    return False


# ── REAL forward-validation stats (the ONLY promotion gate) ───────────────
def _active_version() -> str:
    """Resolve the current ACTIVE_CONFIG version string (default '1.4')."""
    try:
        from src.edge_scanner.scoring_config import ACTIVE_CONFIG
        return ACTIVE_CONFIG.version
    except Exception:
        return "1.4"


def real_stats(db_path, version: str) -> Dict[str, Any]:
    """Win/loss + expectancy over REAL-sent, resolved signals for one config."""
    con = sqlite3.connect(db_path)
    row = con.execute(
        """
        SELECT COUNT(*) n,
               SUM(CASE WHEN outcome='WIN'  THEN 1 ELSE 0 END) wins,
               SUM(CASE WHEN outcome='LOSS' THEN 1 ELSE 0 END) losses,
               AVG(CASE WHEN outcome='WIN'  THEN forward_return_pct END) avg_win,
               AVG(CASE WHEN outcome='LOSS' THEN forward_return_pct END) avg_loss
        FROM edge_signals
        WHERE config_version=? AND webhook_sent_at IS NOT NULL
          AND outcome IN ('WIN','LOSS')
        """,
        (version,),
    ).fetchone()
    con.close()
    n, wins, losses = (row[0] or 0), (row[1] or 0), (row[2] or 0)
    avg_win = row[3] or 0.0
    avg_loss = row[4] or 0.0
    ci = wilson(wins, n)
    wr = (wins / n) if n else 0.0
    # Positive-EV expectancy: (WR * avg_win) - ((1-WR) * |avg_loss|)
    expectancy = (wr * avg_win) - ((1 - wr) * abs(avg_loss))
    return {"n": n, "wins": wins, "losses": losses, **ci,
            "avg_win": round(avg_win, 4), "avg_loss": round(avg_loss, 4),
            "expectancy": round(expectancy, 4)}


def _two_proportion_z_test(wins1: int, n1: int, wins2: int, n2: int):
    """One-tailed z-test: is config1's WR significantly ABOVE config2.

    Returns (z_score, p_value). Low p => candidate1 beats candidate2.
    """
    import math
    from scipy.stats import norm
    p1 = wins1 / max(n1, 1)
    p2 = wins2 / max(n2, 1)
    p_bar = (wins1 + wins2) / max(n1 + n2, 1)
    se = math.sqrt(p_bar * (1 - p_bar) * (1 / n1 + 1 / n2)) if n1 > 0 and n2 > 0 else 0.0
    if se == 0:
        return 0.0, 1.0
    z = float((p1 - p2) / se)
    p_val = float(1.0 - norm.cdf(z))
    return round(z, 3), round(p_val, 4)


def gate_qualified(version: str, db_path=DB_PATH, active=None) -> Dict[str, Any]:
    """Option-C promotion gate. NEVER reads backtest data.

    Qualifies iff ALL of:
      (1) n      >= MIN_REAL_TRADES            (enough real evidence)
      (2) expectancy > MIN_EXPECTANCY          (positive-EV with actual R:R)
      (3) beats current active config: candidate WR > active WR AND
          z-test p < SIGNIFICANCE_LEVEL         (statistically better than active)

    Returns dict with per-condition results + overall 'qualified'.
    """
    active = active or _active_version()
    st = real_stats(db_path, version)
    n_ok = st["n"] >= MIN_REAL_TRADES
    ev_ok = st["expectancy"] > MIN_EXPECTANCY

    if active == version:
        beat_active = False
        z, p = None, None
        beat_reason = "candidate IS the active config"
    else:
        a = real_stats(db_path, active)
        z, p = _two_proportion_z_test(st["wins"], st["n"], a["wins"], a["n"])
        beat_active = (st["wr"] > a["wr"]) and (p < SIGNIFICANCE_LEVEL)

    qualified = n_ok and ev_ok and beat_active
    return {
        "version": version,
        "active": active,
        "qualified": qualified,
        "n": st["n"], "wins": st["wins"], "losses": st["losses"],
        "wr": st["wr"], "expectancy": st["expectancy"],
        "ci_low": st["ci_low"], "ci_high": st["ci_high"],
        "avg_win": st["avg_win"], "avg_loss": st["avg_loss"],
        "n_ok": n_ok, "ev_ok": ev_ok, "beat_active": beat_active,
        "z": z, "p": p,
        "rule": (f"n>={MIN_REAL_TRADES} AND expectancy>{MIN_EXPECTANCY} "
                 f"AND (WR>active AND p<{SIGNIFICANCE_LEVEL})"),
    }


def promote_if_qualified(version: str, db_path=DB_PATH,
                         min_score: float = 7.0) -> Dict[str, Any]:
    """Auto-promote a config to LIVE only if the REAL forward gate passes."""
    g = gate_qualified(version, db_path)
    if g["qualified"] and not is_live(version):
        set_live(version, min_score=min_score,
                 reason=(f"auto-gate: n={g['n']} exp={g['expectancy']}% "
                         f"wr={g['wr']}% beats {g['active']} (z={g['z']} p={g['p']})"))
        g["action"] = "promoted"
    elif is_live(version):
        g["action"] = "already_live"
    else:
        reasons = []
        if not g["n_ok"]:
            reasons.append(f"n={g['n']}<{MIN_REAL_TRADES}")
        if not g["ev_ok"]:
            reasons.append(f"expectancy={g['expectancy']}<=0")
        if not g["beat_active"]:
            reasons.append("not significantly better than active")
        reason = "; ".join(reasons) or "gate not passed"
        audit("promote_skipped", version, reason)
        g["action"] = "skipped"
        g["reason"] = reason
    return g


def register_config_as_enabled(config: Dict[str, Any], version_str: str,
                               db_path=DB_PATH, **register_kwargs) -> bool:
    """Register a config into ALL_CONFIGS as status='enabled' (safe, not routed).

    Force-enforces status='enabled' regardless of what the LLM sent, so a
    newly generated config can never be written live by accident.
    """
    cfg = dict(config)
    cfg["status"] = "enabled"  # override — safety default
    from src.edge_scanner.llm_evolver import register_config_as_code
    ok = register_config_as_code(cfg, version_str, **register_kwargs)
    if ok:
        audit("register_enabled", version_str,
              "auto-wired into ALL_CONFIGS as status=enabled (not routed)")
    else:
        audit("register_failed", version_str, "register_config_as_code returned False")
    return ok


# ── CLI ────────────────────────────────────────────────────────────────────
def _is_version(s):
    return s.replace(".", "_")[0].isdigit()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("status", help="show promotion gate status for a version")
    p_gate = sub.add_parser("gate", help="evaluate a config version against the real-Wilson gate")
    p_gate.add_argument("version")
    p_prom = sub.add_parser("promote", help="promote a version to LIVE if gate passes")
    p_prom.add_argument("version")
    p_prom.add_argument("--min-score", type=float, default=7.0)
    p_dem = sub.add_parser("demote", help="remove a version from LIVE routing (config kept)")
    p_dem.add_argument("version")
    sub.add_parser("overrides", help="list current live overrides")
    sub.add_parser("audit", help="show recent audit records")
    args = ap.parse_args(argv)

    if args.cmd in ("gate", "promote"):
        g = gate_qualified(args.version) if args.cmd == "gate" \
            else promote_if_qualified(args.version, min_score=getattr(args, "min_score", 7.0))
        print(json.dumps(g, indent=2))
    elif args.cmd == "status":
        r = real_stats(DB_PATH, args.version if hasattr(args, "version") else "1.4")
        print(json.dumps(r, indent=2))
    elif args.cmd == "demote":
        print("removed" if remove_live(args.version, "manual CLI demote") else "not live")
    elif args.cmd == "overrides":
        print(json.dumps(live_overrides(), indent=2))
    elif args.cmd == "audit":
        for r in read_audit():
            print(r["ts"], r["event"], r["config_version"], "—", r["reason"])
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())