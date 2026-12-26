"""Standalone Crypto v1 Daily Scanner & Dry-Run Paper-Trading Ledger.

Usage:
    python scan_crypto_v1.py               # Run daily scan at UTC 00:05 and print JSON report
    python scan_crypto_v1.py --update      # Also update paper_state.json and trade_log.csv (DRY-RUN)

Strategy (crypto_v1):
    1. Daily bullish chart pattern (from patterns_chart.py)
    2. NoVol LightGBM Transfer score >= 0.52 (model_crypto_v1.joblib; drops atr_pct & risk_pct)
    3. Add to watchlist, record R = prior 20-day High (20dH)
    4. Wait <= 20 days for daily Close >= R (breakout confirmed)
    5. Wait <= 15 days for retest: Low <= R*1.025 AND Close >= R*0.985 (abort if Close < R*0.92)
    6. Max 3 slots, 1/3 equity per slot; Option B exit (close-only SL 4-15%, +1.5R BE + 2.5xATR trail,
       40d stagnation, 60d max runner)
    7. Idle cash parking: 50% of idle cash in BTC while BTC Close >= MA60 (exit when < MA60)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config_crypto_v1 as cfg
from config import CHART_PATTERNS, CHART_WINDOW
from features import REGIME_FEATURE_COLS, add_base_features, compute_atr
from patterns_chart import extract_window_features_and_label

STATE_PATH = ROOT / "paper_state.json"
LOG_PATH = ROOT / "trade_log.csv"


def _clean_df(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
    df = raw[cols].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    df.index = df.index.normalize()
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0) & (df["Open"] > 0)]
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df["Volume"] = df["Volume"].fillna(0.0).astype(float)
    return df


def compute_structural_sl(pattern: str, entry_px: float, atr: float, low_series: np.ndarray, idx: int) -> float:
    if pattern == "cup_and_handle":
        lookback = 12
    elif pattern == "bull_flag":
        lookback = 18
    elif pattern in ("ascending_triangle", "falling_wedge", "ascending_channel"):
        lookback = 15
    else:
        lookback = 25
    start = max(0, idx - lookback + 1)
    swing_low = float(np.nanmin(low_series[start : idx + 1]))
    raw_sl = swing_low - 0.3 * atr
    risk_pct = float(np.clip((entry_px - raw_sl) / entry_px, cfg.SL_MIN_RISK_PCT, cfg.SL_MAX_RISK_PCT))
    return entry_px * (1.0 - risk_pct)


def score_b2_single(row: dict, b2_meta: dict) -> float:
    feat_cols = b2_meta["feature_cols"]
    pat_col = f"pat_{row['chart_pattern']}"
    x = np.zeros((1, len(feat_cols)), dtype=float)
    for j, c in enumerate(feat_cols):
        if c == pat_col or c == "chart_bias":
            x[0, j] = 1.0
        elif c in row:
            val = float(row[c])
            x[0, j] = val if np.isfinite(val) else 0.0
    return float(b2_meta["model"].predict_proba(x)[0, 1])


def score_v1_single(row: dict, v1_bundle: dict) -> float:
    feat_cols = v1_bundle["feature_cols"]
    pat_col = f"pat_{row['chart_pattern']}"
    x = np.zeros((1, len(feat_cols)), dtype=float)
    for j, c in enumerate(feat_cols):
        if c == pat_col or c == "chart_bias":
            x[0, j] = 1.0
        elif c in row:
            val = float(row[c])
            x[0, j] = val if np.isfinite(val) else 0.0
    return float(v1_bundle["model"].predict_proba(x)[0, 1])


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {
        "mode": "DRY_RUN",
        "strategy": cfg.STRATEGY_NAME,
        "initial_capital": 5000.0,
        "cash": 5000.0,
        "btc_park_qty": 0.0,
        "btc_park_enabled": True,
        "positions": {},   # sym -> pos dict
        "watchlist": {},   # sym -> {sig_date, res_lvl, pattern, prob, stage, bo_date, days_in_stage, atr14}
        "last_scan_date": None,
    }


def append_log(event: dict) -> None:
    exists = LOG_PATH.exists()
    fieldnames = ["timestamp_utc", "bar_date", "action", "symbol", "price", "qty", "pnl_pct", "note"]
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow({k: event.get(k, "") for k in fieldnames})


def fetch_latest_bars(symbols: list[str], cache_file: str | None = None) -> dict[str, pd.DataFrame]:
    if cache_file:
        raw_cache = pd.read_pickle(cache_file)
        return {s: _clean_df(df) for s, df in raw_cache.items() if s in symbols and len(df) >= 140}

    end_dt = (datetime.now(timezone.utc) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    start_dt = (datetime.now(timezone.utc) - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    data: dict[str, pd.DataFrame] = {}

    try:
        raw_all = yf.download(
            symbols,
            start=start_dt,
            end=end_dt,
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
        for sym in symbols:
            try:
                sub = raw_all[sym] if isinstance(raw_all.columns, pd.MultiIndex) else raw_all
                df = _clean_df(sub)
                if len(df) >= 140:
                    data[sym] = df
            except Exception:
                continue
    except Exception:
        pass

    # Retry missing symbols individually once
    missing = [s for s in symbols if s not in data]
    for sym in missing:
        try:
            raw = yf.download(sym, start=start_dt, end=end_dt, interval="1d", auto_adjust=True, progress=False)
            df = _clean_df(raw)
            if len(df) >= 140:
                data[sym] = df
        except Exception:
            continue
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="Persist DRY-RUN changes into paper_state.json and trade_log.csv")
    ap.add_argument("--no-park", action="store_true", help="Disable BTC 50%% idle cash parking (NoPark mode)")
    ap.add_argument("--cache", type=str, default=None, help="Optional local pickle cache path (for offline verification)")
    ap.add_argument("--allow-partial", action="store_true", help="Allow --update even if some symbols failed to download")
    args = ap.parse_args()

    v1_bundle = joblib.load(ROOT / "model_crypto_v1.joblib")
    b2_meta = joblib.load(ROOT / "models" / "sp500_chart_pattern_return_meta.joblib")
    excluded = set(getattr(cfg, "EXCLUDED_NON_RH_SYMBOLS", ()))
    symbols = [s for s in v1_bundle["universe_symbols"] if s not in excluded]

    data = fetch_latest_bars(symbols, cache_file=args.cache)
    if "BTC-USD" not in data:
        raise RuntimeError("Failed to download BTC-USD data from yfinance")

    missing_symbols = [s for s in symbols if s not in data]
    if args.update and missing_symbols and not args.allow_partial:
        raise RuntimeError(
            f"Incomplete data ({len(data)}/{len(symbols)} symbols); aborting --update. Missing: {missing_symbols}"
        )

    btc = data["BTC-USD"]
    # Use the latest COMPLETED daily UTC bar (yesterday if today is still forming)
    today_utc = pd.Timestamp(datetime.now(timezone.utc).date())
    completed_btc = btc[btc.index < today_utc]
    bar_date = completed_btc.index[-1] if not completed_btc.empty else btc.index[-1]
    bar_str = str(bar_date.date())

    btc_c = btc.loc[:bar_date, "Close"]
    btc_px = float(btc_c.iloc[-1])
    btc_ma60 = float(btc_c.rolling(cfg.BTC_PARK_MA_DAYS).mean().iloc[-1])
    btc_above_ma60 = btc_px >= btc_ma60
    btc_ret20 = float(btc_c.pct_change(20).iloc[-1])
    btc_ret60 = float(btc_c.pct_change(60).iloc[-1])

    state = load_state()
    if args.no_park:
        state["btc_park_enabled"] = False
    if args.update and state.get("last_scan_date") == bar_str:
        print(json.dumps({
            "as_of_bar_utc": bar_str,
            "mode": "DRY_RUN",
            "skipped": True,
            "reason": f"already_updated_for_{bar_str}",
            "coverage": f"{len(data)}/{len(symbols)}",
            "btc_close": round(btc_px, 2),
            "btc_ma60": round(btc_ma60, 2),
            "btc_above_ma60": btc_above_ma60,
        }, indent=2, ensure_ascii=False))
        return

    park_pct = cfg.BTC_IDLE_PARK_PCT if state.get("btc_park_enabled", True) else 0.0
    fee_side = cfg.ROUND_TRIP_FEE / 2.0
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    report = {
        "as_of_bar_utc": bar_str,
        "mode": "DRY_RUN",
        "coverage": f"{len(data)}/{len(symbols)}",
        "missing_symbols": missing_symbols,
        "btc_close": round(btc_px, 2),
        "btc_ma60": round(btc_ma60, 2),
        "btc_above_ma60": btc_above_ma60,
        "btc_park_pct": park_pct,
        "exits": [],
        "entries": [],
        "new_watchlist": [],
        "promoted_to_retest": [],
        "dropped_watchlist": [],
        "park_actions": [],
    }

    # 1. Check exits on open positions (Option B, close-only)
    positions = state["positions"]
    for sym in list(positions.keys()):
        df = data.get(sym)
        if df is None or bar_date not in df.index:
            continue
        pos = positions[sym]
        c = float(df.loc[bar_date, "Close"])
        atr = float(pos["entry_atr"])
        ep = float(pos["entry_px"])
        pos["days_held"] = int(pos.get("days_held", 0)) + 1
        pos["best_close"] = max(float(pos.get("best_close", ep)), c)
        if pos.get("is_runner"):
            pos["eff_sl"] = max(float(pos["eff_sl"]), ep, pos["best_close"] - cfg.TRAIL_ATR_MULT * atr)

        exit_reason = None
        if c <= float(pos["eff_sl"]):
            exit_reason = "trail_sl" if pos.get("is_runner") else "structural_sl"
        elif (not pos.get("is_runner")) and c >= ep + cfg.RUNNER_R * float(pos["risk_r"]):
            pos["is_runner"] = True
            pos["eff_sl"] = max(float(pos["eff_sl"]), ep)
        elif (not pos.get("is_runner")) and pos["days_held"] >= cfg.STAGNATION_DAYS:
            exit_reason = "stagnation_40d"
        elif pos.get("is_runner") and pos["days_held"] >= cfg.MAX_RUNNER_DAYS:
            exit_reason = "max_runner_60d"

        if exit_reason:
            proceeds = float(pos["qty"]) * c * (1.0 - fee_side)
            ret_pct = (c / ep - 1.0 - cfg.ROUND_TRIP_FEE) * 100.0
            state["cash"] = float(state["cash"]) + proceeds
            positions.pop(sym)
            rec = {"symbol": sym, "price": round(c, 4), "reason": exit_reason, "pnl_pct": round(ret_pct, 2)}
            report["exits"].append(rec)
            if args.update:
                append_log({
                    "timestamp_utc": now_iso, "bar_date": str(bar_date.date()),
                    "action": "SELL", "symbol": sym, "price": round(c, 6),
                    "qty": round(float(pos["qty"]), 8), "pnl_pct": round(ret_pct, 2), "note": exit_reason,
                })

    # 2. Exit BTC idle park if BTC dropped below MA60
    if float(state.get("btc_park_qty", 0.0)) > 0 and not btc_above_ma60:
        qty = float(state["btc_park_qty"])
        proceeds = qty * btc_px * (1.0 - fee_side)
        state["cash"] = float(state["cash"]) + proceeds
        state["btc_park_qty"] = 0.0
        report["park_actions"].append({"action": "SELL_BTC_PARK", "qty": round(qty, 8), "price": round(btc_px, 2), "reason": "BTC < MA60"})
        if args.update:
            append_log({
                "timestamp_utc": now_iso, "bar_date": str(bar_date.date()),
                "action": "PARK_SELL", "symbol": "BTC-USD", "price": round(btc_px, 2),
                "qty": round(qty, 8), "note": "BTC < MA60",
            })

    # 3. Advance existing watchlist items (waiting for 20dH breakout or retest hold)
    watchlist = state["watchlist"]
    buy_candidates = []
    for sym in list(watchlist.keys()):
        if sym in positions:
            watchlist.pop(sym)
            continue
        df = data.get(sym)
        if df is None or bar_date not in df.index:
            continue
        wl = watchlist[sym]
        c = float(df.loc[bar_date, "Close"])
        l = float(df.loc[bar_date, "Low"])
        res_lvl = float(wl["res_lvl"])
        wl["days_in_stage"] = int(wl.get("days_in_stage", 0)) + 1

        if wl["stage"] == "wait_breakout":
            if c >= res_lvl:
                wl["stage"] = "wait_retest"
                wl["bo_date"] = str(bar_date.date())
                wl["days_in_stage"] = 0
                report["promoted_to_retest"].append({"symbol": sym, "res_lvl": round(res_lvl, 4), "close": round(c, 4)})
            elif wl["days_in_stage"] >= cfg.BREAKOUT_WAIT_DAYS:
                watchlist.pop(sym)
                report["dropped_watchlist"].append({"symbol": sym, "reason": "breakout_timeout_20d"})
        elif wl["stage"] == "wait_retest":
            if c < res_lvl * cfg.ABORT_BELOW_RES:
                watchlist.pop(sym)
                report["dropped_watchlist"].append({"symbol": sym, "reason": "breakdown_below_92pct"})
            elif l <= res_lvl * (1.0 + cfg.RETEST_TOL_UP) and c >= res_lvl * (1.0 - cfg.RETEST_TOL_DN):
                buy_candidates.append((float(wl["prob"]), sym, wl, df))
            elif wl["days_in_stage"] >= cfg.RETEST_WAIT_DAYS:
                watchlist.pop(sym)
                report["dropped_watchlist"].append({"symbol": sym, "reason": "retest_timeout_15d"})

    # 4. Compute current equity & execute buy triggers (up to MAX_SLOTS)
    mv_pos = 0.0
    for sym, pos in positions.items():
        df = data.get(sym)
        px = float(df.loc[:bar_date, "Close"].iloc[-1]) if df is not None else float(pos["entry_px"])
        mv_pos += float(pos["qty"]) * px
    equity = float(state["cash"]) + mv_pos + float(state.get("btc_park_qty", 0.0)) * btc_px
    free_slots = cfg.MAX_SLOTS - len(positions)

    buy_candidates.sort(key=lambda x: x[0], reverse=True)
    for prob, sym, wl, df in buy_candidates:
        if free_slots <= 0:
            break
        target_slot = equity / cfg.MAX_SLOTS
        if float(state["cash"]) < target_slot and float(state.get("btc_park_qty", 0.0)) > 0:
            need = target_slot - float(state["cash"])
            sell_val = min(need / (1.0 - fee_side), float(state["btc_park_qty"]) * btc_px)
            sell_qty = sell_val / btc_px
            state["cash"] = float(state["cash"]) + sell_qty * btc_px * (1.0 - fee_side)
            state["btc_park_qty"] = max(0.0, float(state["btc_park_qty"]) - sell_qty)
        alloc = min(target_slot, float(state["cash"]))
        if alloc < 15.0:
            continue
        ep = float(df.loc[bar_date, "Close"])
        atr = float(wl["atr14"])
        idx = int(df.index.get_loc(bar_date))
        low_arr = df["Low"].to_numpy(dtype=float)
        sl_px = compute_structural_sl(wl["pattern"], ep, atr, low_arr, idx)
        qty = (alloc * (1.0 - fee_side)) / ep
        state["cash"] = float(state["cash"]) - alloc
        positions[sym] = {
            "symbol": sym, "pattern": wl["pattern"], "prob": round(prob, 4),
            "entry_date": str(bar_date.date()), "entry_px": ep, "qty": qty,
            "cost": alloc, "entry_atr": atr, "eff_sl": sl_px,
            "risk_r": max(ep - sl_px, ep * 0.01), "is_runner": False,
            "best_close": ep, "days_held": 0,
        }
        watchlist.pop(sym, None)
        free_slots -= 1
        report["entries"].append({
            "symbol": sym, "pattern": wl["pattern"], "prob": round(prob, 4),
            "entry_px": round(ep, 4), "sl_px": round(sl_px, 4), "alloc_usd": round(alloc, 2),
        })
        if args.update:
            append_log({
                "timestamp_utc": now_iso, "bar_date": str(bar_date.date()),
                "action": "BUY", "symbol": sym, "price": round(ep, 6),
                "qty": round(qty, 8), "note": f"{wl['pattern']} p={prob:.3f} retest",
            })

    # 5. Re-park idle cash into BTC if enabled and BTC >= MA60
    if park_pct > 0 and btc_above_ma60:
        park_val = float(state.get("btc_park_qty", 0.0)) * btc_px
        total_idle = float(state["cash"]) + park_val
        target_park = total_idle * park_pct
        if target_park > park_val + 50.0 and float(state["cash"]) > 50.0:
            buy_val = min(target_park - park_val, float(state["cash"]))
            qty = (buy_val * (1.0 - fee_side)) / btc_px
            state["btc_park_qty"] = float(state.get("btc_park_qty", 0.0)) + qty
            state["cash"] = float(state["cash"]) - buy_val
            report["park_actions"].append({"action": "BUY_BTC_PARK", "usd": round(buy_val, 2), "qty": round(qty, 8), "price": round(btc_px, 2)})
            if args.update:
                append_log({
                    "timestamp_utc": now_iso, "bar_date": str(bar_date.date()),
                    "action": "PARK_BUY", "symbol": "BTC-USD", "price": round(btc_px, 2),
                    "qty": round(qty, 8), "note": "BTC >= MA60 50% idle park",
                })

    # 6. Scan for NEW bullish chart pattern signals on bar_date -> add to watchlist
    for sym, df in sorted(data.items()):
        if sym in positions or sym in watchlist or bar_date not in df.index:
            continue
        sub = df.loc[:bar_date]
        if len(sub) < max(130, CHART_WINDOW + 5):
            continue
        i = len(sub) - 1
        w0 = i - CHART_WINDOW + 1
        c_feats, c_label = extract_window_features_and_label(
            sub["High"].to_numpy(dtype=float)[w0 : i + 1],
            sub["Low"].to_numpy(dtype=float)[w0 : i + 1],
            sub["Close"].to_numpy(dtype=float)[w0 : i + 1],
            sub["Volume"].to_numpy(dtype=float)[w0 : i + 1],
        )
        bias = CHART_PATTERNS.get(c_label, {}).get("bias", 0) if c_label != "none" else 0
        if bias != 1:
            continue
        feat_df = add_base_features(sub, spy_df=btc.loc[:bar_date])
        atr_val = float(compute_atr(sub, 14).iloc[-1])
        if not (np.isfinite(atr_val) and atr_val > 0):
            continue
        c_ser = sub["Close"]
        vol_m = sub["Volume"].rolling(20).mean().iloc[-1]
        vol_s = sub["Volume"].rolling(20).std().iloc[-1]
        row = {
            **c_feats,
            **{k: float(feat_df[k].iloc[-1]) for k in REGIME_FEATURE_COLS if k in feat_df.columns},
            "chart_pattern": c_label,
            "chart_bias": 1,
            "ret_vs_btc_20d": float(c_ser.pct_change(20).iloc[-1] - btc_ret20),
            "ret_vs_btc_60d": float(c_ser.pct_change(60).iloc[-1] - btc_ret60),
            "btc_above_ma60": 1.0 if btc_above_ma60 else 0.0,
            "btc_ret_20d": btc_ret20,
            "dist_ma60": float(c_ser.iloc[-1] / c_ser.rolling(60).mean().iloc[-1] - 1.0),
            "vol_z20": float((sub["Volume"].iloc[-1] - vol_m) / vol_s) if (np.isfinite(vol_s) and vol_s > 0) else 0.0,
            "rv20": float(c_ser.pct_change().rolling(20).std().iloc[-1] * np.sqrt(365.0)),
        }
        row["ml_b2"] = score_b2_single(row, b2_meta)
        prob = score_v1_single(row, v1_bundle)
        if prob >= cfg.ML_THRESHOLD:
            res_lvl = float(sub["High"].iloc[-cfg.DONCHIAN_LOOKBACK - 1 : -1].max())
            watchlist[sym] = {
                "sig_date": str(bar_date.date()),
                "pattern": c_label,
                "prob": round(prob, 4),
                "res_lvl": round(res_lvl, 6),
                "stage": "wait_breakout",
                "bo_date": None,
                "days_in_stage": 0,
                "atr14": round(atr_val, 6),
            }
            report["new_watchlist"].append({
                "symbol": sym, "pattern": c_label, "prob": round(prob, 4), "res_lvl_20dH": round(res_lvl, 4),
            })

    report["equity_usd"] = round(equity, 2)
    report["cash_usd"] = round(float(state["cash"]), 2)
    report["btc_park_qty"] = round(float(state.get("btc_park_qty", 0.0)), 8)
    report["open_positions_count"] = len(positions)
    report["watchlist_count"] = len(watchlist)
    report["open_positions"] = {k: {fk: v[fk] for fk in ("pattern", "prob", "entry_px", "eff_sl", "is_runner", "days_held")} for k, v in positions.items()}
    report["active_watchlist"] = watchlist

    if args.update:
        state["last_scan_date"] = str(bar_date.date())
        STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
