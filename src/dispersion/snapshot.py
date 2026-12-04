"""Today's implied correlation from live option chains, name by name.

For each of the top-50 names and for SPY, take the chain closest to `target_days`, rebuild
implied vols from mids with Black-76 on the put-call-parity forward, read the ATM vol, then
solve the basket identity for rho. Cached to data/implied_snapshot_<date>.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .correlation import ANN, implied_correlation
from .data import load_prices, next_earnings, option_chain
from .options import clean_chain, skew_metrics
from .sessions import quote_session
from .universe import DATA_DIR

MIN_QUOTED = 30  # below this many quoted chains a fresh snapshot is not trusted


def atm_iv(ticker: str, target_days: int) -> dict:
    raw, expiry, spot = option_chain(ticker, target_days)
    cleaned, info = clean_chain(raw, spot, expiry)
    if cleaned.empty:
        return {"ticker": ticker, "atm_iv": np.nan}
    sk = skew_metrics(cleaned)
    return {"ticker": ticker, "atm_iv": sk["atm_iv"], "rr25": sk["rr25"], "expiry": info["expiry"].date(),
            "days": info["days"], "spot": info["spot"], "stale": bool(info["stale"]), "n_quotes": len(cleaned)}


def _stale(table: pd.DataFrame) -> bool:
    return bool(table["stale"].astype(float).mean() > 0.5) if "stale" in table else False


def implied_snapshot(weights: pd.DataFrame, target_days: int = 30, offline: bool = False,
                     progress=None, force: bool = False) -> tuple[pd.DataFrame, dict]:
    """Returns (per-name table, summary). Summary has index_iv, rho_implied, avg_single_iv, dispersion.
    A same-session snapshot file is reused unless `force=True` (chains take about two minutes to read)."""
    today = quote_session().date().isoformat()
    path = DATA_DIR / f"implied_snapshot_{today}_{target_days}d.csv"
    if offline and not path.exists():  # fall back on the latest committed snapshot for this tenor
        older = sorted(DATA_DIR.glob(f"implied_snapshot_*_{target_days}d.csv"))
        if older:
            path, today = older[-1], older[-1].stem.split("_")[2]
    if path.exists() and not force:
        table = pd.read_csv(path)
    else:
        rows = []
        tickers = list(weights["ticker"]) + ["SPY"]
        for i, t in enumerate(tickers):
            try:
                row = atm_iv(t, target_days)
            except Exception as exc:
                row = {"ticker": t, "atm_iv": np.nan, "error": str(exc)[:60]}
            row["earnings"] = next_earnings(t) if t != "SPY" else None
            rows.append(row)
            if progress:
                progress((i + 1) / len(tickers), t)
        table = pd.DataFrame(rows)
        quoted = int(table["atm_iv"].notna().sum())
        spy_ok = bool(table.loc[table["ticker"] == "SPY", "atm_iv"].notna().any())
        if quoted >= MIN_QUOTED and spy_ok:
            saved = pd.read_csv(path) if path.exists() else None
            if saved is not None and _stale(table) and not _stale(saved):  # read before the open: the evening's quotes are better
                table = saved
            else:
                table.to_csv(path, index=False)
        else:
            # Yahoo returned almost nothing (rate limit on shared runners, or chains read off-hours):
            # keep the last good snapshot instead of saving and using an empty one
            older = sorted(DATA_DIR.glob(f"implied_snapshot_*_{target_days}d.csv"))
            if not older:
                raise RuntimeError(f"only {quoted} chains quoted and no earlier snapshot to fall back on")
            path, today = older[-1], older[-1].stem.split("_")[2]
            table = pd.read_csv(path)
    if "earnings" in table:
        table["earnings"] = pd.to_datetime(table["earnings"], errors="coerce")

    # realized 21d vol per name for the IV - RV column
    px = load_prices(list(weights["ticker"]) + ["SPY"], start="2024-01-01", offline=offline)
    r = np.log(px / px.shift(1))
    rv21 = (r.iloc[-21:].std() * np.sqrt(ANN) * 100).rename("rv21")
    table = table.merge(rv21, left_on="ticker", right_index=True, how="left")
    table["iv_minus_rv"] = table["atm_iv"] - table["rv21"]

    names = table[table["ticker"] != "SPY"].merge(weights[["ticker", "name", "sector", "weight"]], on="ticker", how="left")
    ok = names.dropna(subset=["atm_iv"])
    w = ok["weight"] / ok["weight"].sum()
    index_row = table[table["ticker"] == "SPY"].iloc[0]
    index_iv = float(index_row["atm_iv"])
    avg_single = float((w * ok["atm_iv"]).sum())
    rho = implied_correlation(index_iv, ok["atm_iv"].values, w.values)
    rv_index = float(index_row["rv21"]) if pd.notna(index_row["rv21"]) else np.nan
    summary = {"date": today, "index_iv": index_iv, "avg_single_iv": avg_single, "rho_implied": rho,
               "dispersion_iv": avg_single - index_iv, "names_quoted": int(len(ok)), "weight_covered": float(ok["weight"].sum()),
               "index_rv21": rv_index, "target_days": target_days}
    names["vega_weight"] = names["weight"] / names["weight"].sum()
    return names.sort_values("weight", ascending=False).reset_index(drop=True), summary
