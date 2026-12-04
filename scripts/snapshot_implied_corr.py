"""Daily implied correlation snapshot: appends one row per tenor to data/implied_corr_history.csv
and keeps the per-name file. Run after the US close.

    python scripts/snapshot_implied_corr.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dispersion.data import load_cboe_index  # noqa: E402
from dispersion.sessions import quote_session  # noqa: E402
from dispersion.snapshot import implied_snapshot  # noqa: E402
from dispersion.universe import DATA_DIR, load_weights  # noqa: E402

HISTORY = DATA_DIR / "implied_corr_history.csv"


def main() -> None:
    w = load_weights(50, force=True)
    cor = load_cboe_index("COR1M")
    session = quote_session()
    rows = []
    for tenor in (30, 90):
        names, summ = implied_snapshot(w, tenor, force=True)
        summ["cboe_cor1m_last"] = float(cor[cor.index <= session].iloc[-1]) if not cor.empty else None
        summ["earnings_in_tenor"] = int(names["earnings"].notna().sum())
        summ["stale_share"] = float(names["stale"].fillna(False).mean()) if "stale" in names else None
        if summ["date"] != session.strftime("%Y-%m-%d"):
            print(f"{tenor:3d}d  chains unavailable today, kept the {summ['date']} snapshot; no history row added")
            continue
        rows.append(summ)
        print(f"{tenor:3d}d  rho_implied={summ['rho_implied']*100:.2f}  index_iv={summ['index_iv']:.1f}  "
              f"avg_single={summ['avg_single_iv']:.1f}  names={summ['names_quoted']}")
    if not rows:
        print("no fresh snapshot today; history unchanged")
        return
    new = pd.DataFrame(rows)
    if HISTORY.exists():
        hist = pd.read_csv(HISTORY)
        merged = pd.concat([hist, new], ignore_index=True).drop_duplicates(subset=["date", "target_days"], keep="last")
    else:
        merged = new
    merged.sort_values(["date", "target_days"]).to_csv(HISTORY, index=False)
    print(f"{len(merged)} rows in {HISTORY}")


if __name__ == "__main__":
    main()
