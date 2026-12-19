"""Explore running-total series: how often and how badly do they fall? (input for the audit rules in mirror/audit.py)

    python -m mirror.series_probe spatiotemporal "United States" Confirmed
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from backend.catalog import CATALOG_PATH
from mirror import audit


def profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r, g in df.groupby("r"):
        v = g.sort_values("dn")["x"].to_numpy()
        if len(v) < 2:
            continue
        d = np.diff(v)
        drops = np.where(d < 0)[0]
        bad = audit.clean_running_total(v.tolist())
        rows.append({"r": r, "n": len(v), "falls": len(drops), "quarantined": sum(bad),
                     "worst_ratio": float((v[drops + 1] / np.maximum(v[drops], 1)).min()) if len(drops) else 1.0,
                     "first": v[0], "max_pos": int(v.argmax()), "last": v[-1]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cub, country, measure = sys.argv[1:4]
    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    t = time.perf_counter()
    df = audit._series(audit._store(), cat, cub, cat["measures"][measure]["iri"], country)
    df["x"] = pd.to_numeric(df["v"], errors="coerce")
    df = df.dropna(subset=["x"]).sort_values("x").drop_duplicates("o", keep="last")
    print(f"{len(df):,} values in {time.perf_counter() - t:.0f} s")
    p = profile(df)
    print(f"series: {len(p)}, with any fall: {(p['falls'] > 0).sum()}, falls: {p['falls'].sum()}, "
          f"values quarantined by the rule: {p['quarantined'].sum()} ({p['quarantined'].sum() / len(df):.2%})")
    print("worst fall ratio (new/old) quantiles:", p["worst_ratio"].quantile([0, .01, .05, .25, .5]).round(3).to_dict())
    print("most quarantined series:")
    print(p.sort_values("quarantined", ascending=False).head(8).to_string())
    df.to_parquet(f"data/cache/series_{cub}_{country.replace(' ', '_')}_{measure}.parquet")
