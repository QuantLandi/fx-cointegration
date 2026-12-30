"""Yahoo 1% portfolio risk target, Table 2 screened and unscreened rows.

Requires `scripts/08_forward_screen.py`. Sizing uses 252 unscaled gross
portfolio returns through t-2. The multiplier is capped at 3.

  uv run python scripts/10_forward_risk.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "forward"
LOOKBACK = 252
TARGET = 0.01
CAP = 3.0
BASELINE_BP = 2


def _load_module(name: str, filename: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def size(base: np.ndarray, returns: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    first = 257 + lag
    start = first + LOOKBACK + lag - 1
    gross = (base * returns).mean(axis=0)
    windows = np.lib.stride_tricks.sliding_window_view(gross[first:-lag], LOOKBACK)
    forecast = windows.std(axis=1, ddof=1) * np.sqrt(252)
    mult = TARGET / np.maximum(forecast, TARGET / CAP)
    if len(mult) != base.shape[1] - start or not np.isfinite(mult).all():
        raise ValueError("Risk-target multiplier length or values are invalid")
    return base[:, start:] * mult, mult


def summarize(label: str, dates, base: np.ndarray, returns: np.ndarray, matched) -> dict:
    lag = matched.LAG
    start = 257 + lag + LOOKBACK + lag - 1
    scaled, mult = size(base, returns, lag)
    sample = returns[:, start:]
    net = matched.priced(scaled, sample, BASELINE_BP)
    change = np.abs(np.diff(scaled, axis=1, prepend=0.0)).mean(axis=0)
    vol = float(net.std(ddof=1) * np.sqrt(252))
    notional = 2 * np.abs(scaled).mean(axis=0)
    return dict(
        source="yahoo",
        rule=label,
        start=str(dates[start].date()),
        end=str(dates[-1].date()),
        n=len(net),
        ann_net_pct=25200 * float(net.mean()),
        vol_pct=100 * vol,
        sharpe=matched.sharpe_ann(net),
        mean_multiplier=float(mult.mean()),
        peak_multiplier=float(mult.max()),
        cap_pct=100 * float(np.isclose(mult, CAP).mean()),
        mean_gross=float(notional.mean()),
        peak_gross=float(notional.max()),
        ann_one_way_turnover=252 * float(change.mean()),
        ann_cost_bp=252 * float(change.mean()),
    )


def main() -> None:
    matched = _load_module("forward_matched", "09_forward_matched.py")
    dates, raw, gates, wid, returns = matched.load_forward()
    rows = []
    for label, mask in (("screen", gates), ("unscreened", None)):
        base = matched.positions(raw, mask, wid)
        rows.append(summarize(label, dates, base, returns, matched))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "table2.csv", index=False)
    print(table.to_string(index=False), flush=True)
    screened = table.loc[table.rule == "screen"].iloc[0]
    unscreened = table.loc[table.rule == "unscreened"].iloc[0]
    checks = {
        "n": (int(screened.n), 4432),
        "start": (screened.start, "2008-12-25"),
        "end": (screened.end, "2025-12-31"),
        "screen_vol": (round(float(screened.vol_pct), 3), 1.133),
        "unscreen_vol": (round(float(unscreened.vol_pct), 3), 1.048),
        "screen_sharpe": (round(float(screened.sharpe), 3), 0.241),
        "unscreen_sharpe": (round(float(unscreened.sharpe), 3), 0.197),
    }
    failed = {k: v for k, v in checks.items() if v[0] != v[1]}
    if failed:
        raise SystemExit(f"STOP: Yahoo risk rebuild missed published numbers: {failed}")
    print("Yahoo Table 2 rows rebuilt.", flush=True)


if __name__ == "__main__":
    main()
