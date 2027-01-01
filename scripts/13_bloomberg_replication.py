"""Rebuild the FX letter and paired Sharpe intervals offline from a BGN snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib import import_module
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

bootstrap = import_module("07_delta_sharpe_bootstrap")
strategy = import_module("11_yahoo_replication")
bgn = import_module("12_bloomberg_download")


def inputs(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["parameters"] != bgn.PARAMETERS:
        raise ValueError("Unexpected historical request parameters")
    for name in ("raw_spot.parquet", "raw_tn.parquet", "reference.json"):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != manifest["sha256"][name]:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
    refs = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
    spot = pd.read_parquet(folder / "raw_spot.parquet", columns=["PX_LAST"])
    tn = pd.read_parquet(folder / "raw_tn.parquet", columns=["PX_LAST"])
    prices, carry = {}, {}
    dates = pd.bdate_range("1999-01-01", "2026-12-31")
    for c in bgn.CURRENCIES:
        symbol, swap = bgn.SPOT[c], bgn.TN[c]
        scale = int(refs[swap]["FWD_SCALE"])
        if scale != (2 if c == "JPY" else 4):
            raise ValueError(f"Unexpected forward point scale: {swap}")
        s = spot.xs(symbol, level=0)["PX_LAST"].reindex(dates)
        points = tn.xs(swap, level=0)["PX_LAST"].reindex(dates).ffill()
        f = s + points / 10**scale
        if not np.isfinite(s).all() or (s <= 0).any() or (f <= 0).any():
            raise ValueError(f"Incomplete or invalid BGN prices: {c}")
        # Points are in the original quote convention. Invert only after adding them.
        if c in bgn.INVERSE:
            s, f = 1.0 / s, 1.0 / f
        prices[c + "USD"] = s
        carry[c + "USD"] = s / f - 1.0
    return pd.DataFrame(prices), pd.DataFrame(carry).shift(1)


def portfolios(prices, carry):
    names, z, beta, gates, log1, log2 = strategy.build_panels(prices, strategy.load_backtest())
    pairs = list(combinations(prices.columns, 2))
    wid, _ = strategy.window_map(len(prices))
    raw = np.select([z > 1, z < -1], [-1.0, 1.0], default=0.0)
    eligible = strategy.daymask(gates, wid, 0)
    # No position may earn a return using an unavailable implementation-close quote.
    c1 = carry[[a for a, _ in pairs]].to_numpy().T
    c2 = carry[[b for _, b in pairs]].to_numpy().T
    lag = strategy.LAG
    if np.any((raw[:, :-lag] != 0) & ~np.isfinite(c1[:, lag:] + c2[:, lag:])):
        raise ValueError("Missing tomorrow-next quote on a held pair-day")
    r1 = np.expm1(log1) + np.nan_to_num(c1)
    r2 = np.expm1(log2) + np.nan_to_num(c2)
    daily = pd.DataFrame(index=prices.index)
    summary = {"dates": len(prices), "pair_windows": gates.size, "admissions": int(gates.sum())}
    pair_sharpes = {}
    for label, signal in (("filter", raw * eligible), ("always", raw)):
        for fee in strategy.FEES:
            net, days = strategy.pair_net(signal, beta, r1, r2, fee)
            daily[f"{label}_{fee:g}"] = net.mean(axis=0)
            if fee == 2:
                book = daily[f"{label}_2"].to_numpy()
                vol = book.std(ddof=1) * np.sqrt(252)
                summary[label] = {
                    "holding_pct": 100 * days / raw.size,
                    "annual_charge_bp": float(252e4 * (daily[f"{label}_0"] - book).mean()),
                    "unscaled": strategy.metrics(book),
                    "equal_vol": strategy.metrics(book * (strategy.TARGET / vol)),
                }
                pair_sharpes[label] = [strategy.sharpe_ann(pair) for pair in net]
    pair_table = pd.DataFrame(pair_sharpes, index=names)
    summary["filter_higher_pairs"] = int((pair_table["filter"] > pair_table["always"]).sum())
    return daily, summary, pair_table


def table3(daily: pd.DataFrame) -> pd.DataFrame:
    if not daily.index.is_unique or not daily.index.is_monotonic_increasing:
        raise ValueError("Portfolio dates must be unique and ordered")
    if not np.isfinite(daily.to_numpy()).all():
        raise ValueError("Nonfinite daily portfolio returns")
    rows = []
    for fee in strategy.FEES:
        # The same seed also keeps the resampled calendar fixed across fee scenarios.
        filtered = daily[f"filter_{fee:g}"].to_numpy()
        always = daily[f"always_{fee:g}"].to_numpy()
        stats = bootstrap.bootstrap_cell(
            filtered, always, block=strategy.TEST, n_boot=bootstrap.N_BOOT,
            bandwidth=bootstrap.nw_bandwidth(len(daily)), seed=bootstrap.SEED,
        )
        gap = next(row for row in stats if row["stat"] == "delta_sharpe")
        row = {
            "fee_bp": fee, "filter": gap["eg"], "always": gap["simple"], "gap": gap["point"],
            "ci_low": gap["ci95_studentized_lo"], "ci_high": gap["ci95_studentized_hi"],
            "p_two_sided": gap["p_boot_studentized"], "hac_se": gap["hac_se"],
            "hac_lags": gap["hac_bandwidth"], "block": gap["block"],
            "draws": gap["n_boot"], "seed": bootstrap.SEED,
        }
        if not np.isfinite(list(row.values())).all():
            raise ValueError(f"Undefined inference at {fee:g} bp")
        rows.append(row)
        print(f"Completed {fee:g} bp", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("results", type=Path, help="New private directory outside the repository")
    args = parser.parse_args()
    dest = args.results.resolve()
    if dest.is_relative_to(bgn.ROOT) or dest.is_relative_to(args.snapshot.resolve()) or dest.exists():
        parser.error("Use a new results directory outside the repository and snapshot")
    daily, summary, pairs = portfolios(*inputs(args.snapshot))
    table = table3(daily)
    dest.mkdir(parents=True, exist_ok=False)
    table.to_csv(dest / "table3.csv", index=False)
    daily.to_csv(dest / "daily.csv", index_label="date")
    pairs.to_csv(dest / "pairs_2bp.csv", index_label="pair")
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
