"""Yahoo time-matched comparison, Table 1 and the Yahoo panel of Figure 1.

Requires `scripts/10_forward_screen.py`. Positions use equal-dollar legs,
the ±1 band and a two-observation lag on 4,944 dates.

  uv run python scripts/11_forward_matched.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "forward"
TRAIN, TEST, LAG = 257, 21, 2
N_PAIRS = 21
N_DATES = 4944
MIN_MATCHES = 40
FEES = (0, 1, 2, 5)
BASELINE_BP = 2


def window_map(n_days: int) -> tuple[np.ndarray, int]:
    wid = np.full(n_days, -1, dtype=int)
    k = 0
    for i in range(TRAIN, n_days - TEST + 1, TEST):
        wid[i : i + TEST] = k
        k += 1
    return wid, k


def sel_to_daymask(sel: np.ndarray, wid: np.ndarray) -> np.ndarray:
    pad = np.concatenate([sel, np.zeros((sel.shape[0], 1), dtype=bool)], axis=1)
    return pad[:, wid]


def positions(raw: np.ndarray, gates: np.ndarray | None, wid: np.ndarray, shift: int = 0) -> np.ndarray:
    if gates is not None:
        mask = sel_to_daymask(np.roll(gates, shift, axis=1), wid)
        raw = raw * mask
    out = np.zeros_like(raw)
    out[:, LAG:] = raw[:, :-LAG]
    return out


def priced(weights: np.ndarray, returns: np.ndarray, fee_bp: float = BASELINE_BP) -> np.ndarray:
    turnover = np.abs(np.diff(weights, axis=1, prepend=0.0))
    return (weights * returns - (fee_bp / 20000.0) * turnover).mean(axis=0)


def sharpe_ann(x: np.ndarray) -> float:
    sd = float(np.std(x, ddof=1))
    return float(np.sqrt(252.0) * np.mean(x) / sd) if sd else float("nan")


def two_sided_p(null: np.ndarray, observed: float) -> float:
    good = null[np.isfinite(null)]
    if not len(good) or not np.isfinite(observed):
        return float("nan")
    denom = len(good) + 1.0
    right = (1.0 + np.sum(good >= observed)) / denom
    left = (1.0 + np.sum(good <= observed)) / denom
    return float(min(1.0, 2.0 * min(right, left)))


def load_forward() -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    needed = ["zscore.csv", "returns.csv", "gates.csv"]
    missing = [name for name in needed if not (OUT / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing " + ", ".join(missing) + ". Run: uv run python scripts/10_forward_screen.py"
        )
    z_df = pd.read_csv(OUT / "zscore.csv", index_col=0, parse_dates=True)
    r_df = pd.read_csv(OUT / "returns.csv", index_col=0, parse_dates=True)
    g_df = pd.read_csv(OUT / "gates.csv", index_col=0)
    if len(z_df) != N_DATES or list(z_df.columns) != list(r_df.columns):
        raise ValueError("Forward panels are not aligned")
    z = z_df.to_numpy(dtype=float).T
    returns = np.nan_to_num(r_df.to_numpy(dtype=float).T, nan=0.0)
    gates = g_df.to_numpy(dtype=bool)
    wid, n_win = window_map(len(z_df))
    if gates.shape != (N_PAIRS, n_win):
        raise ValueError(f"Unexpected gate shape {gates.shape}")
    if not np.isfinite(z[:, wid >= 0]).all() or not np.isnan(z[:, wid < 0]).all():
        raise ValueError("Z-scores must be finite on test days and missing elsewhere")
    raw = np.select([z > 1, z < -1], [-1.0, 1.0], default=0.0)
    return z_df.index, raw, gates, wid, returns


def match(raw: np.ndarray, gates: np.ndarray, wid: np.ndarray) -> pd.DataFrame:
    counts = []
    seen = set()
    for shift in range(gates.shape[1]):
        key = np.packbits(np.roll(gates, shift, axis=1)).tobytes()
        if key in seen:
            continue
        seen.add(key)
        counts.append((shift, int(np.count_nonzero(positions(raw, gates, wid, shift)))))
    info = pd.DataFrame(counts, columns=["shift", "pair_days"])
    observed = int(info.pair_days.iloc[0])
    if not observed:
        raise ValueError("No invested pair-days")
    info["invested_pct"] = 100 * info.pair_days / raw.size
    info["matched"] = (info["shift"] != 0) & (20 * np.abs(info.pair_days - observed) <= observed)
    return info


def grid(weights: np.ndarray, returns: np.ndarray) -> dict[int, float]:
    return {bp: sharpe_ann(priced(weights, returns, bp)) for bp in FEES}


def figure(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 3.4), layout="constrained")
    ax.plot(
        table.fee_bp,
        table.screen - table.unscreened,
        color="#226073",
        marker="o",
        lw=1.9,
        markersize=5,
        label="Versus unscreened rule",
    )
    ax.plot(
        table.fee_bp,
        table.gap,
        color="#9b451c",
        marker="s",
        linestyle="--",
        lw=1.9,
        markersize=5,
        label="Versus matched median",
    )
    ax.set(
        title="Yahoo",
        xticks=list(FEES),
        ylim=(0.10, 0.38),
        yticks=np.arange(0.10, 0.36, 0.05),
        xlabel="Round-trip charge (bp)",
        ylabel="Annualized Sharpe difference",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d7dfe2", lw=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUT / "figure_1_yahoo.png", dpi=350)
    plt.close(fig)


def main() -> None:
    dates, raw, gates, wid, returns = load_forward()
    screen_w = positions(raw, gates, wid)
    open_w = positions(raw, None, wid)
    screen_sr = sharpe_ann(priced(screen_w, returns))
    open_sr = sharpe_ann(priced(open_w, returns))
    invested = int(np.count_nonzero(screen_w))
    invested_pct = 100 * invested / screen_w.size
    info = match(raw, gates, wid)
    info.to_csv(OUT / "matches.csv", index=False)
    controls = info.loc[info.matched].copy()
    if len(controls) < MIN_MATCHES:
        raise SystemExit("STOP: fewer than 40 matched shifts. No scoring or change to tolerance.")
    scores = np.array(
        [sharpe_ann(priced(positions(raw, gates, wid, int(k)), returns)) for k in controls["shift"]]
    )
    if not np.isfinite(scores).all():
        raise ValueError("Undefined control Sharpe")
    controls = controls.assign(sharpe=scores)
    controls.to_csv(OUT / "controls.csv", index=False)
    median = float(np.median(scores))
    at_least = int((scores >= screen_sr).sum())
    rank = two_sided_p(scores, screen_sr)
    selection = pd.DataFrame(
        [
            dict(
                source="yahoo",
                n_dates=len(dates),
                admissions=int(gates.sum()),
                observed_days=invested,
                screen_invested_pct=invested_pct,
                unscreened_invested_pct=100 * np.count_nonzero(open_w) / open_w.size,
                screen_sharpe=screen_sr,
                unscreened_sharpe=open_sr,
                matches=len(controls),
                min_pct=float(controls.invested_pct.min()),
                max_pct=float(controls.invested_pct.max()),
                median=median,
                gap=screen_sr - median,
                at_least=at_least,
                rank=rank,
            )
        ]
    )
    selection.to_csv(OUT / "selection.csv", index=False)

    rows = []
    screen_grid = grid(screen_w, returns)
    open_grid = grid(open_w, returns)
    control_scores = []
    for shift in controls["shift"]:
        control_scores.append(grid(positions(raw, gates, wid, int(shift)), returns))
    score_df = pd.DataFrame(control_scores, columns=list(FEES))
    np.testing.assert_allclose(score_df[BASELINE_BP], scores, atol=1e-12, rtol=0)
    for bp in FEES:
        observed = screen_grid[bp]
        null = score_df[bp].to_numpy()
        med = float(np.median(null))
        rows.append(
            dict(
                source="yahoo",
                fee_bp=bp,
                n_dates=len(dates),
                matches=len(null),
                screen=observed,
                median=med,
                gap=observed - med,
                unscreened=open_grid[bp],
                at_least=int((null >= observed).sum()),
                rank=two_sided_p(null, observed),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "table1.csv", index=False)
    figure(table)

    print(selection.to_string(index=False), flush=True)
    print(table.to_string(index=False), flush=True)
    checks = {
        "admissions": (int(gates.sum()), 242),
        "invested_days": (invested, 2554),
        "invested_pct": (round(invested_pct, 2), 2.46),
        "screen_sharpe": (round(screen_sr, 3), 0.293),
        "matches": (len(controls), 57),
        "median": (round(median, 3), 0.012),
        "at_least": (at_least, 6),
        "rank": (round(rank, 3), 0.241),
    }
    failed = {k: v for k, v in checks.items() if v[0] != v[1]}
    if failed:
        raise SystemExit(f"STOP: Yahoo rebuild missed published numbers: {failed}")
    print("Yahoo Table 1 and Figure 1 panel rebuilt.", flush=True)


if __name__ == "__main__":
    main()
