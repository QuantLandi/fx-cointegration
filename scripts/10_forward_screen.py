"""Rebuild the forward-only screen and unscreened z-scores from the Yahoo freeze.

Reads only `data/fx_prices.parquet`. Writes `outputs/forward/`.

The current letter uses the alphabetical forward regression for every schedule.
Eligibility is a separate gate: both log levels must fail to reject a unit root,
then the forward Engle–Granger statistic must clear the MacKinnon 5% cutoff.
Lags are chosen by AIC, as already documented in `scripts/02_backtest.py`.

  uv run python scripts/10_forward_screen.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import CollinearityWarning
from statsmodels.tsa.adfvalues import mackinnoncrit

ROOT = Path(__file__).resolve().parents[1]
PRICES_PATH = ROOT / "data" / "fx_prices.parquet"
OUT = ROOT / "outputs" / "forward"
TRAIN, TEST = 257, 21
N_PAIRS = 21
N_DATES = 4944
N_WINDOWS = 4683
N_ADMITTED = 242
YAHOO_HASH = "3430355c8eb48a03e93d98773e7c4b3d82b3b8da55fedbc961bf6c6fd6ca48a8"


def _load_module(name: str, filename: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_prices() -> pd.DataFrame:
    if not PRICES_PATH.exists():
        raise FileNotFoundError(f"Missing {PRICES_PATH.relative_to(ROOT).as_posix()}")
    digest = sha256(PRICES_PATH)
    if digest != YAHOO_HASH:
        raise ValueError(f"Yahoo freeze changed: {digest}")
    prices = pd.read_parquet(PRICES_PATH)
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    if prices.shape != (N_DATES, 7):
        raise ValueError(f"Unexpected freeze shape {prices.shape}")
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("Yahoo dates are not unique and increasing")
    return prices


def pair_names(bt) -> list[str]:
    return [f"{bt.leg_code(a)}_{bt.leg_code(b)}" for a, b in bt.undirected_pairs()]


def forward_screen(prices: pd.DataFrame, bt) -> pd.DataFrame:
    """Forward Engle–Granger gate. AIC lags; MacKinnon 5% cutoff at TRAIN-1."""
    logs = np.log(prices)
    cutoff = float(mackinnoncrit(N=2, regression="c", nobs=TRAIN - 1)[1])
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=CollinearityWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for i in range(TRAIN, len(logs) - TEST + 1, TEST):
            frame = logs.iloc[i - TRAIN : i]
            # adfuller defaults: regression='c', autolag='AIC'.
            ok = {c: bt.adfuller(frame[c])[1] > bt.LEVEL_ADF_PMIN for c in frame}
            for a, b in bt.undirected_pairs():
                level = ok[a] and ok[b]
                fwd = False
                if level:
                    stat = bt.coint(frame[a], frame[b], trend="c", autolag="aic")[0]
                    fwd = bool(stat <= cutoff)
                rows.append((bt.leg_code(a) + "_" + bt.leg_code(b), i, level, fwd))
    screen = pd.DataFrame(rows, columns=["pair", "start", "level", "fwd"])
    if len(screen) != N_WINDOWS:
        raise ValueError(f"Expected {N_WINDOWS} windows, found {len(screen)}")
    print(
        f"Cutoff {cutoff:.6f}; windows {len(screen)}; "
        f"level {int(screen.level.sum())}; forward {int(screen.fwd.sum())}",
        flush=True,
    )
    return screen


def unscreened_zscores(prices: pd.DataFrame, bt) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forward OLS z-scores in every complete window; pair log-return spreads."""
    names = pair_names(bt)
    z_cols = {}
    r_cols = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=CollinearityWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for done, (a, b) in enumerate(bt.undirected_pairs(), start=1):
            name = bt.leg_code(a) + "_" + bt.leg_code(b)
            print(f"[{done}/{N_PAIRS}] unscreened z {name}", flush=True)
            scored, stats = bt.compute_zscores(
                bt.load_pair(prices, a, b),
                TRAIN,
                TEST,
                require_coint=False,
            )
            if stats["skipped_std"]:
                raise ValueError(f"{name}: {stats['skipped_std']} windows skipped for std")
            z_cols[name] = scored["zscore"]
            r_cols[name] = scored["return_1"] - scored["return_2"]
    zscores = pd.DataFrame(z_cols, index=prices.index)
    returns = pd.DataFrame(r_cols, index=prices.index)
    if list(zscores.columns) != names:
        raise ValueError("Pair order changed")
    return zscores, returns


def main() -> None:
    bt = _load_module("backtest", "02_backtest.py")
    if bt.PAPER_WINDOW != (TRAIN, TEST):
        raise ValueError("Window lengths drifted from the locked 257/21 design")
    prices = load_prices()
    screen = forward_screen(prices, bt)
    if int(screen.fwd.sum()) != N_ADMITTED:
        raise SystemExit(
            f"STOP: forward admissions {int(screen.fwd.sum())} != {N_ADMITTED}. "
            "Do not change the letter claim."
        )
    zscores, returns = unscreened_zscores(prices, bt)
    names = pair_names(bt)
    starts = list(range(TRAIN, len(prices) - TEST + 1, TEST))
    gates = (
        screen.pivot(index="pair", columns="start", values="fwd")
        .loc[names, starts]
        .astype(bool)
    )
    if gates.shape != (N_PAIRS, len(starts)):
        raise ValueError(f"Gate shape {gates.shape}")
    OUT.mkdir(parents=True, exist_ok=True)
    screen.to_csv(OUT / "screen.csv", index=False)
    zscores.to_csv(OUT / "zscore.csv", index_label="date")
    returns.to_csv(OUT / "returns.csv", index_label="date")
    gates.to_csv(OUT / "gates.csv", index_label="pair")
    print(f"Saved {OUT.relative_to(ROOT).as_posix()}/screen.csv, zscore.csv, returns.csv, gates.csv")


if __name__ == "__main__":
    main()
