"""Public Yahoo illustration, not a reproduction of the Bloomberg results.

Reads only `data/fx_prices.parquet`. Writes `outputs/yahoo/`.

Same filter, windows, beta sizing, arithmetic spot returns, two-close lag
and flat fees as the letter. Date shifts are a separate diagnostic. Yahoo
has no tomorrow-next rates, so interest is zero. Dates: 2007-01-01 to 2025-12-31.

  uv run python scripts/11_yahoo_replication.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import CollinearityWarning
from statsmodels.tsa.adfvalues import mackinnoncrit

ROOT = Path(__file__).resolve().parents[1]
PRICES_PATH = ROOT / "data" / "fx_prices.parquet"
OUT = ROOT / "outputs" / "yahoo"
TRAIN, TEST, LAG = 257, 21, 2
LEVEL_PMIN = 0.05
FEES = (0.0, 1.0, 2.0, 5.0)
TARGET = 0.01
N_DATES = 4944
N_ADMITTED = 242
YAHOO_HASH = "3430355c8eb48a03e93d98773e7c4b3d82b3b8da55fedbc961bf6c6fd6ca48a8"
COLS = ["AUDUSD", "CADUSD", "CHFUSD", "EURUSD", "GBPUSD", "JPYUSD", "NZDUSD"]
LOCKED_2BP = {
    "filter": 0.09321154340541926,
    "always": -0.01573324693241954,
    "median_shift": 0.02731590160958086,
    "at_least": 91,
}


def load_backtest():
    path = ROOT / "scripts" / "02_backtest.py"
    spec = importlib.util.spec_from_file_location("backtest", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_prices() -> pd.DataFrame:
    if not PRICES_PATH.exists():
        raise FileNotFoundError(f"Missing {PRICES_PATH.relative_to(ROOT).as_posix()}")
    digest = hashlib.sha256(PRICES_PATH.read_bytes()).hexdigest()
    if digest != YAHOO_HASH:
        raise ValueError(f"Yahoo freeze changed: {digest}")
    prices = pd.read_parquet(PRICES_PATH)
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    if list(prices.columns) != COLS:
        raise ValueError(list(prices.columns))
    if prices.shape != (N_DATES, 7):
        raise ValueError(f"Unexpected freeze shape {prices.shape}")
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("Yahoo dates are not unique and increasing")
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError("Incomplete Yahoo spot panel")
    return prices


def window_map(n_days: int) -> tuple[np.ndarray, int]:
    wid = np.full(n_days, -1, dtype=int)
    k = 0
    for i in range(TRAIN, n_days - TEST + 1, TEST):
        wid[i : i + TEST] = k
        k += 1
    return wid, k


def build_panels(prices: pd.DataFrame, bt):
    logs = np.log(prices)
    rets = logs.diff()
    pairs = list(combinations(prices.columns, 2))
    names = [f"{a[:-3].lower()}_{b[:-3].lower()}" for a, b in pairs]
    n = len(prices)
    wid, n_win = window_map(n)
    cutoff = float(mackinnoncrit(N=2, regression="c", nobs=TRAIN - 1)[1])
    z = np.full((len(pairs), n), np.nan)
    beta = np.full((len(pairs), n), np.nan)
    gates = np.zeros((len(pairs), n_win), dtype=bool)
    r1 = np.nan_to_num(np.column_stack([rets[a].to_numpy(dtype=float) for a, _ in pairs]).T, nan=0.0)
    r2 = np.nan_to_num(np.column_stack([rets[b].to_numpy(dtype=float) for _, b in pairs]).T, nan=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=CollinearityWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for w, i in enumerate(range(TRAIN, n - TEST + 1, TEST)):
            frame = logs.iloc[i - TRAIN : i]
            ok = {c: bt.adfuller(frame[c])[1] > LEVEL_PMIN for c in frame}
            for j, (a, b) in enumerate(pairs):
                fit = sm.OLS(frame[a], sm.add_constant(frame[b])).fit()
                slope = float(fit.params.iloc[1])
                train_spread = frame[a] - slope * frame[b]
                std = float(train_spread.std())
                if not np.isfinite(std) or std == 0.0:
                    raise ValueError(f"{names[j]} window {w}: invalid training std")
                test = logs.iloc[i : i + TEST]
                spread = test[a] - slope * test[b]
                z[j, i : i + TEST] = ((spread - float(train_spread.mean())) / std).to_numpy()
                beta[j, i : i + TEST] = slope
                if ok[a] and ok[b]:
                    stat = bt.coint(frame[a], frame[b], trend="c", autolag="aic")[0]
                    gates[j, w] = bool(stat <= cutoff)
            if (w + 1) % 20 == 0 or w + 1 == n_win:
                print(f"windows {w + 1}/{n_win}; admissions {int(gates[:, : w + 1].sum())}", flush=True)
    if not np.isfinite(z[:, wid >= 0]).all():
        raise ValueError("Missing z-score on a test day")
    return names, z, beta, gates, r1, r2


def daymask(gates: np.ndarray, wid: np.ndarray, shift: int) -> np.ndarray:
    rolled = np.roll(gates, shift, axis=1)
    pad = np.concatenate([rolled, np.zeros((rolled.shape[0], 1), dtype=bool)], axis=1)
    return pad[:, wid]


def sharpe_ann(x: np.ndarray) -> float:
    sd = float(np.std(x, ddof=1))
    return float(np.sqrt(252.0) * np.mean(x) / sd) if sd else float("nan")


def max_drawdown(wealth: np.ndarray) -> float:
    peak = np.maximum.accumulate(wealth)
    return float(np.max(1.0 - wealth / peak))


def metrics(returns: np.ndarray) -> dict[str, float]:
    wealth = np.cumprod(1.0 + returns)
    mean = float(np.mean(returns))
    sd = float(np.std(returns, ddof=1))
    return {
        "annual_return_mean": 252.0 * mean,
        "annual_vol": sd * np.sqrt(252.0),
        "annual_sharpe": float(np.sqrt(252.0) * mean / sd) if sd else float("nan"),
        "max_drawdown": max_drawdown(wealth),
        "end_wealth": float(wealth[-1]),
    }


def pair_net(raw, beta, r1, r2, fee_bp):
    w1 = np.zeros_like(raw)
    w1[:, LAG:] = raw[:, :-LAG]
    w2 = np.zeros_like(raw)
    lagged_short = -raw * np.where(np.isfinite(beta), beta, 0.0)
    w2[:, LAG:] = lagged_short[:, :-LAG]
    gross = w1 * r1 + w2 * r2
    turn = np.abs(np.diff(w1, axis=1, prepend=0.0)) + np.abs(np.diff(w2, axis=1, prepend=0.0))
    return gross - (fee_bp / 40000.0) * turn, int(np.count_nonzero(w1))


def main() -> None:
    prices = load_prices()
    names, z, beta, gates, r1_log, r2_log = build_panels(prices, load_backtest())
    if int(gates.sum()) != N_ADMITTED:
        raise ValueError(f"Expected {N_ADMITTED} admissions, found {int(gates.sum())}")
    r1, r2 = np.expm1(r1_log), np.expm1(r2_log)
    wid, n_win = window_map(len(prices))
    raw = np.select([z > 1, z < -1], [-1.0, 1.0], default=0.0)

    def run(signal):
        gross_pairs, days = pair_net(signal, beta, r1, r2, 0.0)
        one_pairs, _ = pair_net(signal, beta, r1, r2, 1.0)
        gross = gross_pairs.mean(axis=0)
        return gross, gross - one_pairs.mean(axis=0), days

    always_gross, always_fee, always_days = run(raw)
    seen, shifts, sharpes, days_list = set(), [], [], []
    filter_gross = filter_fee = filter_days = None
    for shift in range(n_win):
        key = np.packbits(np.roll(gates, shift, axis=1)).tobytes()
        if key in seen:
            continue
        seen.add(key)
        gross, fee, days = run(raw * daymask(gates, wid, shift))
        if shift == 0:
            filter_gross, filter_fee, filter_days = gross, fee, days
            continue
        shifts.append(shift)
        days_list.append(days)
        sharpes.append([sharpe_ann(gross - f * fee) for f in FEES])
        if len(shifts) % 40 == 0:
            print(f"shifts {len(shifts)}", flush=True)
    scores = np.array(sharpes)
    if not np.isfinite(scores).all():
        raise ValueError("Undefined Sharpe")

    fee_rows = []
    wealth_rows = []
    for k, fee in enumerate(FEES):
        filt_net = filter_gross - fee * filter_fee
        alw_net = always_gross - fee * always_fee
        filt = sharpe_ann(filt_net)
        alw = sharpe_ann(alw_net)
        med = float(np.median(scores[:, k]))
        fee_rows.append({
            "fee_bp": fee,
            "filter": filt,
            "always": alw,
            "median_shift": med,
            "gap_always": filt - alw,
            "gap_median": filt - med,
            "at_least": int((scores[:, k] >= filt).sum()),
            "filter_charge_bp_year": float(252e4 * fee * filter_fee.mean()),
            "always_charge_bp_year": float(252e4 * fee * always_fee.mean()),
        })
        row = {"fee_bp": fee}
        for name, net in (("filter", filt_net), ("always", alw_net)):
            vol = float(np.std(net, ddof=1) * np.sqrt(252.0))
            row[f"{name}_unscaled"] = metrics(net)
            row[f"{name}_equal_vol"] = metrics(net * (TARGET / vol))
        wealth_rows.append(row)

    base = fee_rows[FEES.index(2.0)]
    np.testing.assert_allclose(
        [base["filter"], base["always"], base["median_shift"]],
        [LOCKED_2BP["filter"], LOCKED_2BP["always"], LOCKED_2BP["median_shift"]],
        atol=1e-10,
    )
    if base["at_least"] != LOCKED_2BP["at_least"]:
        raise ValueError(f"Expected {LOCKED_2BP['at_least']} shifts at least as good, found {base['at_least']}")

    payload = {
        "source": "yahoo",
        "interest": "none",
        "spot_return": "arithmetic",
        "first_date": str(prices.index.min().date()),
        "last_date": str(prices.index.max().date()),
        "n_dates": int(len(prices)),
        "n_windows": int(n_win),
        "pair_windows": int(gates.size),
        "admissions": int(gates.sum()),
        "filter_invested_pct": 100.0 * filter_days / raw.size,
        "always_invested_pct": 100.0 * always_days / raw.size,
        "shift_invested_pct_min": 100.0 * min(days_list) / raw.size,
        "shift_invested_pct_max": 100.0 * max(days_list) / raw.size,
        "n_shifts": len(shifts),
        "fees": fee_rows,
        "wealth": wealth_rows,
        "baseline": base,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "replication.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(fee_rows).to_csv(OUT / "fees.csv", index=False)
    print(json.dumps({k: payload[k] for k in ("admissions", "n_shifts", "baseline")}, indent=2))


if __name__ == "__main__":
    main()
