# FX cointegration pairs trading

Replication code and short *Finance Research Letters* letter for Landi,
Lemishko & Caicedo-Llano, *Does a Cointegration Filter Help in Forex Pairs Trading?*
(December 2026). The letter uses Bloomberg prices from 1999 to 2026. The
public Yahoo freeze runs from 2007-01-01 to 2025-12-31. Preprint landing page:
[SSRN](https://ssrn.com/abstract=4771108). If the SSRN PDF lags this repository,
treat `paper/letter.pdf` as the current letter, and the frozen parquet and
script `11` as authoritative for the Yahoo replication.

**Manuscript under `paper/`:** `letter.tex` / `letter.pdf`, `Figure_1.png` to
`Figure_4.png`, `highlights.txt` and `refs.bib` (short FRL letter; LaTeX
sources for EM).

Please cite this repository via GitHub **Cite this repository** /
[`CITATION.cff`](CITATION.cff).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.12.

```bash
git clone https://github.com/QuantLandi/fx-cointegration.git
cd fx-cointegration
uv sync
```

Frozen prices are in `data/fx_prices.parquet`. Re-download only if you need a new freeze:

```bash
uv run python scripts/01_download_prices.py
```

## Current letter: Yahoo replication

The letter uses Bloomberg prices, which are licensed and not in this
repository. The same rules can be run on the Yahoo freeze:

```bash
uv run python scripts/11_yahoo_replication.py  # → outputs/yahoo/replication.json, fees.csv
```

The script hashes `data/fx_prices.parquet`, uses the alphabetical forward
Engle–Granger filter, beta-sized legs, arithmetic spot returns, a two-close
lag, and all distinct date shifts. Yahoo has no tomorrow-next rates, so
interest is zero. It stops unless 242 of 4,683 windows are admitted and the
2 bp Sharpes match the locked Yahoo figures.

## Earlier Yahoo checks

Scripts `08`–`10` rebuild the previous Yahoo letter: equal-dollar legs,
log returns, and time-matched gates. They are not the current design.

```bash
uv run python scripts/08_forward_screen.py     # → outputs/forward/screen.csv, zscore.csv, …
uv run python scripts/09_forward_matched.py    # → table1.csv, matches, figure_1_yahoo.png
uv run python scripts/10_forward_risk.py       # → table2.csv
```

`08_forward_screen.py` hashes `data/fx_prices.parquet`, rebuilds the
forward screen and the unscreened forward z-scores, and stops unless
242 of 4,683 windows are admitted. Level ADF tests and the residual
Engle–Granger regression both choose lags by AIC, as already used in
`scripts/02_backtest.py`. The MacKinnon 5% cutoff is evaluated at 256
residual observations, about −3.3601.

`09_forward_matched.py` lags positions by two observations, charges the
round-trip fee on pair notional, and keeps joint circular shifts whose
invested pair-days lie within 5% of the screen. It writes the Yahoo rows
of Table 1 at 0, 1, 2 and 5 bp and the Yahoo panel of Figure 1.
`10_forward_risk.py` writes the Yahoo rows of Table 2, including screened
volatility 1.133%.

These scripts reproduce only the Yahoo freeze. Bloomberg Generic
construction is described in the letter and uses licensed prices that
are **not redistributed** in this repository. A reader cannot rebuild
the Bloomberg rows from `data/fx_prices.parquet`.

**Runtime:** the forward screen takes a few minutes. The matched and
risk scripts are quick once `outputs/forward/` exists.

## Earlier pipeline

Scripts `02`–`07` remain from the previous deposit. They are not required
to rebuild the current letter's Yahoo checks.

From the repo root:

```bash
uv run python scripts/02_backtest.py --clear-panels           # EG → outputs/coint/
uv run python scripts/02_backtest.py --simple --clear-panels  # → outputs/simple/
uv run python scripts/03_compare_strategies.py               # → outputs/compare/
uv run python scripts/04_portfolio_tables.py                 # → outputs/paper/tables|portfolio
uv run python scripts/05_plot_figures.py                     # → outputs/paper/figures/
uv run python scripts/06_per_trade_1pct_vol.py --target-vol 0.03  # companion 3% vol per live pair
uv run python scripts/07_delta_sharpe_bootstrap.py            # portfolio ΔSharpe / ΔSortino inference
```

`04_portfolio_tables.py` also refreshes pair `metrics.csv` from existing panels
(including the `{0,1,2,5}` bp cost grid), so you need not re-run EG just for
metrics/portfolio tables. `07_delta_sharpe_bootstrap.py` reads those same panels
and writes `outputs/paper/tables/tables_delta_sharpe_bootstrap.csv` (no `02` re-run).

**Runtime:** full `02`–`07` on a laptop is typically on the order of **tens of
minutes** (Engle–Granger filters dominate; `--simple` is faster). Steps `03`–`07`
are quick once panels exist.

## Data

Daily Yahoo Finance FX spots, 2007-01-01 to 2025-12-31, seven USD crosses
(AUD, CAD, CHF, EUR, GBP, JPY, NZD), all quoted as XXXUSD.

## Method (sketch)

The current letter, rebuilt on Yahoo by script `11`:

1. Order the currencies alphabetically. In each 257-day training window,
   regress the first log price on a constant and the second. Both log
   levels must first fail to reject a unit root at 5% (ADF with a
   constant; lags by AIC, as in `scripts/02_backtest.py`). The residual
   Engle–Granger test uses that same forward regression, AIC lags, and
   the MacKinnon 5% critical value (about −3.3601). This gate admits
   242 of 4,683 Yahoo windows.
2. Every schedule uses the same forward spread and z-score. Eligible
   windows trade +1 below −1, −1 above +1, and 0 otherwise. Positions
   are lagged two observations, including across windows.
3. Pair returns use one dollar on the first leg and beta dollars on the
   second. Spot returns are arithmetic. The book is the average of the
   21 pairs, including flat days. Sharpe uses the sample standard
   deviation and 252-day annualization. Yahoo has no interest rates.

Scripts `02`–`07` keep the earlier pipeline:

1. For each **undirected** pair (21 = C(7,2), alphabetical legs) and rolling
   train/test window, run an Engle–Granger–style **tradability filter**: both
   OLS orientations are tested; among passes, keep the clearer residual ADF
   (more negative t-stat) and map the hedge into `log_1 − β·log_2`.
   Level ADF tests stay ordinary (both legs must look I(1)). The residual
   stage uses an ordinary ADF *p*-cutoff of 0.05. Under this rule the
   filter accepts 917/4683 training windows (19.6%).
2. If the filter passes, form that spread and standardize with train mean/SD for an
   OOS z-score.
3. Trade when |z| exceeds a threshold (long spread if z < −z*, short if z > z*).
   Signals are lagged two days.
4. Strategy return = signal × (r₁ − r₂) (**equal notional**).
   Annualized Sharpe uses **all calendar days** (flat days as 0),
   so volatility is diluted when often out of market. Metrics `trades` = days
   with nonzero signal, not round-trips.
5. **Transaction costs:** round-trip κ bp of pair notional charged as
   `(κ/1e4)·|Δsignal|/2` (open/close = κ/2 each; flip = κ). Grid
   `{0, 1, 2, 5}` bp; headline **κ = 2**. Panels store gross returns; costs are
   applied when building metrics and portfolio tables.
6. **Paper portfolio:** sum the 21 pair daily returns, divide by 21. Main tables
   are **unlevered** and report **invested fraction** (mean live pairs / 21) and
   **active days** (share of dates with at least one live pair) from `signal.csv`.
   A companion table sizes **each live pair** to **3% annualized vol** from
   train-window std of the spread return (same *L* for EG and simple; book =
   **sum** of pair PnLs, not 1/21). Cumulative-return figures scale the EG path
   to **equal ex-post daily vol** vs simple (visuals only). Sortino uses the std
   of strictly negative daily returns; Calmar = ann return / |max DD|.

**Paper subset:** train=257, test=21, z* ∈ {1, 2, 3}, 21 undirected pairs,
cost κ ∈ {0, 1, 2, 5} bp (baseline 2). Simple benchmark: `--simple` (no EG gate).

## Outputs

```text
outputs/
  forward/                       # current letter: Yahoo forward screen, Table 1/2, Figure 1 panel
  coint/                         # earlier EG filter
    metrics.csv (+ .meta.json)   # rows × z × cost_bp; panels are gross
    panels/{leg1}_{leg2}/        # prices, returns, spread, zscore, signal, …
  simple/
    metrics.csv (+ .meta.json)
    panels/{leg1}_{leg2}/
  compare/
    metrics.csv                  # EG vs simple join (ΔSharpe), keyed by cost_bp
  paper/
    tables/                      # unlevered / occupancy / 3% live-pair vol / cost-sensitivity CSVs
    portfolio/                   # daily / cumulative series at baseline κ=2
    figures/                     # fig01–fig05
```

Under EG, `spread` / `zscore` are NaN outside Engle–Granger-pass OOS blocks.
Under `--simple`, almost all OOS blocks are filled (NaN only before the first
window or if train std is zero). Strategy return panels are **gross** (zero cost);
flat days are 0. Net returns apply `(κ/1e4)·|Δsignal|/2` in metrics and `04`.

`outputs/` and `local/` are gitignored. Optional local checks (JAE table
tolerances, notebook spot checks) live under `local/`.

The current letter figures are `paper/Figure_1.png` to `paper/Figure_4.png`.
Earlier pipeline figures regenerate under `outputs/paper/figures`
(gitignored `outputs/`).

## License

- **Code, scripts, `pyproject.toml`, `uv.lock`, and `data/`:** [MIT](LICENSE)
- **Manuscript assets under `paper/`** (LaTeX source, PDF, figures, bibliography):
  [CC BY 4.0](paper/LICENSE)

The frozen parquet in `data/` is a derived replication sample built from Yahoo
Finance FX spots; underlying Yahoo quotes remain subject to Yahoo’s terms of use.
