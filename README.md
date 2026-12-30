# FX cointegration pairs trading

Replication code and short *Finance Research Letters* letter for Lemishko,
Landi & Caicedo-Llano, *Does a Cointegration Filter Help in Forex Pairs Trading?*
(December 2026; frozen sample through 2025-12-31). Preprint landing page:
[SSRN](https://ssrn.com/abstract=4771108). If the SSRN PDF lags this repository,
treat the frozen parquet and scripts `10`–`12` as authoritative for the current
Yahoo numbers.

**Manuscript under `paper/`:** `letter.tex` / `letter.pdf` + `Figure_1.png` (short FRL
letter; LaTeX sources for EM).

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

## Current letter: Yahoo checks

The current letter uses the alphabetical **forward** Engle–Granger gate,
equal-dollar legs, the ±1 band, a two-observation lag, and 4,944 Yahoo
dates. Rebuild those Yahoo exhibits from the frozen parquet:

```bash
uv run python scripts/10_forward_screen.py     # → outputs/forward/screen.csv, zscore.csv, …
uv run python scripts/11_forward_matched.py    # → table1.csv, matches, figure_1_yahoo.png
uv run python scripts/12_forward_risk.py       # → table2.csv
```

`10_forward_screen.py` hashes `data/fx_prices.parquet`, rebuilds the
forward screen and the unscreened forward z-scores, and stops unless
242 of 4,683 windows are admitted. Level ADF tests and the residual
Engle–Granger regression both choose lags by AIC, as already used in
`scripts/02_backtest.py`. The MacKinnon 5% cutoff is evaluated at 256
residual observations, about −3.3601.

`11_forward_matched.py` lags positions by two observations, charges the
round-trip fee on pair notional, and keeps joint circular shifts whose
invested pair-days lie within 5% of the screen. It writes the Yahoo rows
of Table 1 at 0, 1, 2 and 5 bp and the Yahoo panel of Figure 1.
`12_forward_risk.py` writes the Yahoo rows of Table 2, including screened
volatility 1.133%.

These scripts reproduce only the Yahoo freeze. Bloomberg Generic
construction is described in the letter and uses licensed prices that
are **not redistributed** in this repository. A reader cannot rebuild
the Bloomberg rows from `data/fx_prices.parquet`.

**Runtime:** the forward screen takes a few minutes. The matched and
risk scripts are quick once `outputs/forward/` exists.

## Earlier pipeline

Scripts `02`–`09` rebuild the earlier either-direction specification
and its sensitivities. They are not the current letter's primary rule.

From the repo root:

```bash
uv run python scripts/02_backtest.py --clear-panels           # EG (MacKinnon gate) → outputs/coint/
uv run python scripts/02_backtest.py --simple --clear-panels  # → outputs/simple/
uv run python scripts/03_compare_strategies.py               # → outputs/compare/
uv run python scripts/04_portfolio_tables.py                 # → outputs/paper/tables|portfolio
uv run python scripts/05_plot_figures.py                     # → outputs/paper/figures/
uv run python scripts/06_per_trade_1pct_vol.py --target-vol 0.03  # companion 3% vol per live pair
uv run python scripts/07_delta_sharpe_bootstrap.py            # portfolio ΔSharpe / ΔSortino inference
uv run python scripts/08_placebo_occupancy.py                 # filter vs random gates of equal occupancy
uv run python scripts/09_beta_hedge_returns.py                # recover γ; write strategy_return_beta.csv
uv run python scripts/04_portfolio_tables.py --pnl beta       # → outputs/paper_beta/
uv run python scripts/07_delta_sharpe_bootstrap.py --pnl beta
```

The earlier letter's ADF-cutoff sensitivity uses the same scripts
with `--gate adf`, writing to `outputs/coint_adf/` and `outputs/paper_adf/`:

```bash
uv run python scripts/02_backtest.py --gate adf --clear-panels
uv run python scripts/04_portfolio_tables.py --gate adf
uv run python scripts/07_delta_sharpe_bootstrap.py --gate adf
uv run python scripts/08_placebo_occupancy.py --gate adf
```

`04_portfolio_tables.py` also refreshes pair `metrics.csv` from existing panels
(including the `{0,1,2,5}` bp cost grid), so you need not re-run EG just for
metrics/portfolio tables. `07_delta_sharpe_bootstrap.py` reads those same panels
and writes `outputs/paper/tables/tables_delta_sharpe_bootstrap.csv` (no `02` re-run).
`08_placebo_occupancy.py` also reads the panels: it draws random gates that trade
the same number of windows per pair as the EG gate (four schemes, 10,000 draws
each) and writes `outputs/paper/tables/tables_placebo_occupancy.csv`. Run it
after `04`, whose Sharpe ratios it must reproduce before it draws anything.

**Runtime:** full `02`–`08` on a laptop is typically on the order of **tens of
minutes** (Engle–Granger filters dominate; `--simple` is faster). Steps `03`–`07`
are quick once panels exist; `08` takes about 15 minutes per gate.

## Data

Daily Yahoo Finance FX spots, 2007-01-01 to 2025-12-31, seven USD crosses
(AUD, CAD, CHF, EUR, GBP, JPY, NZD), all quoted as XXXUSD.

## Method (sketch)

The current letter, rebuilt by scripts `10`–`12`:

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
3. Pair returns use equal dollar amounts on the two legs. The book is
   the average of the 21 pairs, including flat days. Sharpe uses the
   sample standard deviation and 252-day annualization.

Scripts `02`–`09` keep the earlier either-direction pipeline:

1. For each **undirected** pair (21 = C(7,2), alphabetical legs) and rolling
   train/test window, run an Engle–Granger **cointegration filter**: both
   OLS orientations are tested; among passes, keep the more negative residual
   statistic and map the hedge into `log_1 − β·log_2`.
   Level ADF tests are ordinary (both legs must look I(1)). The residual
   stage compares the Engle–Granger statistic (statsmodels `coint`: constant
   in the cointegrating regression, AIC lag) with the **MacKinnon (2010) 5%
   critical value** for N=2 (≈ −3.36 on 257-day windows). Under this rule the
   filter accepts 339/4683 training windows (7.2%).
   `--gate adf` reruns a looser cutoff (ordinary ADF *p* ≤ 0.05 on the
   residual, ≈ −2.87), which is *not* size-correct because β is estimated. It
   accepts 917/4683 windows (19.6%) and is reported as a sensitivity only.
2. If the filter passes, form that spread and standardize with train mean/SD for an
   OOS z-score.
3. Trade when |z| exceeds a threshold (long spread if z < −z*, short if z > z*).
   Signals are lagged two days.
4. Strategy return = signal × (r₁ − r₂) (**equal notional**). Script `09`
   also writes a β-hedged companion
   `signal × (r₁ − γ r₂)` using the train-window hedge γ recovered from the
   stored spread. Annualized Sharpe uses **all calendar days** (flat days as 0),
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
  coint/                         # earlier either-direction EG filter, MacKinnon gate
    metrics.csv (+ .meta.json)   # rows × z × cost_bp; panels are gross
    panels/{leg1}_{leg2}/        # prices, returns, spread, zscore, signal, …
  coint_adf/                     # same layout, --gate adf sensitivity
  simple/
    metrics.csv (+ .meta.json)
    panels/{leg1}_{leg2}/
  compare/
    metrics.csv                  # EG vs simple join (ΔSharpe), keyed by cost_bp
  paper/
    tables/                      # unlevered / occupancy / 3% live-pair vol / cost-sensitivity CSVs
    portfolio/                   # daily / cumulative series at baseline κ=2
    figures/                     # fig01–fig05
  paper_adf/                     # tables/ and portfolio/ for --gate adf
  paper_beta/                    # same layout, --pnl beta (MacKinnon gate)
  paper_adf_beta/                # --gate adf --pnl beta
```

Under EG, `spread` / `zscore` are NaN outside Engle–Granger-pass OOS blocks.
Under `--simple`, almost all OOS blocks are filled (NaN only before the first
window or if train std is zero). Strategy return panels are **gross** (zero cost);
flat days are 0. Net returns apply `(κ/1e4)·|Δsignal|/2` in metrics and `04`.

`outputs/` and `local/` are gitignored. Optional local checks (JAE table
tolerances, notebook spot checks) live under `local/`.

The Yahoo panel of the current Figure 1 is `outputs/forward/figure_1_yahoo.png`.
The manuscript files under `paper/` are updated only after the revised letter
is approved. Earlier pipeline figures regenerate under `outputs/paper/figures`
(gitignored `outputs/`).

## License

- **Code, scripts, `pyproject.toml`, `uv.lock`, and `data/`:** [MIT](LICENSE)
- **Manuscript assets under `paper/`** (LaTeX source, PDF, figures, bibliography):
  [CC BY 4.0](paper/LICENSE)

The frozen parquet in `data/` is a derived replication sample built from Yahoo
Finance FX spots; underlying Yahoo quotes remain subject to Yahoo’s terms of use.
