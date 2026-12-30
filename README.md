<div align="center">

# Deep Stochastic Volatility

**Physics-Informed Neural Networks (PINNs) for Derivatives Pricing — Reproducible Benchmarks, Autograd Greeks & Failure-Mode Audit**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Preprint](https://img.shields.io/badge/arXiv-draft%20ready-B31B1B.svg)](arxiv/main.tex)
[![GitHub Stars](https://img.shields.io/github/stars/hocine-chabane/deep-stochastic-volatility?style=social)](https://github.com/hocine-chabane/deep-stochastic-volatility)

</div>

A PyTorch research repository implementing and **critically auditing** Physics-Informed Neural Networks (PINNs) for option pricing PDEs and free-boundary variational inequalities:

- **Universal Multi-Asset Black-Scholes PINN** (`src/universal_pinn.py`): Dimensionless MLP parameterized over moneyness `m = S/K`, maturity `τ`, and volatility `σ`, trained as a physics-regularized calibrator on 700 short-dated S&P 500 call quotes (September 8, 2026 snapshot).
- **2D Heston Stochastic Volatility PINN** (`src/heston_pinn.py`): Full mixed cross-derivative autograd operator `∂²u / (∂m ∂v)` benchmarked against semi-analytical Fourier inversion.
- **American Put Free-Boundary PINN** (`src/american_pinn.py`): Obstacle-penalized variational inequality `min(L_BS[u], u − h(m)) = 0` benchmarked against a 1,000-step Cox-Ross-Rubinstein (CRR) binomial tree.
- **GBM Structured Products Pricer** (`src/structured_products.py`): Monte Carlo baselines for arithmetic Asian options and Phoenix Autocallable notes.

> **Why this repo emphasizes honesty over hype:** Rather than claiming neural networks "beat Black-Scholes," this repo reproduces every metric directly from the committed `.pth` weights and `.csv` snapshot, benchmarks CPU vs. CPU and CUDA separately, and documents **concrete failure modes** (negative deep-OTM prices, Heston variance under-sensitivity, and soft-boundary overpricing in OTM American puts).

---

## Executive Benchmark Summary

All numbers below were independently recomputed from the committed weights in `weights/` and `data/top10_sp500_options_dataset.csv` on an **NVIDIA GeForce GTX 1070** (`PyTorch 2.7.0+cu118`, batch size `1,000` contracts, `50` warm-up runs).

| Solver / Model | Reference Benchmark | MAE (USD) | RMSE (USD) | Rel. Error (`MAE / Mean Ref`) | Pointwise Median Rel. Err. | CPU Time (`1,000` contracts) | CUDA Time (`1,000` contracts) | Offline Training Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Black-Scholes (Closed-Form)** | Exact analytical | `0.0000` | `0.0000` | `0.00%` | `0.00%` | **`0.180 ms`** | N/A (NumPy) | `0 s` |
| **Universal Multi-Asset PINN** (`50,177` params) | 700 S&P 500 quotes | `1.3374` | `2.1998` | `4.67%` | `4.45%` | `1.385 ms` | `0.408 ms` | `218.09 s` |
| **2D Heston PINN** (`50,177` params) | Fourier inversion (`quad`) | `0.2950` | `0.3558` | `3.03%` | `4.56%` | `1.071 ms` | `0.374 ms` | `141.63 s` |
| **American Put PINN** (`50,049` params) | CRR tree (`N = 1,000`) | `0.8287` | `1.1137` | `6.86%` | `9.18%` | `1.123 ms` | `0.377 ms` | `87.12 s` |
| **Heston Fourier (`scipy.integrate.quad`)** | Reference | `0.0000` | `0.0000` | `0.00%` | `0.00%` | `~2,138 ms`* | N/A | `0 s` |
| **CRR Binomial Tree (`N = 1,000`, NumPy)** | Reference | `0.0000` | `0.0000` | `0.00%` | `0.00%` | `~46,202 ms`* | N/A | `0 s` |
| **Implicit FDM (`M = 300, N = 1,000`, dense)** | Analytical BS | `0.0005` | — | — | — | `10,628.94 ms`† | N/A | `0 s` |
| **European MC (`50,000` paths, NumPy)** | Analytical BS | `0.0044`‡ | — | — | — | `1.58 ms`‡ | N/A | `0 s` |

*\*Extrapolated from single-contract sequential timing (`2.138 ms/contract` Fourier; `46.202 ms/contract` CRR). For fixed-parameter sweeps, Fourier/COS methods remain zero-training and exact.*
*†Single grid solve over all `300` spot nodes using dense `np.linalg.solve` inside `src/fdm_solver.py` (a banded tridiagonal Thomas solver would be dramatically faster).*
*‡Single plain-vanilla European contract (`S = 100, K = 100, T = 1.0, r = 0.05, σ = 0.20`).*

> **Key takeaway:** For 1D European calls, closed-form Black-Scholes (`0.180 ms` for 1,000 contracts) beats the Universal PINN on CPU by **7.7×** with zero error. PINN forward passes become competitive strictly in **fixed-parameter batch inference** against slow sequential solvers (Fourier quadrature, unoptimized CRR trees), once the offline training cost (`87–218 s`) is amortized.

---

## Quickstart (3 Commands)

```bash
git clone https://github.com/hocine-chabane/deep-stochastic-volatility.git && cd deep-stochastic-volatility
pip install -r requirements.txt
python src/predict.py --model heston --spot 100 --strike 100 --maturity 0.5 --variance 0.04
```

Additional inference & retraining commands:

```bash
# Universal Multi-Asset PINN (price + autograd Delta, Gamma, Vega, Theta)
python src/predict.py --model universal --ticker NVDA

# American Put Free-Boundary PINN (price, CRR benchmark, Early Exercise Premium)
python src/predict.py --model american --spot 90 --strike 100 --maturity 1.0

# Retrain models from scratch (auto-detects CUDA)
python scripts/train_top10_sp500.py
python scripts/train_heston_and_american.py
```

---

## Architecture Overview

```
deep-stochastic-volatility/
├── src/
│   ├── universal_pinn.py       # 4x128 SiLU MLP on (m=S/K, tau, sigma) -> v=V/K
│   ├── heston_pinn.py          # 4x128 SiLU MLP on (m, v, tau) + Heston (1993) Fourier solver
│   ├── american_pinn.py        # 4x128 SiLU MLP on (m, tau) + CRR (N=1,000) binomial tree
│   ├── pinn_solver.py          # 3x64 Tanh MLP baseline (1D Black-Scholes PDE)
│   ├── analytical.py           # Exact Black-Scholes call price, Delta, Gamma
│   ├── fdm_solver.py           # Implicit Finite Difference solver (dense linear solve)
│   ├── structured_products.py  # GBM Monte Carlo for Asian calls & Phoenix Autocalls
│   ├── multi_asset_data.py     # yfinance option-chain ingestion pipeline
│   ├── polygon_data.py         # Optional Polygon.io options connector (.env API key)
│   └── predict.py              # CLI inference with PyTorch autograd Greeks
├── scripts/
│   ├── train_top10_sp500.py        # Trains Universal PINN & writes JSON/CSV/PNG
│   └── train_heston_and_american.py# Trains Heston & American PINNs & writes JSON/PNG
├── weights/                    # Pre-trained PyTorch state dicts (~205 KB each)
├── data/                       # 700-contract S&P 500 snapshot CSV + evaluation JSONs
├── assets/                     # Benchmark plots + 1280x640 social preview
└── arxiv/                      # arXiv-ready LaTeX manuscript, BibTeX & submission tarball
```

### Loss Formulations

- **Universal Multi-Asset PINN** (hybrid physics-regularized calibrator, `4,000` PDE collocation points, `1,000` payoff points, `560` train quotes):
  $$\mathcal{L}_{\text{univ}} = \mathcal{L}_{\text{PDE}} + 20\,\mathcal{L}_{\text{IC}} + 10\,\mathcal{L}_{\text{Market}}$$
- **2D Heston PINN** (`2,000` PDE points, `600` IC, `600` BC; fixed $\kappa=2.0,\;\theta=0.04,\;\xi=0.30,\;\rho=-0.70,\;r=0.045$, Feller condition $2\kappa\theta=0.16 > \xi^2=0.09$ satisfied):
  $$\mathcal{L}_{\text{Heston}} = \mathcal{L}_{\text{PDE}} + 40\,\mathcal{L}_{\text{IC}} + 15\,\mathcal{L}_{\text{BC,lo}} + 15\,\mathcal{L}_{\text{BC,hi}}$$
- **American Put Free-Boundary PINN** (`2,500` PDE points, `800` IC, `600` BC; fixed $r=0.045,\;\sigma=0.20$):
  $$\mathcal{L}_{\text{Amer}} = \mathcal{L}_{\text{cont}} + 60\,\mathcal{L}_{\text{obstacle}} + 10\,\mathcal{L}_{\text{slack}} + 40\,\mathcal{L}_{\text{IC}} + 20\,\mathcal{L}_{\text{BC,hi}} + 20\,\mathcal{L}_{\text{BC,lo}}$$

---

## Visual Benchmarks & Empirical Breakdown

### 1. Universal Multi-Asset PINN — 700 Short-Dated S&P 500 Quotes

![Universal PINN S&P 500 Benchmark](assets/top10_sp500_benchmark.png)

**Error decomposition via triangle inequality (all 700 contracts):**
`||V_PINN − V_Market||` (`MAE $1.3374`, `RMSE $2.1998`) ≤ `||V_PINN − V_BS||` (`MAE $1.1162`, `RMSE $1.5452`) + `||V_BS − V_Market||` (`MAE $1.6895`, `RMSE $2.7941`).
In-sample (`560` quotes): `MAE $1.2763`, `RMSE $2.1993`. Out-of-sample cross-sectional test (`140` quotes): `MAE $1.5818`, `RMSE $2.2017`.

| Ticker | Spot (USD) | Realized Vol | Contracts | MAE (USD) | Error (% of Spot) | Median Rel. Err. | Mean Rel. Err.* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AAPL** | `316.22` | `25.1%` | `70` | `0.61` | `19.4 bps` | `3.22%` | `298.7%` |
| **JPM** | `353.51` | `22.2%` | `70` | `0.87` | `24.7 bps` | `4.40%` | `68.3%` |
| **GOOGL** | `338.36` | `31.5%` | `70` | `0.89` | `26.4 bps` | `13.80%` | `515.2%` |
| **LLY** | `1,123.91` | `35.9%` | `70` | `3.00` | `26.7 bps` | `29.39%` | `367.3%` |
| **AMZN** | `256.97` | `34.5%` | `70` | `0.71` | `27.7 bps` | `4.55%` | `445.3%` |
| **MSFT** | `493.95` | `32.5%` | `70` | `1.50` | `30.3 bps` | `2.16%` | `249.9%` |
| **NVDA** | `225.73` | `38.2%` | `70` | `0.71` | `31.7 bps` | `4.61%` | `558.5%` |
| **META** | `613.48` | `39.0%` | `70` | `2.02` | `32.9 bps` | `3.12%` | `201.1%` |
| **TSLA** | `368.16` | `47.6%` | `70` | `1.31` | `35.7 bps` | `6.33%` | `574.6%` |
| **AVGO** | `368.56` | `47.4%` | `70` | `1.74` | `47.2 bps` | `3.25%` | `232.5%` |
| **All** | — | — | **`700`** | **`1.34`** | **`30.3 bps`** | **`4.45%`** | **`351.1%`** |

*\*Unclipped arithmetic mean relative error is heavily skewed by deep-OTM penny quotes (`$0.015–$0.070`). Median relative error and basis points of spot are reported for interpretability.*

### 2. 2D Heston Stochastic Volatility PINN

![Heston 2D PINN Benchmark](assets/heston_benchmark.png)

Evaluated across `S ∈ [75, 125]`, `K = 100`, `τ = 0.50`, `v₀ = 0.04` (`20%` vol): **MAE `$0.2950`**, **RMSE `$0.3558`**, **Max error `$0.6420`** (at `S = 90`). Notice in the middle panel that the three variance curves are noticeably compressed compared to Fourier inversion — quantified in the Limitations section below.

### 3. American Put Free-Boundary PINN

![American Option Free-Boundary Benchmark](assets/american_option_benchmark.png)

Evaluated across `S ∈ [60, 140]`, `K = 100`, `τ = 1.00`, `r = 0.045`, `σ = 0.20` vs. `N = 1,000` CRR tree: **MAE `$0.8287`**, **RMSE `$1.1137`**, **Max error `$1.9137`**, **Max Early Exercise Premium `$4.3497`** (at `S = 60`). Strong ITM accuracy (`S ≤ 95` MAE = **`$0.1373`**) contrasts sharply with systematic OTM overpricing (`S > 100` MAE = **`$1.5521`**).

---

## Limitations & Failure Modes

Independent auditing of the committed weights and dataset surfaced five concrete limitations that are documented transparently rather than obscured:

1. **No-arbitrage and positivity violations (Universal PINN):** Because the output layer is unconstrained linear, **`91 / 700` quotes (`13.0%`)** receive **negative** predicted prices (min **`−$4.49`**), and **`343 / 700` (`49.0%`)** fall below the European lower bound $\max(S - Ke^{-r\tau}, 0)$ (`0 / 700` exceed $S$). Soft PDE penalization does **not** enforce static arbitrage freedom (positivity, monotonicity, convexity).
2. **Short-dated cross-sectional dataset only:** In `data/top10_sp500_options_dataset.csv`, maturities span only **`τ ∈ [0.0200, 0.0438]` years** (~7–16 calendar days): 9 of 10 tickers hit the 70-contract cap inside the front weekly expiration (`τ = 0.02`), and only `JPM` spans 3 expirations. The 80/20 test split is a same-day cross-sectional interpolation, **not** an out-of-time or leave-one-asset-out generalization test.
3. **Variance under-sensitivity in the 2D Heston PINN:** At `S = 100, τ = 0.50`, shifting variance from `v = 0.02` (`14.1%` vol) to `v = 0.09` (`30.0%` vol) changes the Fourier price by **`+$2.77`** (`$5.76 → $8.53`), whereas the PINN moves by only **`+$0.18`** (`$6.95 → $7.13`; errors `$1.19` and `$1.40`). The unscaled variance input `[0.01, 0.16]` is an order of magnitude narrower than `m ∈ [0.50, 1.50]` and `τ ∈ [0.05, 1.00]`, causing the MLP to collapse around `v ≈ θ = 0.04`. Standardizing `v` (or using `log v` + Fourier features) is the primary fix.
4. **OTM overpricing in the American Put PINN:** Enforcing the intrinsic floor $\max(K - S, uK)$ at inference yields `$0.1373` MAE for ITM puts (`S ≤ 95`), while OTM puts (`S > 100`) suffer `$1.5521` MAE (e.g., `$1.90` vs. `$0.26` CRR at `S = 140`) due to soft enforcement of the far boundary $u(1.70, \tau) = 0$.
5. **Fixed-parameter amortization & legacy docs:** The Heston and American PINNs are trained for **single fixed parameter vectors**; changing $(\kappa, \theta, \xi, \rho, r)$ requires retraining (`87–142 s`). By contrast, Fourier/COS methods (Fang & Oosterlee, 2008) and Bjerksund-Stensland (2002) require zero training. Also note that `docs/arxiv_paper_draft_pinn_derivatives.md` and `assets/structured_products_benchmark.png` are **legacy artifacts** referencing an unimplemented Neural SDE prototype; the active manuscript reflecting verified code is [`arxiv/main.tex`](arxiv/main.tex).

---

## Citation

If you reference this repository or benchmark audit, please cite:

```bibtex
@misc{chabane2026deepstochvol,
  author       = {Chabane, El Hocine},
  title        = {Deep Stochastic Volatility: Physics-Informed Neural Networks for Derivatives Pricing},
  year         = {2026},
  howpublished = {\url{https://github.com/hocine-chabane/deep-stochastic-volatility}},
  note         = {HEC Paris. Preprint draft and reproducible PyTorch codebase (v1.0.0)}
}
```

See also [`CITATION.cff`](CITATION.cff) and [`arxiv/main.tex`](arxiv/main.tex).

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 El Hocine Chabane.
