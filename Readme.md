# Portfolio VaR & CVaR Risk Model

A Python Jupyter Notebook (`VaR Model.ipynb`) that estimates and compares **Value at Risk (VaR)** and **Conditional Value at Risk (CVaR / Expected Shortfall)** for a multi-asset equity portfolio across three standard quantitative risk methodologies: **Historical Simulation**, **Parametric (Variance-Covariance)**, and **Monte Carlo Simulation**.

## Overview

This model fetches historical market data via Yahoo Finance, constructs a weighted equity portfolio, and evaluates downside tail risk over a configurable holding period and confidence level. By running all three methods side by side on the same portfolio, it highlights how empirical, analytical Gaussian, and simulated return distributions compare in dollar risk terms.

| Methodology | Distribution Assumption | Horizon Scaling | Key Characteristics |
| :--- | :--- | :--- | :--- |
| **Historical** | Non-parametric (empirical) | $\sqrt{T}$ scaling | Captures actual historical tail events and skewness without distributional assumptions |
| **Parametric** | Multivariate Normal | $\sqrt{T}$ scaling | Fast closed-form analytical estimate using portfolio mean and standard deviation |
| **Monte Carlo** | Correlated Normal (Cholesky) | Compounded over $T$ days | Simulates correlated asset return paths (`10,000` trials by default) via Cholesky decomposition |

## Requirements

* Python 3.x
* Jupyter Notebook or JupyterLab
* Python packages:
  * `pandas`
  * `numpy`
  * `yfinance`
  * `scipy`

Install dependencies with:

```bash
pip install pandas numpy yfinance scipy jupyter
```

## Quick Start

1. Place `VaR Model.ipynb` in your working directory.
2. Launch Jupyter and open the notebook:

```bash
jupyter notebook "VaR Model.ipynb"
```

3. Run all cells sequentially (`Run -> Run All Cells`). An active internet connection is required for `yfinance` to download historical price data.

## Default Configuration

The execution cell in `VaR Model.ipynb` uses the following default parameters:

| Parameter | Variable | Default Value | Description |
| :--- | :--- | :--- | :--- |
| Asset Tickers | `stocks` | `["AAPL", "MSFT", "AMZN", "TSLA", "JNJ"]` | Equity tickers downloaded from Yahoo Finance |
| Lookback Window | `startDate` to `endDate` | `250` calendar days | Trailing window ending at `dt.datetime.now()` |
| Portfolio Weights | `weights` | Random (normalized to 1) | Generated via `np.random.random` and normalized |
| Initial Capital | `InitialInvestment` | `$100,000` | Notional portfolio value in USD |
| Holding Period | `days` | `1` day | Risk horizon in trading days |
| Confidence Level | `alpha` | `5` (95% CI) | Lower tail percentile (`5%` tail, `95%` confidence) |
| Simulation Paths | `mcSims` | `10,000` | Number of Monte Carlo paths simulated |

## Code Architecture & Function Reference

### Data & Portfolio Metrics

* `getData(stocks, start, end)` — Downloads closing prices (`Close`) via `yf.download`, computes daily percentage returns, and returns `(returns, meanReturns, covMatrix)`.
* `portfolioPerformance(weights, meanReturns, covMatrix, Time)` — Computes expected portfolio return $\mu_p \cdot T$ and portfolio volatility $\sqrt{w^T \Sigma w} \cdot \sqrt{T}$.

### Historical Risk Metrics

* `historicalVaR(returns, alpha=5)` — Computes the empirical `alpha`-th percentile of historical returns for a `pd.Series` or `pd.DataFrame`.
* `historicalCVaR(returns, alpha=5)` — Computes the mean return across all observations at or below `historicalVaR`.

### Parametric Risk Metrics

* `parametricVaR(portfolioReturns, portfolioStd, alpha=5)` — Computes Gaussian VaR as $-(\mu_p - z \cdot \sigma_p)$ where $z = \Phi^{-1}(1 - \alpha/100)$.
* `parametricCVaR(portfolioReturns, portfolioStd, alpha=5)` — Computes Gaussian Expected Shortfall as $-(\mu_p - \frac{\phi(-z)}{\alpha/100} \cdot \sigma_p)$.

### Monte Carlo Risk Metrics

* `mcVaR(returns, alpha=5)` — Extracts the `alpha`-th percentile of simulated terminal portfolio values (`pd.Series`).
* `mcCVaR(returns, alpha=5)` — Computes the mean terminal portfolio value for all simulated outcomes at or below `mcVaR`.
* **Correlated Path Generation**: Uses Cholesky decomposition (`L = np.linalg.cholesky(covMatrix)`) to transform independent standard normal draws $Z$ into correlated daily asset returns ($\mu + L Z$), compounding portfolio returns over `Time` days across `mcSims` trials.

## Sample Output

Because the notebook pulls trailing market data relative to the current date and initializes random portfolio weights, exact dollar figures will vary on each run. A representative execution produces:

```text
Portfolio Value: $100,000 | Expected 1-Day Return: $88.00

1-Day VaR & CVaR Summary (95% Confidence Level):
Daily Historical VaR at 95th CI:  $2,478.89
Daily Historical CVaR at 95th CI: $4,159.29
Daily Parametric VaR at 95th CI:  $2,928.55
Daily Parametric CVaR at 95th CI: $3,694.88
Daily Monte Carlo VaR:            $2,992.17
Daily Monte Carlo CVaR:           $3,769.76
```

## Customization

To adapt the model for a specific portfolio or stress scenario, edit the configuration block in the final code cell:

* **Custom Tickers & Fixed Weights**: Replace `stocks` and assign an explicit weight array that sums to `1.0` (e.g., `weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])`).
* **Reproducible Results**: Add `np.random.seed(42)` before generating `weights` and running the Monte Carlo loop.
* **Confidence Level & Horizon**: Adjust `alpha` (e.g., `1` for 99% confidence) and `Time` (e.g., `10` for a 10-day horizon).

## Model Assumptions & Limitations

* **Normality Assumption**: Both the Parametric and Monte Carlo implementations assume asset returns follow a multivariate normal distribution, which can underestimate extreme tail risk (fat tails) compared to Historical Simulation.
* **Stationarity**: Mean returns and the covariance matrix are estimated over a `250`-day lookback window and assumed constant over the forecast horizon.
* **Horizon Scaling**: Historical and Parametric metrics scale daily risk by $\sqrt{\text{Time}}$, whereas the Monte Carlo engine compounds daily simulated returns over `Time` steps.
* **Unseeded Randomness**: By default, both portfolio weights and Monte Carlo normal draws are unseeded.
