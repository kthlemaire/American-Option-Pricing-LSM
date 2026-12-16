# American Put Option Pricing Using the Longstaff–Schwartz Method

## 1. Project Overview

This project implements the Longstaff–Schwartz Least Squares Monte Carlo (LSM) method to estimate the price of American put options.

Unlike European options, American options can be exercised at any point before or at maturity. This early exercise feature makes their valuation more complex, as the optimal exercise decision must be considered throughout the option's lifetime.

The Longstaff–Schwartz method addresses this problem by simulating possible underlying asset price paths and estimating the continuation value through least-squares regression. By comparing the estimated continuation value with the immediate exercise payoff, the algorithm determines an approximate optimal exercise strategy.

The implementation is based on the methodology presented in:

**Longstaff, F. A., & Schwartz, E. S. (2001).** Valuing American Options by Simulation: A Simple Least-Squares Approach. *The Review of Financial Studies, 14*(1), 113–147.

## 2. Methodology

The implementation consists of two main components.

### Geometric Brownian Motion Simulation

Underlying asset price paths are simulated using Geometric Brownian Motion (GBM):

$$
dS_t=rS_tdt+\sigma S_tdW_t
$$

where:

- \(S_t\): Underlying asset price.
- \(r\): Risk-free interest rate.
- \(\sigma\): Volatility.
- \(W_t\): Standard Brownian motion.

The simulation uses a discrete-time approximation of GBM. Antithetic variates are incorporated to reduce Monte Carlo sampling variance.

### Longstaff–Schwartz Algorithm

The LSM algorithm estimates the continuation value of an American option using least-squares regression.

The implementation follows these steps:

1. Simulate underlying asset price paths.
2. Calculate the option payoff at maturity.
3. Work backwards through the exercise dates.
4. Identify in-the-money paths.
5. Estimate continuation values using a regression based on Laguerre polynomial basis functions.
6. Compare continuation values with immediate exercise payoffs.
7. Determine the optimal exercise decision along each simulated path.
8. Discount the resulting cash flows to estimate the option price.

The final output includes the estimated American option price and its Monte Carlo standard error.

## 3. Implementation

The project is implemented in Python and uses the following libraries:

- **NumPy:** Numerical computations and Monte Carlo simulations.
- **SciPy:** Statistical functions.
- **Matplotlib:** Plotting functionality.
- **Time:** Runtime measurement.

The regression uses three Laguerre polynomial basis functions, together with a constant term.

## 4. Numerical Experiments

The implementation evaluates the performance of the LSM method under different market conditions and simulation settings.

The experiments investigate the impact of:

- **Number of simulated paths:** 25,000, 50,000, 75,000 and 100,000 paths.
- **Initial underlying asset price:** Different initial prices relative to the strike price.
- **Volatility:** 20% and 40%.
- **Time to maturity:** 0.25, 1 and 5 years.
- **Exercise frequency:** 50 exercise intervals per year.

For each scenario, the program reports:

- Estimated American option price.
- Monte Carlo standard error.
- Computational runtime in milliseconds.

These experiments provide insight into the numerical accuracy and computational efficiency of the Longstaff–Schwartz method.

## 5. How to Run

### Requirements

Python 3 and the following packages are required:

```bash
pip install numpy scipy matplotlib
```

### Execution

Run the Python script from the project directory:

```bash
python lsm_pricer.py
```

The program executes the predefined numerical experiments and prints the results in a formatted table.

## 6. Project Structure

```text
.
├── lsm_pricer.py
└── README.md
```

## 7. References

Longstaff, F. A., & Schwartz, E. S. (2001). Valuing American Options by Simulation: A Simple Least-Squares Approach. *The Review of Financial Studies*, 14(1), 113–147.

https://doi.org/10.1093/rfs/14.1.113
