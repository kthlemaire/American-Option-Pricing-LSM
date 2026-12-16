import time
from math import log, sqrt, exp
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt


def simulate_gbm(S0, r, sigma, T, n_steps, n_paths, antithetic=True, seed=None):
    """
    Simulate stock price paths following Geometric Brownian Motion (GBM).

    Returns
    -------
    paths
        Simulated stock prices with shape (n_paths, n_steps + 1).
        Each row represents one simulated stock price trajectory.
    """

    rng = np.random.default_rng(seed)

    n_paths = int(n_paths)
    n_steps = int(n_steps)

    dt = T / n_steps

    if antithetic:
        half = n_paths // 2
        z = rng.standard_normal((half, n_steps))
        z = np.concatenate([z, -z], axis=0)
    else:
        z = rng.standard_normal((n_paths, n_steps))

    drift = (r - 0.5 * sigma**2) * dt
    diffusion = sigma * sqrt(dt) * z

    # Logarithmic stock price increments.
    log_increments = drift + diffusion

    # Add the initial stock price and cumulatively sum the increments.
    log_paths = np.concatenate(
        [np.full((z.shape[0], 1), log(S0)), log_increments], axis=1
    ).cumsum(axis=1)

    # Exponentiate to obtain the simulated stock prices.
    return np.exp(log_paths)


def lsm_price(paths, K, r, T, option="put", degree=3):
    """
    Price an American/Bermudan option using the
    Longstaff-Schwartz Least Squares Monte Carlo (LSM) method.

    The algorithm estimates the continuation value through regression
    and determines the optimal exercise decision along each path.

    Returns
    -------
    price : Estimated option price at time zero.
    standard_error :  Estimated Monte Carlo standard error.
    """

    # Number of simulated paths and time points.
    n_paths, n_cols = paths.shape
    n_steps = n_cols - 1

    # Time step and one-step discount factor.
    dt = T / n_steps
    df = exp(-r * dt)

    # Define the payoff function depending on the option type.
    if option == "put":
        payoff = lambda s: np.maximum(K - s, 0.0)
    elif option == "call":
        payoff = lambda s: np.maximum(s - K, 0.0)
    else:
        raise ValueError("option must be 'put' or 'call'")

    # Initialise the cash flows at maturity.
    cash_flow = payoff(paths[:, -1]) / K

    for t in range(n_steps - 1, 0, -1):

        # Discount future cash flows back by one time step.
        cash_flow *= df

        # Immediate exercise value at the current time step.
        # Normalised by the strike.
        intrinsic = payoff(paths[:, t]) / K

        # Regression is performed only on in-the-money paths.
        itm = intrinsic > 0

        # If no paths are in-the-money, there is no regression
        if not itm.any():
            continue

        # Independent variable: current stock prices
        X = paths[itm, t]

        # Dependent variable: discounted future cash flows
        Y = cash_flow[itm]

        # Normalise stock prices by the strike.
        x = X / K

        # Construct Laguerre polynomial basis functions.
        L0 = np.exp(-x / 2.0)
        L1 = L0 * (1.0 - x)
        L2 = L0 * (1.0 - 2.0 * x + 0.5 * x**2)

        # Each row corresponds to one in-the-money path.
        # Columns contain the constant and three basis functions.
        A = np.column_stack([np.ones_like(x), L0, L1, L2])

        # Estimate regression coefficients by least squares.
        beta, *_ = np.linalg.lstsq(A, Y, rcond=None)

        # Estimated continuation value for each in-the-money path.
        continuation = A @ beta

        # Exercise if the immediate payoff is greater than or equal to the estimated continuation value.
        exercise = intrinsic[itm] >= continuation

        # Map the exercise decisions back to the original indices of the simulated paths.
        idx = np.where(itm)[0]
        ex_idx = idx[exercise]

        # If exercise is optimal, replace the future cash flow with the immediate exercise payoff.
        cash_flow[ex_idx] = intrinsic[ex_idx]

    # Discount the future cash flows to time zero.
    pv = cash_flow * df * K

    # Estimate the continuation value at time zero.
    continuation_0 = pv.mean()

    # Calculate the immediate exercise value at time zero.
    intrinsic_0 = payoff(paths[0, 0])

    # Compare immediate exercise against continuation.
    price = max(intrinsic_0, continuation_0)
    se = pv.std(ddof=1) / sqrt(n_paths)

    return price, se


def run_lsm_pricing(S0, K, r, sigma, T, n_paths, n_exercise_per_year):

    # Total number of exercise time steps.
    n_steps = int(n_exercise_per_year * T)

    # Simulate stock price paths under GBM.
    paths = simulate_gbm(S0, r, sigma, T, n_steps, n_paths, antithetic=True, seed=42)

    # Apply the LSM algorithm to estimate the American put price.
    american, se = lsm_price(paths, K, r, T, option="put", degree=3)

    return american, se


def main():

    # List of scenarios to test the LSM pricer.
    scenarios = np.array(
        [
            [36, 40, 0.06, 0.4, 1, 25000, 50],
            [36, 40, 0.06, 0.4, 1, 50000, 50],
            [36, 40, 0.06, 0.4, 1, 75000, 50],
            [36, 40, 0.06, 0.4, 1, 100000, 50],
            [45, 40, 0.06, 0.4, 1, 25000, 50],
            [45, 40, 0.06, 0.4, 1, 50000, 50],
            [45, 40, 0.06, 0.4, 1, 75000, 50],
            [45, 40, 0.06, 0.4, 1, 100000, 50],
            [36, 40, 0.06, 0.2, 1, 25000, 50],
            [36, 40, 0.06, 0.2, 1, 50000, 50],
            [36, 40, 0.06, 0.2, 1, 75000, 50],
            [36, 40, 0.06, 0.2, 1, 100000, 50],
            [36, 40, 0.06, 0.4, 5, 25000, 50],
            [36, 40, 0.06, 0.4, 5, 50000, 50],
            [36, 40, 0.06, 0.4, 5, 75000, 50],
            [36, 40, 0.06, 0.4, 5, 100000, 50],
            [36, 40, 0.06, 0.4, 0.25, 25000, 50],
            [36, 40, 0.06, 0.4, 0.25, 50000, 50],
            [36, 40, 0.06, 0.4, 0.25, 75000, 50],
            [36, 40, 0.06, 0.4, 0.25, 100000, 50],
            [1000, 4000, 0.06, 0.4, 1, 25000, 50],
            [1000, 4000, 0.06, 0.4, 1, 50000, 50],
            [1000, 4000, 0.06, 0.4, 1, 75000, 50],
            [1000, 4000, 0.06, 0.4, 1, 100000, 50],
        ]
    )

    results = []

    for i, (S0, K, r, sigma, T, n_paths, n_exercise_per_year) in enumerate(
        scenarios, start=1
    ):
        # Measure runtime
        start_time = time.perf_counter()

        american, se = run_lsm_pricing(S0, K, r, sigma, T, n_paths, n_exercise_per_year)

        runtime_ms = (time.perf_counter() - start_time) * 1000

        results.append(
            (
                i,
                S0,
                K,
                r,
                sigma,
                T,
                n_paths,
                n_exercise_per_year,
                american,
                se,
                runtime_ms,
            )
        )

    # Print formatted results
    header = (
        f"{'ID':>3} | {'S0':>7} | {'K':>7} | {'r':>6} | "
        f"{'Sigma':>6} | {'T':>6} | {'Paths':>9} | "
        f"{'Exercise':>8} | {'Price':>12} | {'SE':>10} | "
        f"{'Runtime (ms)':>14}"
    )

    print("\nLSM Pricing Results")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for row in results:
        (
            i,
            S0,
            K,
            r,
            sigma,
            T,
            n_paths,
            n_exercise_per_year,
            american,
            se,
            runtime_ms,
        ) = row

        print(
            f"{i:3d} | {S0:7.2f} | {K:7.2f} | {r:6.3f} | "
            f"{sigma:6.2f} | {T:6.2f} | {int(n_paths):9,d} | "
            f"{int(n_exercise_per_year):8,d} | {american:12.4f} | "
            f"{se:10.4f} | {runtime_ms:14.2f}"
        )

    print("=" * len(header))


if __name__ == "__main__":
    main()
