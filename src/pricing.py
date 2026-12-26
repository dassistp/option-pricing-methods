"""Option pricing: Black-Scholes, Cox-Ross-Rubinstein tree, Monte Carlo, Greeks, implied volatility."""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_price(S, K, T, r, sigma, kind="call", q=0.0):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if kind == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_greeks(S, K, T, r, sigma, kind="call", q=0.0):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    sign = 1 if kind == "call" else -1
    delta = np.exp(-q * T) * (norm.cdf(d1) if kind == "call" else norm.cdf(d1) - 1)
    gamma = np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)
    theta = (-S * np.exp(-q * T) * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
             - sign * r * K * np.exp(-r * T) * norm.cdf(sign * d2)
             + sign * q * S * np.exp(-q * T) * norm.cdf(sign * d1))
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def binomial_price(S, K, T, r, sigma, kind="call", american=False, steps=500, q=0.0):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt)); d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    j = np.arange(steps + 1)
    prices = S * u ** (steps - j) * d ** j
    values = np.maximum(prices - K, 0) if kind == "call" else np.maximum(K - prices, 0)
    for i in range(steps - 1, -1, -1):
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if american:
            prices = S * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
            exercise = np.maximum(prices - K, 0) if kind == "call" else np.maximum(K - prices, 0)
            values = np.maximum(values, exercise)
    return float(values[0])


def mc_price(S, K, T, r, sigma, kind="call", n=200_000, q=0.0, seed=0, control_variate=True):
    """European option by Monte Carlo with antithetic draws; optional control variate on the terminal price."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n // 2)
    z = np.concatenate([z, -z])
    ST = S * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)
    payoff = np.maximum(ST - K, 0) if kind == "call" else np.maximum(K - ST, 0)
    # average each antithetic pair, so the standard error is computed on independent units
    half = len(z) // 2
    payoff = 0.5 * (payoff[:half] + payoff[half:])
    ST = 0.5 * (ST[:half] + ST[half:])
    disc = np.exp(-r * T)
    if control_variate:
        # E[ST] is known exactly, use it to cancel noise
        c = np.cov(payoff, ST)[0, 1] / ST.var()
        payoff = payoff - c * (ST - S * np.exp((r - q) * T))
    est = disc * payoff.mean()
    se = disc * payoff.std() / np.sqrt(len(payoff))
    return float(est), float(se)


def implied_vol(price, S, K, T, r, kind="call", q=0.0):
    f = lambda s: bs_price(S, K, T, r, s, kind, q) - price
    return brentq(f, 1e-4, 5.0)
