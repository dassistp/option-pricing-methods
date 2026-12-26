import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from pricing import bs_price, bs_greeks, binomial_price, mc_price, implied_vol

A = dict(S=100, K=105, T=1.0, r=0.04, sigma=0.25)


def test_put_call_parity():
    c, p = bs_price(**A, kind="call"), bs_price(**A, kind="put")
    assert abs(c - p - (A["S"] - A["K"] * np.exp(-A["r"] * A["T"]))) < 1e-10


def test_binomial_converges_to_bs():
    assert abs(binomial_price(**A, kind="call", steps=800) - bs_price(**A, kind="call")) < 0.01


def test_mc_within_three_standard_errors():
    est, se = mc_price(**A, kind="call")
    assert abs(est - bs_price(**A, kind="call")) < 3 * se


def test_american_put_at_least_european():
    assert binomial_price(**A, kind="put", american=True) >= bs_price(**A, kind="put") - 1e-9


def test_delta_matches_finite_difference():
    h = 1e-4
    fd = (bs_price(**{**A, "S": 100 + h}, kind="call") - bs_price(**{**A, "S": 100 - h}, kind="call")) / (2 * h)
    assert abs(bs_greeks(**A, kind="call")["delta"] - fd) < 1e-6


def test_implied_vol_roundtrip():
    p = bs_price(**A, kind="put")
    assert abs(implied_vol(p, A["S"], A["K"], A["T"], A["r"], "put") - A["sigma"]) < 1e-8
