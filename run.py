import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pricing import bs_price, bs_greeks, binomial_price, mc_price, implied_vol

S, K, T, r, sigma = 100, 105, 1.0, 0.04, 0.25
print(f"S={S} K={K} T={T} r={r} sigma={sigma}\n")

bs_c, bs_p = bs_price(S, K, T, r, sigma, "call"), bs_price(S, K, T, r, sigma, "put")
print(f"Black-Scholes     call {bs_c:.4f}   put {bs_p:.4f}")
print(f"Binomial (500)    call {binomial_price(S, K, T, r, sigma, 'call'):.4f}   put {binomial_price(S, K, T, r, sigma, 'put'):.4f}")
for cv in (False, True):
    c, se = mc_price(S, K, T, r, sigma, "call", control_variate=cv)
    print(f"Monte Carlo {'+ control variate' if cv else '(antithetic)    '}  call {c:.4f}  (std err {se:.4f})")
am = binomial_price(S, K, T, r, sigma, "put", american=True)
print(f"American put (binomial) {am:.4f}  -> early-exercise premium {am - bs_p:.4f}")

print("\nGreeks (call):", {k: round(float(v), 4) for k, v in bs_greeks(S, K, T, r, sigma, "call").items()})
iv = implied_vol(bs_c, S, K, T, r, "call")
print(f"Implied vol recovered from the call price: {iv:.4f}")

steps = np.array([10, 20, 50, 100, 200, 400, 800])
err = [abs(binomial_price(S, K, T, r, sigma, "call", steps=int(n)) - bs_c) for n in steps]
paths = np.array([1_000, 5_000, 20_000, 100_000, 400_000])
mc_err = [abs(mc_price(S, K, T, r, sigma, "call", n=int(n), control_variate=False)[0] - bs_c) for n in paths]
mc_err_cv = [abs(mc_price(S, K, T, r, sigma, "call", n=int(n))[0] - bs_c) for n in paths]

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].loglog(steps, err, marker="o"); ax[0].set_xlabel("tree steps"); ax[0].set_ylabel("abs error vs Black-Scholes")
ax[0].set_title("Binomial convergence")
ax[1].loglog(paths, mc_err, marker="o", label="antithetic")
ax[1].loglog(paths, mc_err_cv, marker="s", label="+ control variate")
ax[1].set_xlabel("paths"); ax[1].set_title("Monte Carlo error"); ax[1].legend()
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/convergence.png", dpi=130)
