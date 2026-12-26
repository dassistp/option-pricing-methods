# Option pricing methods

Three ways to price a European option, plus an American put and the Greeks, written from scratch and checked against each other:

- **Black-Scholes** closed form (with continuous dividend yield), Greeks (delta, gamma, vega, theta) and an implied-volatility solver (Brent root-finding).
- **Cox-Ross-Rubinstein binomial tree**, vectorised, with optional early exercise for American options.
- **Monte Carlo** with antithetic variates and an optional control variate (the terminal stock price, whose expectation is known exactly).

## Results

Call and put with S = 100, K = 105, T = 1 year, r = 4%, sigma = 25%:

| Method                          |    Call |     Put |
|---------------------------------|--------:|--------:|
| Black-Scholes                   |  9.5563 | 10.4391 |
| Binomial tree, 500 steps        |  9.5569 | 10.4398 |
| Monte Carlo, antithetic         |  9.5574 (se 0.031) | |
| Monte Carlo + control variate   |  9.5548 (se 0.0075) | |

- The control variate cuts the Monte Carlo standard error by about 4x at the same number of paths, which is the same accuracy as roughly 16x more paths without it.
- The American put is worth 11.0222 against 10.4391 for the European, an early-exercise premium of 0.58. The closed form cannot give this number, which is the reason to have the tree.
- Call delta is 0.536, gamma 0.016, vega 39.7 (per unit of volatility, so about 0.40 per volatility point).
- Implied volatility recovered from the model price returns 25.00%, the input.

![convergence](figures/convergence.png)

The binomial error shrinks as the tree grows, with the familiar sawtooth that comes from where the strike falls relative to the tree nodes.

## Tests

`pytest` checks put-call parity, tree convergence to Black-Scholes, Monte Carlo within three standard errors of the closed form, American >= European, analytic delta against a finite difference, and the implied-vol round trip.

## Run

```
pip install -r requirements.txt
python run.py
pytest
```

## Limitations

Constant volatility and rates, vanilla payoffs only. No volatility smile, no path-dependent products, and the American Monte Carlo (least-squares) method is not implemented.
