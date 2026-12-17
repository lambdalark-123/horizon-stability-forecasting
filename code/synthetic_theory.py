"""Controlled ground truth: AR(1) x_t = phi x_{t-1} + e_t, e ~ N(0, 1).
Forecast x_{t+h} from a window ending k steps before the origin (k = 0: inputs end at the origin).
The Bayes-optimal forecaster is phi^(h+k) * x_{t-k}; its MSE is (1-phi^(2(h+k)))/(1-phi^2).
We (a) verify the closed form by fitting a direct OLS forecaster, (b) compute growth % vs k,
(c) add a deliberately weak model (shrunk toward the mean) to show growth rewards weakness."""
import numpy as np, json
rng = np.random.default_rng(0)
phi, n, H = 0.9, 400_000, [1, 3, 7, 14]
e = rng.normal(size=n); x = np.zeros(n)
for i in range(1, n): x[i] = phi * x[i - 1] + e[i]
x = x[1000:]; n = len(x); L = 20
half = n // 2
res = {"phi": phi, "H": H, "k": [], "theory_rmse": [], "ols_rmse": [], "theory_growth": [], "ols_growth": [], "persist_growth": [], "weak_rmse": [], "weak_growth": []}
mh = max(H)
for k in range(0, 5):
    t = np.arange(L + k, n - mh)
    X = np.stack([x[t - k - L + 1 + j] for j in range(L)], 1)      # last input is x[t-k]
    Y = np.stack([x[t + h] for h in H], 1)
    tr, te = t < half, t >= half
    B = np.linalg.lstsq(X[tr], Y[tr], rcond=None)[0]
    ols = np.sqrt(((X[te] @ B - Y[te]) ** 2).mean(0))
    th = np.sqrt([(1 - phi ** (2 * (h + k))) / (1 - phi ** 2) for h in H])
    pers = np.sqrt(((X[te][:, -1:] - Y[te]) ** 2).mean(0))
    weak = np.sqrt((((0.5 * X[te] @ B) - Y[te]) ** 2).mean(0))       # shrunk forecaster (half-strength)
    g = lambda r: float((r[-1] / r[0] - 1) * 100)
    res["k"].append(k); res["theory_rmse"].append(th.tolist()); res["ols_rmse"].append(ols.tolist())
    res["theory_growth"].append(g(th)); res["ols_growth"].append(g(ols)); res["persist_growth"].append(g(pers))
    res["weak_rmse"].append(weak.tolist()); res["weak_growth"].append(g(weak))
    print(f"k={k}: theory RMSE {np.round(th,3)} growth {g(th):+.1f}% | OLS RMSE {np.round(ols,3)} growth {g(ols):+.1f}% | "
          f"persistence growth {g(pers):+.1f}% | weak model RMSE {np.round(weak,3)} growth {g(weak):+.1f}%")
json.dump(res, open("synthetic_results.json", "w"))
