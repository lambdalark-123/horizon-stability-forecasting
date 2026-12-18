import numpy as np, pandas as pd, json, glob, os
DS = ["Delhi", "ETTh1", "ETTh2", "Electricity", "Weather"]
H0 = {"Delhi": 1, "ETTh1": 24, "ETTh2": 24, "Electricity": 24, "Weather": 24}
MAXH = {"Delhi": 14, "ETTh1": 336, "ETTh2": 336, "Electricity": 336, "Weather": 336}
def lag_of(ds, sh):
    return {1: 0, 1 - H0[ds]: 1, 1 - 2 * H0[ds]: 2}[sh]
M = pd.concat([pd.read_csv(f"ext_main_{d}.csv") for d in DS if os.path.exists(f"ext_main_{d}.csv")])
M["lag"] = [lag_of(d, s) for d, s in zip(M.dataset, M["shift"])]
R = [f"rmse_{i}" for i in range(4)]; A = [f"mae_{i}" for i in range(4)]; N = [f"naive_mae_{i}" for i in range(4)]
M["g_rmse"] = (M.rmse_3 / M.rmse_0 - 1) * 100; M["g_mae"] = (M.mae_3 / M.mae_0 - 1) * 100
M["mean_rmse"] = M[R].mean(1); M["mean_mae"] = M[A].mean(1)
M["mase"] = np.mean([M[a] / M[n] for a, n in zip(A, N)], axis=0)
M["mase_g"] = ((M.mae_3 / M.naive_mae_3) / (M.mae_0 / M.naive_mae_0) - 1) * 100
M.to_csv("ext_main_all.csv", index=False)
t = M.pivot_table(index=["dataset", "model"], columns="lag", values=["g_rmse", "g_mae", "mase_g"]).round(1)
print(t.to_string())
# sign agreement between RMSE-growth and MAE-growth ordering across lags
ag = 0; tot = 0
for (d, m), g in M.groupby(["dataset", "model"]):
    g = g.set_index("lag"); 
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        tot += 1; ag += (np.sign(g.g_rmse[a] - g.g_rmse[b]) == np.sign(g.g_mae[a] - g.g_mae[b]))
print("sign agreement RMSE vs MAE growth differences:", ag, "/", tot)
# ---------- paired block bootstrap of G(lag0) - G(lag2), Holm ----------
rng = np.random.default_rng(0); REPS = 2000; res = []
for d in DS:
    f = f"sq_main_{d}.npz"
    if not os.path.exists(f): continue
    z = np.load(f); tid = z["tid"]; block = 2 * MAXH[d]
    b = tid // block; ub, inv = np.unique(b, return_inverse=True); nb = len(ub)
    sh0, sh2 = 1, 1 - 2 * H0[d]
    for m in ["Ridge", "Ridge+anchor", "LightGBM", "LightGBM+anchor", "Persistence"]:
        s0, s2 = z[f"{d}|{m}|{sh0}"].astype(np.float64), z[f"{d}|{m}|{sh2}"].astype(np.float64)
        def stat(w_idx=None):
            pass
        S0 = np.zeros((nb, 4)); S2 = np.zeros((nb, 4)); C = np.zeros(nb)
        np.add.at(S0, inv, s0); np.add.at(S2, inv, s2); np.add.at(C, inv, 1)
        def D(idx):
            n = C[idx].sum(); a = np.sqrt(S0[idx].sum(0) / n); c = np.sqrt(S2[idx].sum(0) / n)
            return ((a[3] / a[0] - 1) - (c[3] / c[0] - 1)) * 100
        pt = D(np.arange(nb)); bs = np.array([D(rng.integers(0, nb, nb)) for _ in range(REPS)])
        lo, hi = np.percentile(bs, [2.5, 97.5]); p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); p = max(p, 1 / REPS)
        res.append(dict(dataset=d, model=m, diff=pt, lo=lo, hi=hi, p=p))
B = pd.DataFrame(res).sort_values("p").reset_index(drop=True); n = len(B)
B["p_holm"] = np.minimum(1, np.maximum.accumulate((n - np.arange(n)) * B.p.values))
B["sig"] = B.p_holm < 0.05
B.round(4).to_csv("bootstrap_growth_diff.csv", index=False); print(B.round(3).to_string())
# ---------- rolling origin ----------
Rr = pd.concat([pd.read_csv(f) for f in glob.glob("ext_roll_*.csv")]) if glob.glob("ext_roll_*.csv") else None
if Rr is not None:
    Rr["lag"] = [lag_of(d, s) for d, s in zip(Rr.dataset, Rr["shift"])]
    Rr["g"] = (Rr.rmse_3 / Rr.rmse_0 - 1) * 100
    P = Rr[Rr.model != "Persistence"].pivot_table(index=["dataset", "model", "fold"], columns="lag", values="g").reset_index()
    P["diff"] = P[0] - P[2]
    S = P.groupby(["dataset", "model"]).agg(g_lag0_mean=(0, "mean"), g_lag0_sd=(0, "std"), g_lag2_mean=(2, "mean"), diff_mean=("diff", "mean"),
                                            diff_min=("diff", "min"), folds_pos=("diff", lambda x: int((x > 0).sum())), folds=("diff", "size")).round(1)
    print(S.to_string()); S.to_csv("rolling_summary.csv")
    Pr = Rr.pivot_table(index=["dataset", "fold", "lag"], columns="model", values="g").reset_index()
    Pr.to_csv("rolling_growth_by_fold.csv", index=False)
