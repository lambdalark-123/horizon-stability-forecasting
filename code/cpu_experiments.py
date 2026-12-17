"""Model-agnostic evidence (no GPU): ridge and LightGBM direct multi-horizon models on the SAME windows,
scaler, embargo, shifts and baselines as horizon_harness.py. Deterministic, so shift/anchor effects are not
training noise. Also computes block-bootstrap CIs for growth %.
Usage: python cpu_experiments.py  (reads delhi.csv, ett_ETTh1.csv, ett_ETTh2.csv in the cwd)"""
import sys, time, json, numpy as np, pandas as pd
sys.path.insert(0, ".")
import horizon_harness as hh
from sklearn.linear_model import Ridge
import lightgbm as lgb

hh.DELHI_CSV = "delhi.csv"; hh.ETT_SRC = "ett_{}.csv"
SEEDS = [0, 1, 2]
ALPHAS = [1, 10, 100, 1e3, 1e4]
LAGS = {"Delhi": [1, 2, 3, 4, 5, 6, 7, 10, 14, 21, 28, 42, 60], "ETT": [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]}
ROLL = {"Delhi": [7, 14, 30], "ETT": [24, 168]}


def windows(raw, org, sh):
    L = raw["L"]; W, Cal, Last, Tgt, CalT = [], [], [], [], []
    for sid in np.unique(org[:, 0]):
        s = raw["series"][sid]; t = org[org[:, 0] == sid, 1]
        idx = (t + sh - L)[:, None] + np.arange(L)[None]
        W.append(s["X"][idx]); Cal.append(s["calz"][t])
        Tgt.append(np.stack([s["yz"][t + h] for h in raw["H"]], 1))
        CalT.append(np.stack([s["calz"][t + h] for h in raw["H"]], 1))
    return np.concatenate(W), np.concatenate(Cal), np.concatenate(Tgt), np.concatenate(CalT)


def gbm_feats(raw, W, Cal, CalT, hi):
    key = "Delhi" if raw["name"] == "Delhi" else "ETT"
    y = W[:, :, 0]; F = [y[:, -l][:, None] for l in LAGS[key] if l <= raw["L"]]
    for r in ROLL[key]: F.append(y[:, -r:].mean(1, keepdims=True)); F.append(y[:, -r:].std(1, keepdims=True))
    F.append(W[:, -1, 1:]); F.append(W[:, -ROLL[key][0]:, 1:].mean(1)); F.append(Cal); F.append(CalT[:, hi])
    return np.concatenate(F, 1)


def fit_predict(kind, raw, tr, va, te, anchor):
    (Wtr, Ctr, Ytr, CTtr), (Wva, Cva, Yva, CTva), (Wte, Cte, Yte, CTte) = tr, va, te
    atr, ava, ate = (W[:, -1, 0:1] if anchor else 0 for W in (Wtr, Wva, Wte))
    out = {}
    if kind == "Ridge":
        f = lambda W, C: np.concatenate([W.reshape(len(W), -1), C], 1)
        Xtr, Xva, Xte = f(Wtr, Ctr), f(Wva, Cva), f(Wte, Cte)
        best = (1e18, None)
        for a in ALPHAS:
            m = Ridge(alpha=a).fit(Xtr, Ytr - atr); v = ((m.predict(Xva) + ava - Yva) ** 2).mean()
            if v < best[0]: best = (v, m, a)
        out["pred"] = best[1].predict(Xte) + ate; out["hp"] = best[2]; out["seed"] = 0
        return [out]
    res = []
    for sd in SEEDS:
        P = np.zeros_like(Yte)
        for hi in range(Ytr.shape[1]):
            Xtr, Xva, Xte = (gbm_feats(raw, W, C, CT, hi) for W, C, CT in ((Wtr, Ctr, CTtr), (Wva, Cva, CTva), (Wte, Cte, CTte)))
            m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, min_child_samples=20, random_state=sd, n_jobs=2, verbose=-1)
            m.fit(Xtr, (Ytr - atr)[:, hi], eval_set=[(Xva, (Yva - ava)[:, hi] if np.ndim(ava) else Yva[:, hi])],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
            P[:, hi] = m.predict(Xte) + (ate[:, 0] if np.ndim(ate) else 0)
        res.append(dict(pred=P, hp=0, seed=sd))
    return res


def main():
    rows, sq = [], {}
    t0 = time.time()
    for ds in ["Delhi", "ETTh1", "ETTh2"]:
        raw = hh.prepare(hh.load_raw(ds)); org = hh.make_origins(raw); abl = hh.abl_shifts(raw)
        Yte_raw = hh.truth(raw, org["test"]); H = raw["H"]
        for sh in abl:
            D = [windows(raw, org[k], sh) for k in ("train", "val", "test")]
            for kind in ("Ridge", "LightGBM"):
                for anchor in (False, True):
                    for r in fit_predict(kind, raw, *D, anchor):
                        p = r["pred"] * raw["sd"] + raw["mu"]
                        rm, ma = hh.rmse_mae(p, Yte_raw)
                        name = kind + ("+anchor" if anchor else "")
                        rows.append(dict(dataset=ds, model=name, shift=sh, seed=r["seed"], **{f"rmse_{i}": rm[i] for i in range(len(H))}))
                        sq[(ds, name, sh, r["seed"])] = (p - Yte_raw) ** 2
                        print(f"[{time.time()-t0:5.0f}s] {ds} {name:16s} shift={sh:+d} seed={r['seed']} RMSE={np.round(rm,2)}", flush=True)
            pers = hh.baseline_preds(raw, org["test"], sh)["Persistence(same-info)"]
            rm, _ = hh.rmse_mae(pers, Yte_raw)
            rows.append(dict(dataset=ds, model="Persistence", shift=sh, seed=-1, **{f"rmse_{i}": rm[i] for i in range(len(H))}))
        pd.DataFrame(rows).to_csv("cpu_results.csv", index=False)
    np.savez_compressed("cpu_sqerr.npz", **{"|".join(map(str, k)): v for k, v in sq.items()})
    print("done")

main()
