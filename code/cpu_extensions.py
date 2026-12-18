"""CPU extensions for the horizon-stability paper (ridge and LightGBM direct forecasters, same windows/scaler/embargo as the harness).
Produces, for Delhi, ETTh1, ETTh2, Electricity, Weather:
  main:   RMSE and MAE per horizon at lags 0,1,2 (with/without anchor), same-information persistence, in-sample naive MAE for MASE,
          and squared errors for the paired block bootstrap.
  rolling: four expanding-window folds (test periods 60-70%, 70-80%, 80-90%, 90-100% of the series) at lags 0 and 2.
Usage: HH_ELECTRICITY=electricity.csv HH_WEATHER=weather.csv python cpu_extensions.py [main|rolling] [dataset ...]"""
import os, sys, time, numpy as np, pandas as pd
sys.path.insert(0, ".")
import horizon_harness_v2 as hh
import lightgbm as lgb
hh.DELHI_CSV = "delhi.csv"; hh.ETT_SRC = "ett_{}.csv"
hh.GENERIC["Electricity"]["path"] = os.environ.get("HH_ELECTRICITY", "electricity.csv")
hh.GENERIC["Weather"]["path"] = os.environ.get("HH_WEATHER", "weather.csv")
ALPHAS = np.array([1, 10, 100, 1e3, 1e4])
LAGS = {"Delhi": [1, 2, 3, 4, 5, 6, 7, 10, 14, 21, 28, 42, 60]}
ROLLW = {"Delhi": [7, 14, 30]}
GEN_LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]; GEN_ROLL = [24, 168]
NEST = 300


def windows(raw, org, sh):
    L = raw["L"]; W, Cal, Tgt, CalT = [], [], [], []
    for sid in np.unique(org[:, 0]):
        s = raw["series"][sid]; t = org[org[:, 0] == sid, 1]
        idx = (t + sh - L)[:, None] + np.arange(L)[None]
        W.append(s["X"][idx]); Cal.append(s["calz"][t])
        Tgt.append(np.stack([s["yz"][t + h] for h in raw["H"]], 1)); CalT.append(np.stack([s["calz"][t + h] for h in raw["H"]], 1))
    return np.concatenate(W), np.concatenate(Cal), np.concatenate(Tgt), np.concatenate(CalT)


def feats(raw, W, Cal, CalT, hi):
    d = raw["name"] == "Delhi"; lags = LAGS["Delhi"] if d else GEN_LAGS; roll = ROLLW["Delhi"] if d else GEN_ROLL
    y = W[:, :, 0]; F = [y[:, -l][:, None] for l in lags if l <= raw["L"]]
    for r in roll: F += [y[:, -r:].mean(1, keepdims=True), y[:, -r:].std(1, keepdims=True)]
    F += [W[:, -1, 1:], W[:, -roll[0]:, 1:].mean(1), Cal, CalT[:, hi]]
    return np.concatenate(F, 1)


def ridge_fit_predict(Wtr, Ctr, Ytr, Wva, Cva, Yva, Wte, Cte, atr, ava, ate):
    f = lambda W, C: np.concatenate([W.reshape(len(W), -1), C], 1).astype(np.float64)
    Xtr = f(Wtr, Ctr); mu = Xtr.mean(0); Xtr -= mu
    Xva = f(Wva, Cva) - mu; Xte = f(Wte, Cte) - mu
    Ttr = Ytr - atr; ym = Ttr.mean(0); Ttr = Ttr - ym
    if Xtr.shape[0] >= Xtr.shape[1]:
        A = Xtr.T @ Xtr; ev, U = np.linalg.eigh(A); B = U.T @ (Xtr.T @ Ttr)
        coef = lambda a: U @ (B / (ev + a)[:, None])
    else:                                   # n < d: use the dual form
        K = Xtr @ Xtr.T; ev, U = np.linalg.eigh(K); B = U.T @ Ttr
        coef = lambda a: Xtr.T @ (U @ (B / (ev + a)[:, None]))
    best = (1e30, None)
    for a in ALPHAS:
        c = coef(a); v = ((Xva @ c + ym + ava - Yva) ** 2).mean()
        if v < best[0]: best = (v, c)
    return Xte @ best[1] + ym + ate


def gbm_fit_predict(raw, tr, va, te, atr, ava, ate, seed=0):
    (Wtr, Ctr, Ytr, CTtr), (Wva, Cva, Yva, CTva), (Wte, Cte, Yte, CTte) = tr, va, te
    P = np.zeros_like(Yte)
    for hi in range(Ytr.shape[1]):
        Xtr, Xva, Xte = (feats(raw, W, C, CT, hi) for W, C, CT in ((Wtr, Ctr, CTtr), (Wva, Cva, CTva), (Wte, Cte, CTte)))
        m = lgb.LGBMRegressor(n_estimators=NEST, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              min_child_samples=20, random_state=seed, n_jobs=2, verbose=-1)
        m.fit(Xtr, (Ytr - atr)[:, hi], eval_set=[(Xva, (Yva - ava)[:, hi])], callbacks=[lgb.early_stopping(30, verbose=False)])
        P[:, hi] = m.predict(Xte) + ate[:, 0] * 1.0
    return P


def naive_mae(raw, i_train_key="i_train"):
    """In-sample h-step naive MAE on TRAIN rows, original units (denominator of MASE)."""
    out = []
    for h in raw["H"]:
        e = np.concatenate([np.abs(s["y"][h:s[i_train_key]] - s["y"][:s[i_train_key] - h]) for s in raw["series"]])
        out.append(e.mean())
    return np.array(out)


def origins_fold(raw, lo, hi_val, hi_test):
    """Expanding-window fold: train rows < lo, val rows [lo, hi_val), test origins [hi_val, hi_test)."""
    L, mh = raw["L"], max(raw["H"]); t0 = L + max(1, 1 - min(hh.abl_shifts(raw)))
    out = {"train": [], "val": [], "test": []}
    for sid, s in enumerate(raw["series"]):
        n = len(s["y"]); a, b, c = int(n * lo), int(n * hi_val), int(n * hi_test)
        t = np.arange(t0, n - mh)
        tr = t[(t < a) & (t + mh < a)]; va = t[(t >= a) & (t < b) & (t + mh < b)]; te = t[(t >= b) & (t < c)]
        te = te[te + mh < n]
        for k, v in (("train", tr), ("val", va), ("test", te)): out[k].append(np.stack([np.full(len(v), sid), v], 1))
    return {k: np.concatenate(v).astype(np.int64) for k, v in out.items()}


def run_models(raw, org, shifts, tag, rows, sq, ds, extra, models=("Ridge", "Ridge+anchor", "LightGBM", "LightGBM+anchor")):
    H = raw["H"]; Yte = hh.truth(raw, org["test"]); nm = naive_mae(raw)
    for sh in shifts:
        D = [windows(raw, org[k], sh) for k in ("train", "val", "test")]
        (Wtr, _, _, _), (Wva, _, _, _), (Wte, _, _, _) = D
        for name in models:
            anc = name.endswith("+anchor"); z = lambda W: W[:, -1, 0:1] if anc else np.zeros((len(W), 1))
            atr, ava, ate = z(Wtr), z(Wva), z(Wte)
            if name.startswith("Ridge"):
                P = ridge_fit_predict(Wtr, D[0][1], D[0][2], Wva, D[1][1], D[1][2], Wte, D[2][1], atr, ava, ate)
            else:
                P = gbm_fit_predict(raw, D[0], D[1], D[2], atr, ava, ate)
            p = P * raw["sd"] + raw["mu"]; rm, ma = hh.rmse_mae(p, Yte)
            rows.append(dict(dataset=ds, model=name, shift=sh, **extra, **{f"rmse_{i}": rm[i] for i in range(len(H))},
                             **{f"mae_{i}": ma[i] for i in range(len(H))}, **{f"naive_mae_{i}": nm[i] for i in range(len(H))}))
            sq[(ds, name, sh) + tuple(extra.values())] = ((p - Yte) ** 2).astype(np.float32)
            print(f"[{time.time()-T0:6.0f}s] {ds} {tag} {name:16s} shift={sh:+d} RMSE={np.round(rm,2)}", flush=True)
        pers = hh.baseline_preds(raw, org["test"], sh)["Persistence(same-info)"]; rm, ma = hh.rmse_mae(pers, Yte)
        rows.append(dict(dataset=ds, model="Persistence", shift=sh, **extra, **{f"rmse_{i}": rm[i] for i in range(len(H))},
                         **{f"mae_{i}": ma[i] for i in range(len(H))}, **{f"naive_mae_{i}": nm[i] for i in range(len(H))}))
        sq[(ds, "Persistence", sh) + tuple(extra.values())] = ((pers - Yte) ** 2).astype(np.float32)


T0 = time.time()
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"; dss = sys.argv[2:] or ["Delhi", "ETTh1", "ETTh2", "Electricity", "Weather"]
    for ds in dss:
        rows, sq = [], {}
        raw = hh.prepare(hh.load_raw(ds)); abl = hh.abl_shifts(raw)
        if mode == "main":
            org = hh.make_origins(raw); org["test_tid"] = org["test"][:, 1]
            run_models(raw, org, abl, "main", rows, sq, ds, {})
            np.savez_compressed(f"sq_main_{ds}.npz", tid=org["test"][:, 1], **{"|".join(map(str, k)): v for k, v in sq.items()})
            pd.DataFrame(rows).to_csv(f"ext_main_{ds}.csv", index=False)
        else:
            for fold, (lo, hv, ht) in enumerate([(0.5, 0.6, 0.7), (0.6, 0.7, 0.8), (0.7, 0.8, 0.9), (0.8, 0.9, 1.0)]):
                raw = hh.load_raw(ds)
                for s in raw["series"]:
                    n = len(s["y"]); s["i_train"] = int(n * lo); s["i_val"] = int(n * hv)
                raw = hh.prepare(raw); org = origins_fold(raw, lo, hv, ht)
                run_models(raw, org, [abl[-1], abl[0]], f"fold{fold}", rows, sq, ds, {"fold": fold}, models=("Ridge", "Ridge+anchor", "LightGBM"))
                pd.DataFrame(rows).to_csv(f"ext_roll_{ds}.csv", index=False)
    print("done", flush=True)
