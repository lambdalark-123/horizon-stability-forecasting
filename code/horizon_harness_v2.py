"""
horizon_harness.py  --  one harness for Delhi AQI + ETT, built to answer:

  (1) Is "RMSE growth % from the shortest to the longest horizon" a reliable way to compare
      forecasters?  -> window-shift ablation: the SAME LSTM with inputs ending at t-2, t-1, t.
  (2) With identical windows, scaler (train only), seeds, light tuning and persistence-style
      baselines, how do LSTM and a TFT-style model compare?  Absolute RMSE, skill vs
      persistence, growth %, and how well the rankings by growth and by accuracy agree.
  (3) Are the differences larger than noise?  Seeds + block bootstrap over time.

Conventions (identical for every model and every baseline)
  * origin day t; targets y[t+h] for h in the dataset's horizons.
  * SHIFT s: the input window is rows [t-L+s, t+s)  -> the last observed row is t+s-1.
      s = 1 : inputs end at t   (same information as persistence y_hat[t+h] = y[t])   <- corrected
      s = 0 : inputs end at t-1 (what the DELCON LSTM notebook did)
      s = -1: inputs end at t-2
    Origins and targets are the same for all shifts, so results are paired.
  * Scaler (y, covariates, calendar) is fitted on TRAIN rows only and reused for val/test.
  * Embargo: a train origin is dropped if its longest target falls in the validation period; a
    validation origin is dropped if its longest target falls in the test period.
  * Future calendar for the TFT decoder: decoder step j <-> horizon j+1 <-> calendar at t+1+j.

Models (all get AdamW, weight decay 1e-2, grad-clip 1.0, patience 8, LR chosen from LR_GRID on
validation loss at seed 0)
  LSTM        direct multi-horizon LSTM (2 layers, hidden 64), same design as the DELCON notebook
  LSTM+anchor same, but predicts a correction to the last observed y (starts at persistence)
  TFT         TFT-STYLE model: static GRN, per-variable embeddings + variable-selection networks
              for encoder and decoder, LSTM encoder/decoder, decoder->encoder interpretable
              attention, gated residual blocks. NOT the full published TFT (no decoder
              self-attention / causal mask, point forecast, single group). Call it "TFT-style".
  TFT+anchor  same with the last-value anchor
Baselines (computed on the same test windows): persistence with the same information as the
model, persistence from y[t], seasonal naive, train-mean.

Run on Kaggle with a GPU.  Set PRESET below.  Outputs go to OUT and OUT.zip.
"""
import os, sys, math, time, json
import numpy as np
import pandas as pd

# ============================== CONFIG ==============================
PRESET = "v2"              # "quick" | "full" | "xl" | "v2" (adds Weather + Electricity + DLinear, every model at every lag)
OUT = os.environ.get("HH_OUT", "outputs_harness")      # one folder per run, e.g. HH_OUT=out_electricity
DELHI_CSV = os.environ.get("HH_DELHI", "/kaggle/input/datasets/bhanuteja2007/delhi-aqi-longformat/long_format_for_dl_models.csv")
ETT_SRC = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}.csv"
LR_GRID = {"LSTM": [3e-4, 1e-3], "TFT": [1e-4, 3e-4, 1e-3], "DLinear": [1e-3, 3e-3], "PatchTST": [3e-4, 1e-3], "NHiTS": [3e-4, 1e-3]}   # per model family
WARMUP_STEPS = 300                     # linear LR warm-up (helps the TFT-style model)
TFT_DROP = 0.1
MAX_EPOCHS, PATIENCE = 60, 8
PRESETS = {
    "quick": dict(datasets=["Delhi", "ETTh1"], seeds=[0, 1, 2]),
    "full":  dict(datasets=["Delhi", "ETTh1", "ETTh2"], seeds=[0, 1, 2, 3, 4]),
    "xl":    dict(datasets=["Delhi", "ETTh1", "ETTh2", "ETTm1"], seeds=[0, 1, 2, 3, 4]),
    # v2: independent benchmarks + DLinear + every model at every lag (needs the CSVs attached on Kaggle)
    "v2":    dict(datasets=["Delhi", "ETTh1", "ETTh2", "Weather", "Electricity"], seeds=list(range(5))),
}
# Generic benchmark CSVs in the standard long-horizon format: a `date` column, feature columns, and `OT` (target).
# Attach the datasets on Kaggle and fix the paths. Rows are subsampled by `stride` (Weather is 10-minute data ->
# stride 6 gives hourly). `n_cov` caps the number of covariate columns (Electricity has 321 clients).
GENERIC = {
    "Weather":     dict(path=os.environ.get("HH_WEATHER", "/kaggle/input/weather/weather.csv"), stride=6, n_cov=20),
    "Electricity": dict(path=os.environ.get("HH_ELECTRICITY", "/kaggle/input/electricity/electricity.csv"), stride=1, n_cov=20),
}
ABLATE_ALL = True      # run every model (not only the LSTM) at every information lag
COMPARE_SHIFT = 1                      # corrected convention
ABLATION_K = (-2, -1, 0)              # LSTM only; shift = COMPARE_SHIFT + K * (shortest horizon in rows)
# => Delhi: -1,0,1 (days).  ETTh*: -47,-23,1 rows, i.e. inputs end 2 days, 1 day, 0 days before the origin,
#    which is the same "one horizon-unit" design as Delhi (a 1-hour shift on a 24-hour horizon would test nothing).
MODELS = ["LSTM", "LSTM+anchor", "TFT", "TFT+anchor", "DLinear", "DLinear+anchor"]
if os.environ.get("HH_MODELS"):            # run only some models in this session, e.g. HH_MODELS="TFT,TFT+anchor"
    MODELS = [m.strip() for m in os.environ["HH_MODELS"].split(",") if m.strip()]
if os.environ.get("HH_TFT_LR"):           # skip the TFT learning-rate search, e.g. HH_TFT_LR=0.0003
    LR_GRID["TFT"] = [float(os.environ["HH_TFT_LR"])]
BOOT_REPS = 1000

STATIONS = ["Anand_Vihar", "ITO", "Punjabi_Bagh", "RK_Puram"]
POLL = ["PM2.5 (µg/m³)", "PM10 (µg/m³)", "NO2 (µg/m³)", "SO2 (µg/m³)", "CO (mg/m³)", "Ozone (µg/m³)"]
MET = ["AT (°C)", "RH (%)", "WS (m/s)", "WD (deg)", "BP (mmHg)"]
DELHI_CAL = ["month", "day_of_week", "is_weekend", "day_of_year"]
ETT_COV = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]

LOG = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


# ============================== DATA ==============================
def load_raw(name):
    if name == "Delhi":
        df = pd.read_csv(DELHI_CSV, parse_dates=["ds"]).sort_values(["unique_id", "ds"]).reset_index(drop=True)
        series = []
        for s in STATIONS:
            g = df[df.unique_id == s].reset_index(drop=True)
            sp = g["split"].values
            ntr, nva = int((sp == "train").sum()), int((sp == "val").sum())
            assert (sp[:ntr] == "train").all() and (sp[ntr:ntr + nva] == "val").all() \
                and (sp[ntr + nva:] == "test").all(), "split column is not chronological"
            series.append(dict(name=s, y=g["y"].values.astype(np.float64),
                               cov=g[POLL + MET].values.astype(np.float64),
                               cal=g[DELHI_CAL].values.astype(np.float64),
                               i_train=ntr, i_val=ntr + nva))
        return dict(name=name, series=series, L=60, H=[1, 3, 7, 14], period=7, bs=64, eval_bs=256)
    if name in GENERIC:
        g = GENERIC[name]; df = pd.read_csv(g["path"])
        # The public Weather file marks missing sensor readings with -9999 (also present in OT). Treat them as missing and
        # interpolate in time BEFORE subsampling, otherwise they dominate the scaler and the errors.
        num = df.columns.difference(["date"])
        df[num] = df[num].mask(df[num] <= -9000).interpolate(limit_direction="both")
        df = df.iloc[::g["stride"]].reset_index(drop=True)
        cov_cols = [c for c in df.columns if c not in ("date", "OT")][: g["n_cov"]]
    else:
        df = pd.read_csv(ETT_SRC.format(name)); cov_cols = ETT_COV
    d = pd.to_datetime(df["date"])
    cal = np.stack([d.dt.hour, d.dt.dayofweek, d.dt.month, (d.dt.dayofweek >= 5).astype(int)], 1).astype(np.float64)
    n = len(df); i_tr, i_va = int(n * 0.7), int(n * 0.85)
    ser = [dict(name=name, y=df["OT"].values.astype(np.float64), cov=df[cov_cols].values.astype(np.float64),
                cal=cal, i_train=i_tr, i_val=i_va)]
    if name == "ETTm1":
        return dict(name=name, series=ser, L=1344, H=[96, 192, 672, 1344], period=96, bs=32, eval_bs=16)
    return dict(name=name, series=ser, L=336, H=[24, 48, 168, 336], period=24, bs=64, eval_bs=128)


def prepare(raw):
    """Fit scalers on TRAIN rows only; store scaled arrays."""
    S = raw["series"]
    ty = np.concatenate([s["y"][:s["i_train"]] for s in S])
    tc = np.concatenate([s["cov"][:s["i_train"]] for s in S])
    tk = np.concatenate([s["cal"][:s["i_train"]] for s in S])
    mu, sd = ty.mean(), ty.std() + 1e-8
    cm, cs = tc.mean(0), tc.std(0) + 1e-8
    km, ks = tk.mean(0), tk.std(0) + 1e-8
    for s in S:
        yz = (s["y"] - mu) / sd
        s["yz"] = yz.astype(np.float32)
        s["X"] = np.concatenate([yz[:, None], (s["cov"] - cm) / cs], 1).astype(np.float32)
        s["calz"] = ((s["cal"] - km) / ks).astype(np.float32)
    raw["mu"], raw["sd"] = float(mu), float(sd)
    raw["C"], raw["ns"] = S[0]["X"].shape[1], S[0]["calz"].shape[1]
    return raw


def abl_shifts(raw):
    return [COMPARE_SHIFT + k * raw["H"][0] for k in ABLATION_K]


def make_origins(raw):
    L, mh = raw["L"], max(raw["H"])
    t0 = L + max(1, 1 - min(abl_shifts(raw)))      # earliest origin that has a full window for every shift
    out = {"train": [], "val": [], "test": []}
    for sid, s in enumerate(raw["series"]):
        n = len(s["y"]); t = np.arange(t0, n - mh)
        tr = t[(t < s["i_train"]) & (t + mh < s["i_train"])]
        va = t[(t >= s["i_train"]) & (t < s["i_val"]) & (t + mh < s["i_val"])]
        te = t[t >= s["i_val"]]
        for k, a in (("train", tr), ("val", va), ("test", te)):
            out[k].append(np.stack([np.full(len(a), sid), a], 1))
    return {k: np.concatenate(v).astype(np.int64) for k, v in out.items()}


def _gather(raw, org, fn):
    out = np.zeros((len(org), len(raw["H"])))
    for sid in np.unique(org[:, 0]):
        m = org[:, 0] == sid
        out[m] = fn(raw["series"][sid], org[m, 1])
    return out


def truth(raw, org):
    H = raw["H"]
    return _gather(raw, org, lambda s, t: np.stack([s["y"][t + h] for h in H], 1))


def baseline_preds(raw, org, shift):
    H, P = raw["H"], raw["period"]
    same = _gather(raw, org, lambda s, t: np.repeat(s["y"][t + shift - 1][:, None], len(H), 1))
    canon = _gather(raw, org, lambda s, t: np.repeat(s["y"][t][:, None], len(H), 1))
    ks = [int(math.ceil((h + 1 - shift) / P)) for h in H]
    snaive = _gather(raw, org, lambda s, t: np.stack([s["y"][t + h - k * P] for h, k in zip(H, ks)], 1))
    mean = np.full((len(org), len(H)), raw["mu"])
    return {"Persistence(same-info)": same, "Persistence(y[t])": canon, "SeasonalNaive": snaive, "TrainMean": mean}


def rmse_mae(pred, y):
    e = pred - y
    return np.sqrt((e ** 2).mean(0)), np.abs(e).mean(0)


# ============================== STATS ==============================
def ranks(a):
    return np.argsort(np.argsort(a)).astype(float)

def spearman(a, b):
    ra, rb = ranks(np.asarray(a)), ranks(np.asarray(b))
    if ra.std() == 0 or rb.std() == 0: return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])

def kendall(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); c = d = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            s_ = (a[i] - a[j]) * (b[i] - b[j]); c += s_ > 0; d += s_ < 0
    return (c - d) / max(c + d, 1)

def growth(r):
    r = np.asarray(r); return (r[..., -1] - r[..., 0]) / r[..., 0] * 100

def block_bootstrap_rmse_diff(sqA, sqB, tid, block, reps=1000, seed=0):
    """Paired moving-block bootstrap over TIME BLOCKS (all series in a block are resampled together).
    Returns point difference and 95% CI of RMSE_A - RMSE_B per horizon."""
    rng = np.random.default_rng(seed)
    b = tid // block; ub, inv = np.unique(b, return_inverse=True); nb = len(ub)
    H = sqA.shape[1]
    sA, sB, cnt = np.zeros((nb, H)), np.zeros((nb, H)), np.zeros(nb)
    np.add.at(sA, inv, sqA); np.add.at(sB, inv, sqB); np.add.at(cnt, inv, 1)
    point = np.sqrt(sqA.mean(0)) - np.sqrt(sqB.mean(0))
    d = np.zeros((reps, H))
    for i in range(reps):
        idx = rng.integers(0, nb, nb)
        n = cnt[idx].sum()
        d[i] = np.sqrt(sA[idx].sum(0) / n) - np.sqrt(sB[idx].sum(0) / n)
    return point, np.percentile(d, 2.5, axis=0), np.percentile(d, 97.5, axis=0)


# ============================== ORCHESTRATION ==============================
def fmt(m, s=None, p=2):
    return f"{m:.{p}f}" if s is None else f"{m:.{p}f}±{s:.{p}f}"

def main(runner, preset=None):
    cfg = dict(PRESETS[preset or PRESET]); seeds = cfg["seeds"]
    # Run one dataset per Kaggle session to stay inside the time limit:  HH_DATASETS=Electricity  HH_SEEDS=5
    if os.environ.get("HH_DATASETS"): cfg["datasets"] = [d.strip() for d in os.environ["HH_DATASETS"].split(",") if d.strip()]
    if os.environ.get("HH_SEEDS"): seeds = list(range(int(os.environ["HH_SEEDS"]))); cfg["seeds"] = seeds
    os.makedirs(OUT, exist_ok=True)
    rows, sqs, bsqs, meta = [], {}, {}, {}
    t0 = time.time()
    for dsname in cfg["datasets"]:
        raw = prepare(load_raw(dsname)); org = make_origins(raw); H = raw["H"]
        Yte = truth(raw, org["test"]); tid = org["test"][:, 1]
        abl = abl_shifts(raw); meta[dsname] = dict(abl=abl, H=H, tid=tid, block=2 * max(H), n_test=len(Yte))
        log(f"\n=== {dsname}: origins train {len(org['train'])} val {len(org['val'])} test {len(org['test'])} | "
            f"horizons {H} | L={raw['L']} | channels {raw['C']} ===")
        for sh in sorted(set(abl + [COMPARE_SHIFT])):
            for bn, bp in baseline_preds(raw, org["test"], sh).items():
                r, m = rmse_mae(bp, Yte)
                rows.append(dict(dataset=dsname, model=bn, shift=sh, seed=-1, lr=0, epochs=0, best_val=np.nan,
                                 **{f"rmse_{i}": r[i] for i in range(len(H))}, **{f"mae_{i}": m[i] for i in range(len(H))}))
                bsqs[(dsname, bn, sh)] = (bp - Yte) ** 2
        cache = {}
        def run(kind, shift, seed, lr):
            key = (kind, shift, seed, lr)
            if key not in cache:
                tt = time.time()
                res = runner(raw, org, kind, shift, seed, lr)
                cache[key] = res
                # persist every run immediately, so a Kaggle time-out never loses finished work
                os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
                np.save(os.path.join(OUT, "runs", f"{dsname}__{kind}__{shift}__{seed}__{lr:g}.npy"), res["sq"])
                rec = pd.DataFrame([dict(dataset=dsname, model=kind, shift=shift, seed=seed, lr=lr, epochs=res["epochs"],
                                         best_val=res["best_val"], **{f"rmse_{i}": res["rmse"][i] for i in range(len(H))},
                                         **{f"mae_{i}": res["mae"][i] for i in range(len(H))})])
                lp = os.path.join(OUT, "runs_log.csv"); rec.to_csv(lp, mode="a", header=not os.path.exists(lp), index=False)
                log(f"  [{time.time()-t0:7.0f}s] {dsname} {kind:12s} shift={shift:+d} seed={seed} lr={lr:g} "
                    f"epochs={res['epochs']:2d} val={res['best_val']:.4f} RMSE={np.round(res['rmse'], 2)} ({time.time()-tt:.0f}s)")
            return cache[key]
        # light LR selection at COMPARE_SHIFT, seed 0, by validation loss
        lr_of = {}
        for kind in MODELS:
            vals = {lr: run(kind, COMPARE_SHIFT, seeds[0], lr)["best_val"] for lr in LR_GRID[kind.split("+")[0]]}
            lr_of[kind] = min(vals, key=vals.get)
            log(f"  chosen lr for {kind}: {lr_of[kind]:g}  (val losses {vals})")
        plan = [(k, COMPARE_SHIFT) for k in MODELS] + [(k, s) for k in (MODELS if ABLATE_ALL else ["LSTM"]) for s in abl if s != COMPARE_SHIFT]
        for kind, sh in plan:
            lst = []
            for sd in seeds:
                res = run(kind, sh, sd, lr_of[kind])
                rows.append(dict(dataset=dsname, model=kind, shift=sh, seed=sd, lr=lr_of[kind], epochs=res["epochs"],
                                 best_val=res["best_val"], **{f"rmse_{i}": res["rmse"][i] for i in range(len(H))},
                                 **{f"mae_{i}": res["mae"][i] for i in range(len(H))}))
                lst.append(res["sq"])
            sqs[(dsname, kind, sh)] = np.mean(lst, 0)     # seed-averaged squared errors
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "results_raw_partial.csv"), index=False)   # checkpoint
        # per-dataset squared errors (needed for the bootstrap), saved immediately so a crash later loses nothing
        np.savez_compressed(os.path.join(OUT, f"sqerr_{dsname}.npz"),
                            **{"|".join(map(str, k)): v for k, v in list(sqs.items()) + list(bsqs.items()) if k[0] == dsname})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "results_raw.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "sqerr.npz"), **{"|".join(map(str, k)): v for k, v in sqs.items()})
    try:
        report(df, sqs, bsqs, meta, cfg)
    except Exception as e:      # a partial model subset (HH_MODELS) cannot make every comparison; the data are already saved
        log(f"[report skipped: {type(e).__name__}: {e}]  (results_raw.csv and runs_log.csv are complete)")
    with open(os.path.join(OUT, "summary.txt"), "w") as f: f.write("\n".join(LOG))
    import shutil; shutil.make_archive(OUT, "zip", OUT)
    log(f"\nDone. Everything is in {OUT}/ and {OUT}.zip")


def report(df, sqs, bsqs, meta, cfg):
    for ds, m in meta.items():
        H = m["H"]; rc = [f"rmse_{i}" for i in range(len(H))]
        hdr = "  ".join(f"t+{h}" for h in H)
        sub = df[df.dataset == ds]
        log(f"\n\n################ {ds} ################")
        # ---- 1. shift ablation (LSTM)
        log(f"\n[1] INFORMATION-LAG ABLATION  (mean±std over seeds)   RMSE at: {hdr}   | growth t+{H[0]}→t+{H[-1]}")
        for kind in (MODELS if ABLATE_ALL else ["LSTM"]):
            for sh in m["abl"]:
                g = sub[(sub.model == kind) & (sub["shift"] == sh)]
                if len(g) == 0: continue
                r = g[rc].values; gr = growth(r)
                pr = sub[(sub.model == "Persistence(same-info)") & (sub["shift"] == sh)][rc].values[0]
                log(f"  {kind:14s} inputs end {sh-1:+d} rows vs origin: " + "  ".join(fmt(r[:, i].mean(), r[:, i].std()) for i in range(len(H)))
                    + f"  | growth {gr.mean():+.1f}±{gr.std():.1f}%   (same-info persistence growth {growth(pr):+.1f}%)")
        # ---- 2. comparison at corrected convention
        log(f"\n[2] COMPARISON at shift={COMPARE_SHIFT} (inputs end at origin day t).   RMSE at {hdr} | growth | mean RMSE | skill vs persistence per horizon")
        pers = sub[(sub.model == "Persistence(same-info)") & (sub["shift"] == COMPARE_SHIFT)][rc].values[0]
        names, gro, mr = [], [], []
        for bn in ["Persistence(same-info)", "SeasonalNaive", "TrainMean"]:
            r = sub[(sub.model == bn) & (sub["shift"] == COMPARE_SHIFT)][rc].values[0]
            log(f"  {bn:24s}: " + "  ".join(fmt(x) for x in r) + f" | {growth(r):+7.1f}% | {r.mean():6.2f} | skill " + " ".join(f"{1-r[i]/pers[i]:+.2f}" for i in range(len(H))))
            if bn != "TrainMean": names.append(bn); gro.append(growth(r)); mr.append(r.mean())
        for kind in MODELS:
            r = sub[(sub.model == kind) & (sub["shift"] == COMPARE_SHIFT)][rc].values
            gr = growth(r)
            log(f"  {kind:24s}: " + "  ".join(fmt(r[:, i].mean(), r[:, i].std()) for i in range(len(H)))
                + f" | {gr.mean():+6.1f}±{gr.std():.1f}% | {r.mean(1).mean():6.2f} | skill " + " ".join(f"{1-r[:, i].mean()/pers[i]:+.2f}" for i in range(len(H))))
            names.append(kind); gro.append(gr.mean()); mr.append(r.mean(1).mean())
        log(f"  rank agreement (Spearman) between growth% and mean RMSE across {len(names)} forecasters: {spearman(gro, mr):+.2f}"
            f"   (+1 same ordering, -1 reversed; with so few models treat as descriptive)")
        # ---- 3. block bootstrap
        log(f"\n[3] PAIRED BLOCK BOOTSTRAP of RMSE differences (seed-averaged squared errors; 95% CI; block={meta[ds]['block']} steps)")
        tid = meta[ds]["tid"]; blk = meta[ds]["block"]
        pairs = [("TFT", "LSTM"), ("TFT+anchor", "LSTM+anchor"), ("LSTM+anchor", "LSTM")] + [(k, "Persistence(same-info)") for k in MODELS]
        for a, b in pairs:
            A = sqs.get((ds, a, COMPARE_SHIFT)); B = sqs.get((ds, b, COMPARE_SHIFT)) if b in MODELS else bsqs[(ds, b, COMPARE_SHIFT)]
            if A is None or B is None: continue
            p, lo, hi = block_bootstrap_rmse_diff(A, B, tid, blk, BOOT_REPS)
            log(f"  RMSE({a}) - RMSE({b}): " + "  ".join(f"t+{H[i]}: {p[i]:+.2f} [{lo[i]:+.2f},{hi[i]:+.2f}]{'*' if lo[i]>0 or hi[i]<0 else ''}" for i in range(len(H))))
        log("  (* = CI excludes 0; negative = first model better)")
        # ---- 4. are rankings stable across information lags?  (the missing positive result for the protocol)
        if ABLATE_ALL:
            log(f"\n[4] RANKING STABILITY ACROSS INFORMATION LAGS  (Kendall tau between the ranking at lag 0 and at the staler lags)")
            abl = m["abl"]; kinds = [k for k in MODELS if all(len(sub[(sub.model == k) & (sub["shift"] == s_)]) for s_ in abl)]
            def stat(kind, sh):
                if kind == "Persistence":
                    r = sub[(sub.model == "Persistence(same-info)") & (sub["shift"] == sh)][rc].values[0]
                else:
                    r = sub[(sub.model == kind) & (sub["shift"] == sh)][rc].values.mean(0)
                return r.mean(), growth(r), 1 - r[-1] / sub[(sub.model == "Persistence(same-info)") & (sub["shift"] == sh)][rc].values[0][-1]
            ks = kinds + ["Persistence"]
            base = {k: stat(k, COMPARE_SHIFT) for k in ks}
            for sh in abl:
                if sh == COMPARE_SHIFT: continue
                cur = {k: stat(k, sh) for k in ks}
                tm = kendall([base[k][0] for k in ks], [cur[k][0] for k in ks])
                tg = kendall([base[k][1] for k in ks], [cur[k][1] for k in ks])
                ts = kendall([base[k][2] for k in ks], [cur[k][2] for k in ks])
                log(f"  lag shift {sh}: tau(mean RMSE) {tm:+.2f} | tau(longest-horizon skill) {ts:+.2f} | tau(growth) {tg:+.2f}   over {len(ks)} forecasters")


# ============================== TORCH PART ==============================
def make_torch_runner():
    import torch, torch.nn as nn, torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device:", DEV)

    class WinDS(Dataset):
        def __init__(self, raw, origins, shift):
            self.raw, self.o, self.sh = raw, origins, shift
            self.L, self.H, self.mh = raw["L"], raw["H"], max(raw["H"])
        def __len__(self): return len(self.o)
        def __getitem__(self, i):
            sid, t = self.o[i]; s = self.raw["series"][sid]
            x = s["X"][t - self.L + self.sh: t + self.sh]
            st = s["calz"][t]
            fut = s["calz"][t + 1: t + 1 + self.mh]
            y = s["yz"][[t + h for h in self.H]]
            return torch.from_numpy(x), torch.from_numpy(st), torch.from_numpy(fut), torch.from_numpy(y)

    class GLU(nn.Module):
        def __init__(self, d): super().__init__(); self.fc = nn.Linear(d, 2 * d)
        def forward(self, x):
            h = self.fc(x); k = h.shape[-1] // 2
            return h[..., :k] * torch.sigmoid(h[..., k:])

    class GRN(nn.Module):
        def __init__(self, d_in, d_hid, d_out, drop, ctx=None):
            super().__init__()
            self.fc1 = nn.Linear(d_in + (ctx or 0), d_hid); self.fc2 = nn.Linear(d_hid, d_out)
            self.gate = GLU(d_out); self.norm = nn.LayerNorm(d_out); self.drop = nn.Dropout(drop)
            self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        def forward(self, x, ctx=None):
            h = x if ctx is None else torch.cat([x, ctx], -1)
            h = self.drop(self.fc2(F.elu(self.fc1(h))))
            return self.norm(self.gate(h) + self.skip(x))

    class VSN(nn.Module):
        def __init__(self, n, d, dh, drop, ctx):
            super().__init__()
            self.grns = nn.ModuleList([GRN(d, dh, d, drop) for _ in range(n)])
            self.sel = GRN(n * d, dh, n, drop, ctx=ctx)
        def forward(self, xs, ctx):
            pr = [g(x) for g, x in zip(self.grns, xs)]
            w = torch.softmax(self.sel(torch.cat(pr, -1), ctx), -1)           # (..., n)
            return (torch.stack(pr, -1) * w.unsqueeze(-2)).sum(-1)            # (..., d)

    class MHA(nn.Module):
        def __init__(self, d, nh, drop):
            super().__init__(); self.nh, self.dk = nh, d // nh
            self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
            self.v, self.o = nn.Linear(d, self.dk), nn.Linear(self.dk, d); self.drop = nn.Dropout(drop)
        def forward(self, q, k, v):
            B, Tq, _ = q.shape
            Q = self.q(q).view(B, Tq, self.nh, self.dk).transpose(1, 2)
            K = self.k(k).view(B, -1, self.nh, self.dk).transpose(1, 2)
            a = self.drop(torch.softmax(Q @ K.transpose(-2, -1) / math.sqrt(self.dk), -1)).mean(1)
            return self.o(a @ self.v(v))

    class TFTNet(nn.Module):
        def __init__(self, C, n_cal, h_idx, d=64, nh=4, drop=0.2):
            super().__init__()
            dh = 2 * d; self.C, self.n_cal, self.h_idx = C, n_cal, list(h_idx)
            self.static = GRN(n_cal, dh, d, drop)
            self.c_sel, self.c_enr, self.c_h, self.c_c = [GRN(d, dh, d, drop) for _ in range(4)]
            self.enc_emb = nn.ModuleList([nn.Linear(1, d) for _ in range(C)])
            self.dec_emb = nn.ModuleList([nn.Linear(1, d) for _ in range(n_cal)])
            self.enc_vsn, self.dec_vsn = VSN(C, d, dh, drop, d), VSN(n_cal, d, dh, drop, d)
            self.lstm_enc, self.lstm_dec = nn.LSTM(d, d, batch_first=True), nn.LSTM(d, d, batch_first=True)
            self.g_enc, self.g_dec, self.g_att, self.g_ff = GLU(d), GLU(d), GLU(d), GLU(d)
            self.n_enc, self.n_dec, self.n_att, self.n_ff = [nn.LayerNorm(d) for _ in range(4)]
            self.enrich = GRN(d, dh, d, drop, ctx=d); self.attn = MHA(d, nh, drop)
            self.ff = GRN(d, dh, d, drop); self.out = nn.Linear(d, 1)
        def forward(self, xs, st, xf):
            B, L, C = xs.shape; mh = xf.shape[1]
            sc = self.static(st)
            ctx_sel, ctx_enr = self.c_sel(sc), self.c_enr(sc)
            h0, c0 = self.c_h(sc).unsqueeze(0).contiguous(), self.c_c(sc).unsqueeze(0).contiguous()
            ein = self.enc_vsn([self.enc_emb[i](xs[:, :, i:i + 1]) for i in range(C)], ctx_sel.unsqueeze(1).expand(-1, L, -1))
            eo, (hn, cn) = self.lstm_enc(ein, (h0, c0))
            eo = self.n_enc(self.g_enc(eo) + ein)
            din = self.dec_vsn([self.dec_emb[i](xf[:, :, i:i + 1]) for i in range(self.n_cal)], ctx_sel.unsqueeze(1).expand(-1, mh, -1))
            do, _ = self.lstm_dec(din, (hn, cn))
            do = self.n_dec(self.g_dec(do) + din)
            de = self.enrich(do, ctx_enr.unsqueeze(1).expand(-1, mh, -1))
            at = self.n_att(self.g_att(self.attn(de, eo, eo)) + de)
            ff = self.n_ff(self.g_ff(self.ff(at)) + at)
            return self.out(ff).squeeze(-1)[:, self.h_idx]

    class LSTMNet(nn.Module):
        def __init__(self, C, n_cal, nH, hid=64, layers=2, emb=16, drop=0.2):
            super().__init__()
            self.lstm = nn.LSTM(C, hid, layers, batch_first=True, dropout=drop)
            self.st = nn.Sequential(nn.Linear(n_cal, emb), nn.ReLU(), nn.Dropout(drop))
            self.trunk = nn.Sequential(nn.Linear(hid + emb, hid), nn.ReLU(), nn.Dropout(drop))
            self.head = nn.Linear(hid, nH)
        def forward(self, xs, st, xf):
            _, (h, _) = self.lstm(xs)
            return self.head(self.trunk(torch.cat([h[-1], self.st(st)], 1)))

    class DLinearNet(nn.Module):
        """DLinear (Zeng et al. 2023): moving-average trend + remainder, one linear map each, target channel only."""
        def __init__(self, L, nH, k=25):
            super().__init__(); self.k = k; self.ls, self.lt = nn.Linear(L, nH), nn.Linear(L, nH)
        def forward(self, xs, st, xf):
            x = xs[:, :, 0]
            tr = F.avg_pool1d(F.pad(x.unsqueeze(1), (self.k // 2, self.k // 2), mode="replicate"), self.k, 1).squeeze(1)
            return self.ls(x - tr) + self.lt(tr)

    class PatchTSTNet(nn.Module):
        """Compact PatchTST-style model (Nie et al. 2023): channel-independent, target channel only, instance normalisation,
        patching (length 16, stride 8), Transformer encoder, flatten head. Not the official implementation."""
        def __init__(self, L, nH, patch=16, stride=8, d=64, heads=4, layers=2, drop=0.1):
            super().__init__(); self.patch, self.stride = patch, stride; self.anchored = False
            n = (L + stride - patch) // stride + 1
            self.emb = nn.Linear(patch, d); self.pos = nn.Parameter(torch.zeros(1, n, d)); self.drop = nn.Dropout(drop)
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True), layers)
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(n * d, nH))
        def forward(self, xs, st, xf):
            x = xs[:, :, 0]; mu = x.mean(1, keepdim=True); sd = x.std(1, keepdim=True) + 1e-5; x = (x - mu) / sd
            x = F.pad(x, (0, self.stride), mode="replicate").unfold(1, self.patch, self.stride)
            z = self.enc(self.drop(self.emb(x) + self.pos))
            if self.anchored: return self.head(z) * sd      # correction to the last value: the level mu is added by the anchor, not twice
            return self.head(z) * sd + mu

    class NHiTSNet(nn.Module):
        """Compact N-HiTS-style model (Challu et al. 2023): stacks of MLP blocks with multi-rate input pooling and doubly
        residual backcast/forecast, outputs produced directly at the requested horizons (no interpolation). Not the official code."""
        def __init__(self, L, nH, pools=(8, 4, 1), hid=256):
            super().__init__(); self.pools = pools; self.L = L
            self.mlps = nn.ModuleList(); self.back = nn.ModuleList(); self.fore = nn.ModuleList()
            for k in pools:
                n = L // k
                self.mlps.append(nn.Sequential(nn.Linear(n, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU()))
                self.back.append(nn.Linear(hid, L)); self.fore.append(nn.Linear(hid, nH))
        def forward(self, xs, st, xf):
            r = xs[:, :, 0]; out = 0
            for k, mlp, b, f in zip(self.pools, self.mlps, self.back, self.fore):
                z = F.max_pool1d(r.unsqueeze(1), k, k, ceil_mode=False).squeeze(1) if k > 1 else r
                z = z[:, -(self.L // k):]; h = mlp(z); r = r - b(h); out = out + f(h)
            return out

    class Anchored(nn.Module):
        def __init__(self, base): super().__init__(); self.base = base
        def forward(self, xs, st, xf): return self.base(xs, st, xf) + xs[:, -1, 0:1]

    def build(kind, raw):
        base = kind.split("+")[0]
        if base == "LSTM": m = LSTMNet(raw["C"], raw["ns"], len(raw["H"]))
        elif base == "DLinear": m = DLinearNet(raw["L"], len(raw["H"]))
        elif base == "PatchTST": m = PatchTSTNet(raw["L"], len(raw["H"]))
        elif base == "NHiTS": m = NHiTSNet(raw["L"], len(raw["H"]))
        else: m = TFTNet(raw["C"], raw["ns"], [h - 1 for h in raw["H"]], drop=TFT_DROP)
        if kind.endswith("+anchor"):
            if base == "PatchTST": m.anchored = True
            return Anchored(m)
        return m

    ds_cache = {}
    def datasets(raw, org, shift):
        key = (raw["name"], shift)
        if key not in ds_cache: ds_cache[key] = {k: WinDS(raw, org[k], shift) for k in org}
        return ds_cache[key]

    def predict(model, ds, bs):
        model.eval(); out = []
        with torch.no_grad():
            for xs, st, xf, y in DataLoader(ds, batch_size=bs):
                out.append(model(xs.to(DEV), st.to(DEV), xf.to(DEV)).float().cpu().numpy())
        return np.concatenate(out)

    def runner(raw, org, kind, shift, seed, lr):
        torch.manual_seed(seed); np.random.seed(seed)
        D = datasets(raw, org, shift)
        model = build(kind, raw).to(DEV)
        base_lr = lr
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
        ltr = DataLoader(D["train"], batch_size=raw["bs"], shuffle=True)
        best, best_sd, bad, ep, step = 1e18, None, 0, 0, 0
        for ep in range(1, MAX_EPOCHS + 1):
            model.train()
            for xs, st, xf, y in ltr:
                xs, st, xf, y = xs.to(DEV), st.to(DEV), xf.to(DEV), y.to(DEV)
                step += 1
                if step <= WARMUP_STEPS:
                    for g in opt.param_groups: g["lr"] = base_lr * step / WARMUP_STEPS
                opt.zero_grad(); F.mse_loss(model(xs, st, xf), y).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            # validation loss in scaled units
            v = 0.0; n = 0
            with torch.no_grad():
                for xs, st, xf, y in DataLoader(D["val"], batch_size=raw["eval_bs"]):
                    p = model(xs.to(DEV), st.to(DEV), xf.to(DEV))
                    v += F.mse_loss(p, y.to(DEV), reduction="sum").item(); n += y.numel()
            v /= n; sch.step(v)
            if v < best - 1e-6:
                best, bad = v, 0; best_sd = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE: break
        model.load_state_dict(best_sd)
        pt = predict(model, D["test"], raw["eval_bs"]) * raw["sd"] + raw["mu"]
        Yte = truth(raw, org["test"])
        r, m = rmse_mae(pt, Yte)
        return dict(rmse=r, mae=m, sq=(pt - Yte) ** 2, best_val=best, epochs=ep)
    return runner


if __name__ == "__main__":
    main(make_torch_runner())
