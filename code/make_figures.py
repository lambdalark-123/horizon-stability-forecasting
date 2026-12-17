import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import os
os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "legend.frameon": False,
                     "savefig.dpi": 300, "figure.dpi": 150})
COL = {"LSTM": "#0072B2", "TFT-style": "#D55E00", "Ridge": "#009E73", "LightGBM": "#CC79A7", "Persistence": "#222222"}
DS = ["Delhi", "ETTh1", "ETTh2"]
HL = {"Delhi": ["1", "3", "7", "14"], "ETTh1": ["24", "48", "168", "336"], "ETTh2": ["24", "48", "168", "336"]}
UNIT = {"Delhi": "day", "ETTh1": "h", "ETTh2": "h"}
rc = [f"rmse_{i}" for i in range(4)]

nn = pd.read_csv("/tmp/hz2/results_raw.csv"); cp = pd.read_csv("cpu_results.csv")
nn["family"] = nn.model.map({"LSTM": "LSTM", "LSTM+anchor": "LSTM", "TFT": "TFT-style", "TFT+anchor": "TFT-style"})
nn["anchor"] = nn.model.str.contains("anchor")
nnl = nn[nn.model.isin(["LSTM", "LSTM+anchor", "TFT", "TFT+anchor"])].copy()
cp["family"] = cp.model.str.replace("+anchor", "", regex=False); cp["anchor"] = cp.model.str.contains("anchor")
allm = pd.concat([nnl[["dataset", "family", "anchor", "shift", "seed"] + rc], cp[cp.model != "Persistence"][["dataset", "family", "anchor", "shift", "seed"] + rc]])
pers = pd.concat([nn[nn.model == "Persistence(same-info)"], cp[cp.model == "Persistence"]]).drop_duplicates(["dataset", "shift"])
pers = pers[["dataset", "shift"] + rc]
growth = lambda df: (df.rmse_3 / df.rmse_0 - 1) * 100
allm["growth"] = growth(allm); pers["growth"] = growth(pers)
shifts = {ds: sorted(allm[allm.dataset == ds]["shift"].unique()) for ds in DS}
LAG = {-1: 2, 0: 1, 1: 0, -47: 2, -23: 1}      # information lag in "days" relative to the origin


def lagof(ds, s): return {0: None}.get(0) or (dict(zip(shifts[ds], [2, 1, 0]))[s])

# ---------- Fig 1: convention schematic
fig, ax = plt.subplots(figsize=(7.2, 2.3)); ax.set_xlim(-0.5, 12.4); ax.set_ylim(-0.4, 3.9); ax.axis("off")
ax.annotate("", xy=(12.2, 0.5), xytext=(0, 0.5), arrowprops=dict(arrowstyle="->", lw=0.8))
for d in range(0, 12): ax.plot([d, d], [0.43, 0.57], color="k", lw=0.6)
ax.text(12.25, 0.5, "day", va="center", fontsize=7)
t0 = 4; ax.plot([t0], [0.5], "o", color="k", ms=5); ax.text(t0, 0.12, "origin  $t$", ha="center", fontsize=7.5)
for h, lab in zip([1, 3, 7], ["$t{+}1$", "$t{+}3$", "$t{+}7$"]):
    ax.plot([t0 + h], [0.5], "s", color="#D55E00", ms=4); ax.text(t0 + h, 0.12, lab, ha="center", fontsize=7, color="#D55E00")
rows = [("inputs end at $t$  (shift +1,  matches persistence $\\hat y_{t+h}=y_t$)", 4, 3.2, "#009E73"),
        ("inputs end at $t{-}1$  (shift 0,  DELCON LSTM notebook)", 3, 2.5, "#E69F00"),
        ("inputs end at $t{-}2$  (shift $-1$)", 2, 1.8, "#999999")]
for text, end, y, c in rows:
    ax.add_patch(plt.Rectangle((-0.4, y - 0.18), end + 0.4, 0.36, color=c, alpha=0.85, lw=0))
    ax.text(end + 0.15, y, text, va="center", fontsize=7.3, bbox=dict(fc="white", ec="none", pad=1.2), zorder=5)
    ax.plot([end, end], [y - 0.2, 0.55], ls=":", color=c, lw=0.8)
ax.text(-0.4, 3.75, "input window (last $L$ days)", fontsize=7, va="center", style="italic")
fig.savefig("figs/fig1_conventions.png", bbox_inches="tight"); fig.savefig("figs/fig1_conventions.pdf", bbox_inches="tight"); plt.close()

# ---------- Fig 2: synthetic AR(1)
S = json.load(open("synthetic_results.json")); ks = S["k"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax = axs[0]
ax.plot(ks, S["theory_growth"], "-", color=COL["LSTM"], lw=1.6, label="Bayes-optimal (closed form)")
ax.plot(ks, S["ols_growth"], "o", color=COL["LSTM"], mfc="white", ms=5, label="Direct OLS forecaster")
ax.plot(ks, S["persist_growth"], "--", color=COL["Persistence"], lw=1.2, label="Persistence")
ax.plot(ks, S["weak_growth"], "-", color=COL["TFT-style"], lw=1.4, label="Half-strength forecaster")
ax.set_xlabel("input lag $k$ (steps between last observation and origin)"); ax.set_ylabel("growth in RMSE, $h{=}1\\to14$ (%)")
ax.set_xticks(ks); ax.legend(loc="upper right"); ax.set_title("(a) growth shrinks as inputs get staler")
ax = axs[1]
for k, c in zip(ks, plt.cm.Blues(np.linspace(0.35, 0.95, len(ks)))):
    ax.plot(range(4), S["theory_rmse"][k], "-o", color=c, ms=3, lw=1.2, label=f"$k={k}$")
ax.plot(range(4), S["weak_rmse"][0], "-", color=COL["TFT-style"], lw=1.2, label="half-strength, $k{=}0$")
ax.set_xticks(range(4)); ax.set_xticklabels(["1", "3", "7", "14"]); ax.set_xlabel("horizon $h$"); ax.set_ylabel("RMSE")
ax.legend(ncol=2, loc="lower right"); ax.set_title("(b) the long-horizon error barely moves")
fig.tight_layout(); fig.savefig("figs/fig2_synthetic.png", bbox_inches="tight"); fig.savefig("figs/fig2_synthetic.pdf", bbox_inches="tight"); plt.close()

# ---------- Fig 3: shift ablation (growth on top, longest-horizon RMSE below)
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4))
for j, ds in enumerate(DS):
    sh = shifts[ds]; x = np.arange(3)
    for fam in ["LSTM", "Ridge", "LightGBM"]:
        g = allm[(allm.dataset == ds) & (allm.family == fam) & (~allm.anchor)].groupby("shift")[["growth", "rmse_3"]].agg(["mean", "std"]).loc[sh]
        for r, key in enumerate(["growth", "rmse_3"]):
            m, s = g[(key, "mean")].values, g[(key, "std")].fillna(0).values
            axs[r, j].errorbar(x, m, yerr=s, color=COL[fam], marker="o", ms=3.5, lw=1.2, capsize=2, label=fam)
    p = pers[pers.dataset == ds].set_index("shift").loc[sh]
    axs[0, j].plot(x, p.growth.values, "--", color=COL["Persistence"], marker="s", ms=3, lw=1, label="Persistence")
    axs[1, j].plot(x, p.rmse_3.values, "--", color=COL["Persistence"], marker="s", ms=3, lw=1)
    for r in range(2):
        axs[r, j].set_xticks(x); axs[r, j].set_xticklabels(["2 d", "1 d", "0 d"])
    axs[0, j].set_title(ds)
fig.supxlabel("how long before the origin the inputs end", fontsize=8, y=0.01)
axs[0, 0].set_ylabel("growth, shortest→longest horizon (%)"); axs[1, 0].set_ylabel("RMSE at the longest horizon")
axs[0, 0].legend(loc="upper left"); fig.tight_layout()
fig.savefig("figs/fig3_shift_ablation.png", bbox_inches="tight"); fig.savefig("figs/fig3_shift_ablation.pdf", bbox_inches="tight"); plt.close()

# ---------- Fig 4: anchor effect (shift +1)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
for j, ds in enumerate(DS):
    ax = axs[j]
    for fam in ["LSTM", "TFT-style", "Ridge", "LightGBM"]:
        a = allm[(allm.dataset == ds) & (allm.family == fam) & (allm["shift"] == 1)].groupby("anchor")[["growth", "rmse_3", "rmse_0"]].mean()
        ax.annotate("", xy=(a.loc[True, "growth"], a.loc[True, "rmse_3"]), xytext=(a.loc[False, "growth"], a.loc[False, "rmse_3"]),
                    arrowprops=dict(arrowstyle="->", color=COL[fam], lw=1.3))
        ax.plot(a.loc[False, "growth"], a.loc[False, "rmse_3"], "o", color=COL[fam], mfc="white", ms=4.5, label=fam)
        ax.plot(a.loc[True, "growth"], a.loc[True, "rmse_3"], "o", color=COL[fam], ms=4.5)
    ax.set_title(ds); ax.set_xlabel("growth (%)")
    if j == 0: ax.set_ylabel("RMSE at the longest horizon")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
fig.text(0.5, -0.16, "open marker = no anchor, filled = last-value anchor (arrow shows the change)", ha="center", fontsize=7)
fig.tight_layout(); fig.savefig("figs/fig4_anchor.png", bbox_inches="tight"); fig.savefig("figs/fig4_anchor.pdf", bbox_inches="tight"); plt.close()

# ---------- Fig 5: RMSE and skill by horizon (shift +1, unanchored learners + persistence)
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4))
for j, ds in enumerate(DS):
    p = pers[(pers.dataset == ds) & (pers["shift"] == 1)][rc].values[0]; x = np.arange(4)
    for fam in ["LSTM", "TFT-style", "Ridge", "LightGBM"]:
        g = allm[(allm.dataset == ds) & (allm.family == fam) & (allm["shift"] == 1) & (~allm.anchor)][rc]
        m, s = g.mean().values, g.std().fillna(0).values
        axs[0, j].errorbar(x, m, yerr=s, color=COL[fam], marker="o", ms=3, lw=1.2, capsize=2, label=fam)
        axs[1, j].errorbar(x, 1 - m / p, yerr=s / p, color=COL[fam], marker="o", ms=3, lw=1.2, capsize=2)
    axs[0, j].plot(x, p, "--", color=COL["Persistence"], marker="s", ms=3, lw=1, label="Persistence")
    axs[1, j].axhline(0, color=COL["Persistence"], ls="--", lw=0.9)
    for r in range(2): axs[r, j].set_xticks(x); axs[r, j].set_xticklabels(HL[ds])
    axs[0, j].set_title(ds); axs[1, j].set_xlabel(f"horizon ({UNIT[ds]}s)" if ds == "Delhi" else "horizon (hours)")
axs[0, 0].set_ylabel("RMSE"); axs[1, 0].set_ylabel("skill vs persistence  (1 − RMSE/RMSE$_{pers}$)")
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03)); fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("figs/fig5_rmse_skill.png", bbox_inches="tight"); fig.savefig("figs/fig5_rmse_skill.pdf", bbox_inches="tight"); plt.close()

# ---------- Fig 6: growth ranking vs accuracy ranking
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
mk = {False: "o", True: "^"}
for j, ds in enumerate(DS):
    ax = axs[j]
    for fam in ["LSTM", "TFT-style", "Ridge", "LightGBM"]:
        for anc in (False, True):
            g = allm[(allm.dataset == ds) & (allm.family == fam) & (allm["shift"] == 1) & (allm.anchor == anc)]
            ax.plot(g.growth.mean(), g[rc].mean(axis=1).mean(), mk[anc], color=COL[fam], ms=5.5, mfc=COL[fam] if anc else "white",
                    label=fam if not anc else None)
    p = pers[(pers.dataset == ds) & (pers["shift"] == 1)]
    ax.plot(p.growth.values[0], p[rc].values.mean(), "s", color=COL["Persistence"], ms=5, label="Persistence")
    ax.set_title(ds); ax.set_xlabel("growth (%)")
    if j == 0: ax.set_ylabel("mean RMSE over the four horizons")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08))
fig.text(0.5, -0.14, "circle = no anchor, triangle = last-value anchor", ha="center", fontsize=7)
fig.tight_layout(); fig.savefig("figs/fig6_rank.png", bbox_inches="tight"); fig.savefig("figs/fig6_rank.pdf", bbox_inches="tight"); plt.close()
print("ok")
