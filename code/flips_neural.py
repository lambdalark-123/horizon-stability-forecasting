import pandas as pd, numpy as np, itertools
R=[f"rmse_{i}" for i in range(4)]
a=pd.read_csv("/tmp/claude-0/-home-claude/ff558743-82c5-5ed8-b470-e848d8d6ad16/scratchpad/v2nb/all_summary.csv").rename(columns={"k":"lag"})
a=a[a.model.str.startswith("TFT")|(a.dataset=="Delhi")][["dataset","model","lag"]+R]
# Weather TFT (no anchor complete only)
w=pd.read_csv("wtft.csv"); H={1:0,-23:1,-47:2}; w["lag"]=w["shift"].map(H)
w=w[w.model=="TFT"]; ch=w[w.seed>=1].groupby("lag").lr.agg(lambda x:x.mode()[0]); w=w[w.apply(lambda r:np.isclose(r.lr,ch[r.lag]),axis=1)]
w=w.groupby(["dataset","model","lag"])[R].mean().reset_index()
n=pd.read_csv("new/neural_summary.csv")[["dataset","model","lag"]+R]
n=n[~((n.model=="PatchTST+anchor")&(n.dataset!="Delhi"))]
n=n[n.model!="PatchTST+anchor"]  # uniform pool: drop PatchTST+anchor everywhere
n=n[~((n.dataset=="Delhi")&n.model.isin(["LSTM","LSTM+anchor","DLinear","DLinear+anchor"]))]
T=pd.concat([a,w,n]); T=T[~((T.dataset=="Weather")&(T.model=="TFT+anchor"))]
T["mean"]=T[R].mean(axis=1); T["growth"]=T.rmse_3/T.rmse_0-1; T["longest"]=T.rmse_3
tot={k:[0,0] for k in ["g1","g2","m1","m2","l1","l2"]}
for d,g in T.groupby("dataset"):
    ms=[m for m,x in g.groupby("model") if x.lag.nunique()==3]; D=g.set_index(["model","lag"])
    c={k:[0,0] for k in tot}
    for A,B in itertools.permutations(ms,2):
        for dk in (1,2):
            for nm,met in [("g","growth"),("m","mean"),("l","longest")]:
                f=(D.loc[(A,0),met]<D.loc[(B,0),met])!=(D.loc[(A,dk),met]<D.loc[(B,0),met])
                c[f"{nm}{dk}"][0]+=f; c[f"{nm}{dk}"][1]+=1
    print(d,len(ms),{k:round(v[0]/v[1],3) for k,v in c.items()})
    for k in tot: tot[k][0]+=c[k][0]; tot[k][1]+=c[k][1]
print("pooled pairs per offset",tot["g1"][1],{k:round(v[0]/v[1]*100,1) for k,v in tot.items()})
# new-model stats
P=T.pivot_table(index=["dataset","model"],columns="lag",values="growth")*100
P["range"]=P[[0,1,2]].max(axis=1)-P[[0,1,2]].min(axis=1)
allc=P[P.index.get_level_values(1).map(lambda m:True)]
print("all combos in pool:",len(P),"sign chg",((P[[0,1,2]].min(axis=1)<0)&(P[[0,1,2]].max(axis=1)>0)).sum(),"neg",(P[[0,1,2]].min(axis=1)<0).sum(),">10",(P.range>10).sum(),">20",(P.range>20).sum())
T.to_csv("new/pool_for_flips.csv",index=False)
