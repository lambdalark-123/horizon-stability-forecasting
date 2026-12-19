import pandas as pd, numpy as np, sys, os
H0={"Delhi":1,"ETTh1":24,"ETTh2":24,"Electricity":24,"Weather":24}
def lag(ds,s): return {1:0,1-H0[ds]:1,1-2*H0[ds]:2}[s] if ds!="Delhi" else {1:0,0:1,-1:2}[s]
fr=[]
for d in ["ETTh1","ETTh2","Electricity","Weather"]:
    fr.append(pd.read_csv(f"/home/claude/work/new/{d}/runs_log.csv"))
if os.path.exists("/home/claude/work/new/out2_Delhi/runs_log.csv"): fr.append(pd.read_csv("/home/claude/work/new/out2_Delhi/runs_log.csv"))
df=pd.concat(fr); df["lag"]=[lag(d,s) for d,s in zip(df.dataset,df["shift"])]
# chosen lr: lr used by seeds 1-4
ch=df[df.seed>=1].groupby(["dataset","model","lag"]).lr.agg(lambda x:x.mode()[0]).rename("clr").reset_index()
df=df.merge(ch,on=["dataset","model","lag"]); df=df[np.isclose(df.lr,df.clr)]
print("rows per cell:",df.groupby(["dataset","model","lag"]).size().unique())
df.to_csv("/home/claude/work/new/neural_chosen.csv",index=False)
S=df.groupby(["dataset","model","lag"])[[f"rmse_{i}" for i in range(4)]+[f"mae_{i}" for i in range(4)]].mean().reset_index()
S["mean"]=S[[f"rmse_{i}" for i in range(4)]].mean(1); S["growth"]=(S.rmse_3/S.rmse_0-1)*100
S.to_csv("/home/claude/work/new/neural_summary.csv",index=False)
P=S.pivot_table(index=["dataset","model"],columns="lag",values="growth").round(1)
P["range"]=P.max(1)-P.min(1); P["signchg"]=(P[[0,1,2]].min(1)<0)&(P[[0,1,2]].max(1)>0)
print(P.to_string())
new=P.loc[P.index.get_level_values(1).str.contains("PatchTST|NHiTS")]
print("new-model combos:",len(new),"sign change",new.signchg.sum(),"neg somewhere",(new[[0,1,2]].min(1)<0).sum(),">10pt",(new.range>10).sum(),">20pt",(new.range>20).sum())
M=S.pivot_table(index=["dataset","model"],columns="lag",values="mean").round(2); print(M.to_string())
