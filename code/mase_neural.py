import pandas as pd, numpy as np
S=pd.read_csv("/home/claude/work/new/neural_summary.csv")
E=pd.read_csv("/home/claude/work/cpu/ext_main_all.csv")
nv=E[E.model=="Persistence"].groupby(["dataset","lag"])[[f"naive_mae_{i}" for i in range(4)]].first().reset_index()
print(E.model.unique()); print(nv.head(3))
S=S.merge(nv,on=["dataset","lag"])
S["g_mae"]=(S.mae_3/S.mae_0-1)*100; S["g_rmse"]=S.growth
S["mase_g"]=((S.mae_3/S.naive_mae_3)/(S.mae_0/S.naive_mae_0)-1)*100
S=S[S.model!="PatchTST+anchor"]
S0=S[S.lag==0]; print(S0[["dataset","model","g_rmse","g_mae","mase_g"]].round(1).to_string())
print("opposite sign RMSE vs MASE growth at lag0:",(np.sign(S0.g_rmse)!=np.sign(S0.mase_g)).sum(),"of",len(S0))
ag=tot=0
for (d,m),g in S.groupby(["dataset","model"]):
    g=g.set_index("lag")
    for a,b in [(0,1),(0,2),(1,2)]:
        tot+=1; ag+=np.sign(g.g_rmse[a]-g.g_rmse[b])==np.sign(g.g_mae[a]-g.g_mae[b])
print("MAE vs RMSE ordering agreement",ag,"/",tot)
