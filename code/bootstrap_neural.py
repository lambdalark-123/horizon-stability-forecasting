import numpy as np, pandas as pd, glob, os

S=pd.read_csv("/home/claude/work/new/neural_chosen.csv")
rng=np.random.default_rng(0); REPS=2000; res=[]
for d in ["Delhi","ETTh1","ETTh2","Electricity"]:
    H0=1 if d=="Delhi" else 24; MAXH=14 if d=="Delhi" else 336; sh={0:1,2:1-2*H0}
    for m in (["PatchTST","PatchTST+anchor","NHiTS","NHiTS+anchor"] if d=="Delhi" else ["LSTM","LSTM+anchor","DLinear","DLinear+anchor","PatchTST","NHiTS","NHiTS+anchor"]):
        arr={}
        for lag,s in sh.items():
            sub=S[(S.dataset==d)&(S.model==m)&(S["shift"]==s)]
            arr[lag]=np.stack([np.load(f"/home/claude/work/new/{"out2_Delhi" if d=="Delhi" else d}/runs/{d}__{m}__{s}__{int(sd)}__{lr:g}.npy").astype(np.float64) for sd,lr in zip(sub.seed,sub.lr)])
        n=arr[0].shape[1]; b=np.arange(n)//(2*MAXH); nb=b.max()+1
        def blk(a): # seeds,n,4 -> seeds,nb,4
            o=np.zeros((a.shape[0],nb,4)); 
            for j in range(nb): o[:,j]=a[:,b==j].sum(1)
            return o
        B0,B2=blk(arr[0]),blk(arr[2]); C=np.bincount(b)
        def G(Bk,idx):
            r=np.sqrt(Bk[:,idx].sum(1)/C[idx].sum()).mean(0); return r[3]/r[0]-1
        def D(idx): return (G(B0,idx)-G(B2,idx))*100
        pt=D(np.arange(nb)); bs=np.array([D(rng.integers(0,nb,nb)) for _ in range(REPS)])
        lo,hi=np.percentile(bs,[2.5,97.5]); p=max(2*min((bs<=0).mean(),(bs>=0).mean()),1/REPS)
        res.append(dict(dataset=d,model=m,diff=pt,lo=lo,hi=hi,p=p)); print(d,m,round(pt,1),round(lo,1),round(hi,1),flush=True)
B=pd.DataFrame(res).sort_values("p").reset_index(drop=True); n=len(B)
B["p_holm"]=np.minimum(1,np.maximum.accumulate((n-np.arange(n))*B.p.values)); B["sig"]=B.p_holm<0.05
B.round(4).to_csv("/home/claude/work/new/bootstrap_neural.csv",index=False); print(B.round(3).to_string()); print("pos",(B["diff"]>0).sum(),"sig&pos",((B["diff"]>0)&B.sig).sum(),"of",n)
