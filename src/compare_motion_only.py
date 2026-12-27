# What does the behaviour add? Same data, same minute rule, compared with a rule that only uses motion
import pandas as pd,numpy as np
G={"high":3,"medium":2,"low":1,"invalid":0}; LIM=10.9
def minute(w,g):
    x=w.assign(g=g,m=(w.w_start//60*60).astype(int))
    n=x.groupby(["subject","m"]).g; return n.agg(lambda s:max(k for k in (0,1,2,3) if (s>=k).mean()>=.5))
A=[]
for ds,f in (("dalia","T1_dalia"),("e4g","T4_galaxyppg_e4"),("watch","T4_galaxyppg_watch")):
    w=pd.read_parquet(f"output/trust/windows_{f}.parquet"); m=pd.read_parquet(f"output/timing/minutes_{f}.parquet"); w["w_start"]=w.w_start.astype(float)
    own=w.grade.map(G)
    ok=(w.worn.astype(bool))&w.hr.notna()&(w.hr<220)
    still=w.mad_mg<=LIM; cov=w.coverage>=.4; rest=w.label.isin(["rest","eating","sleep"])
    ch=w.failed_checks.map(lambda s:"Q7" in list(s))
    pl=~(rest&(w.hr>=190))
    V={"own":own,"motion_all":np.where(ok,np.where(still&cov,3,1),0),"motion_change":np.where(ok,np.where(still&cov&~ch,3,1),0),"behaviour_only":np.where(ok,np.where(rest,3,1),0),"behaviour_change":np.where(ok,np.where(rest&~ch&cov,3,1),0)}
    m=m.assign(ds=ds,m=m.t_start.astype(int)).set_index(["subject","m"])
    for k,g in V.items(): m[k]=(minute(w,g).reindex(m.index)==3)
    print(ds,"reproduced:",(m.own==(m.decision=="retain")).mean(),len(m))
    m=m[m.hr.notna()&m.ref_B.notna()].reset_index(); e=(m.hr-m.ref_B).abs(); m["wrong"]=e>np.maximum(5,.1*m.ref_B); m["w10"]=e>10; m["pid"]=("D" if ds=="dalia" else "G")+m.person.astype(str); A.append(m)
a=pd.concat(A); a.to_parquet(__import__("sys").argv[1]); K=["own","motion_all","motion_change","behaviour_only","behaviour_change"]
def tab(x): return pd.DataFrame({k:dict(kept=x[k].mean()*100,n=x[k].sum(),wrong_kept=x[x[k]].wrong.mean()*100,w10=x[x[k]].w10.mean()*100,good_kept=x[~x.wrong][k].mean()*100,caught=(1-x[x.wrong][k].mean())*100) for k in K}).T.round(1)
print("ALL",len(a),a.pid.nunique()); print(tab(a))
for d,x in a.groupby("ds"): print(d); print(tab(x))
ids=sorted(a.pid.unique()); rng=np.random.default_rng(1); I=[rng.integers(0,len(ids),len(ids)) for _ in range(2000)]
def c(mask,col="wrong"): return a[mask].groupby("pid")[col].agg(["sum","size"]).reindex(ids,fill_value=0).to_numpy()
O=c(a.own)
for k in K[1:]:
    B=c(a[k]); D=[(B[i].sum(0)[0]/B[i].sum(0)[1]-O[i].sum(0)[0]/O[i].sum(0)[1])*100 for i in I]; print(k,"diff to own",np.percentile(D,[2.5,97.5]).round(2))
x=a[a.motion_all&~a.own]; print("extra minutes of motion_all",len(x),x.wrong.mean(),x.label.value_counts().to_dict(),x.groupby("label").wrong.mean().round(3).to_dict(),x.ds.value_counts().to_dict())
x=a[a.own&~a.motion_all]; print("own not motion",len(x))

r={k:[(np.percentile([1],50))] for k in ()}
def iv(k,col="wrong"):
    B=c(a[k],col); return [round(float(q),2) for q in np.percentile([B[i].sum(0)[0]/B[i].sum(0)[1]*100 for i in I],[2.5,97.5])]
for k in K: print(k,"wrong kept CI",iv(k),"10bpm",iv(k,"w10"))
for d,p in (("dalia","D"),("e4g","G"),("watch","G")):
    y=a[a.ds==d]; J=sorted(y.pid.unique()); f=lambda q:y[y[q]].groupby("pid").wrong.agg(["sum","size"]).reindex(J,fill_value=0).to_numpy(); b,o=f("motion_all"),f("own"); D=[]
    for _ in range(2000):
        i=rng.integers(0,len(J),len(J)); D.append((b[i].sum(0)[0]/b[i].sum(0)[1]-o[i].sum(0)[0]/o[i].sum(0)[1])*100)
    print(d,"motion_all minus own",round(y[y.motion_all].wrong.mean()*100-y[y.own].wrong.mean()*100,2),np.percentile(D,[2.5,97.5]).round(2))
print("motion_all: wrong",a[a.motion_all].wrong.sum(),"of",a.motion_all.sum())
