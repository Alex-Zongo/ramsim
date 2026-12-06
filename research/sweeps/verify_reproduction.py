"""Reproduce stored results with the current code and compare exactly."""
import os, sys
ROOT=os.getcwd(); sys.path[:0]=[os.path.join(ROOT,"src"), os.path.join(ROOT,"research/sweeps")]
import pandas as pd, numpy as np
from concurrent.futures import ProcessPoolExecutor
OUT="research/sweeps/out"

def risk(a):
    import scheduler_risk as sr
    return sr.one(a)[0]
def sweep(a):
    import vhatt_sweep as vs
    net,tag,st,seed,rate=a
    sim,r=vs.one(net,st,seed,rate)
    return dict(network=net,config=tag,strategic=st,rate=rate,seed=seed,n_done=r["n_done"],
                n_intrusions=r.get("n_intrusions",0),n_resolutions=r.get("n_resolutions",0),
                hold_min=r["mean_hold_s"]/60.0, ground_delay_min=r["mean_ground_delay_s"]/60.0)
def abl(a):
    import energy_ablation as ea
    return ea.one(a)

if __name__=="__main__":
    import scheduler_risk as sr
    rj=[(n,t,s,sd,130.0) for n,t in (("tn_vhatt","direct"),("tn_vhatt_routed","routed")) for s in sr.STRATS for sd in sr.SEEDS]
    sj=[("tn_vhatt","direct","rbs",6,180.0),("tn_vhatt_routed","routed","rbs",5,90.0),("tn_vhatt","direct","rbs",7,40.0),
        ("tn_vhatt","direct","rbs",11,130.0),("tn_vhatt_routed","routed","rbs",14,180.0),("tn_vhatt_routed","routed","terminal",9,130.0)]
    aj=[("tn_vhatt","direct","blind_seq",180.0,5),("tn_vhatt_routed","routed","blind_tac",130.0,6),("tn_vhatt","direct","blind",90.0,7),
        ("tn_vhatt_routed","routed","blind_tac",90.0,12),("tn_vhatt_routed","routed","aware",90.0,12),("tn_vhatt","direct","blind_seq",180.0,13)]
    with ProcessPoolExecutor(10) as ex:
        R=list(ex.map(risk,rj)); S=list(ex.map(sweep,sj)); A=list(ex.map(abl,aj))
    bad=0
    def cmp(name, new, ref, keys):
        global bad
        for r in new:
            q=ref
            for k in keys: q=q[q[k]==r[k]]
            assert len(q)==1,(name,r)
            q=q.iloc[0]
            for c,v in r.items():
                if c in keys or c not in q.index: continue
                w=q[c]
                if isinstance(v,(int,float,np.integer,np.floating)) and not (pd.isna(v) and pd.isna(w)):
                    if not np.isclose(float(v),float(w),rtol=1e-9,atol=1e-9):
                        bad+=1; print("MISMATCH",name,[r[k] for k in keys],c,v,w)
                elif not isinstance(v,(int,float)) and str(v)!=str(w) and not (pd.isna(w) and v in ("",None)):
                    bad+=1; print("MISMATCH",name,[r[k] for k in keys],c,str(v)[:60],str(w)[:60])
        print(name, "checked", len(new), "runs")
    cmp("scheduler_risk", R, pd.read_csv(f"{OUT}/scheduler_risk.csv"), ["config","strategic","seed"])
    cmp("vhatt_sweep", S, pd.read_csv(f"{OUT}/vhatt_sweep.csv"), ["config","strategic","rate","seed"])
    cmp("energy_ablation", A, pd.read_csv(f"{OUT}/energy_ablation.csv"), ["config","arm","rate","seed"])
    print("TOTAL MISMATCHES:", bad)
