"""verify_paper_outputs.py -- cross-checks every paper figure data file and Tables T2-T4 against the run CSVs (2026-12-01). Run from the repo root: python research/sweeps/verify_paper_outputs.py"""
import numpy as np, pandas as pd
O="research/sweeps/out/"; T="docs/tikz/"
bad=[]
def ok(name,a,b,tol=1e-3):
    if not np.allclose(np.asarray(a,float),np.asarray(b,float),atol=tol,rtol=1e-4): bad.append(name); print("FAIL",name,a,b)
def dat(p): return np.loadtxt(T+p,comments="#")
sw=pd.read_csv(O+"vhatt_sweep.csv"); sr=pd.read_csv(O+"scheduler_risk.csv"); ab=pd.read_csv(O+"energy_ablation.csv")
pt=pd.read_csv(O+"scheduler_risk_ports.csv"); tl=pd.read_csv(O+"tlof_sensitivity.csv"); ds=pd.read_csv(O+"dep_slot_sensitivity.csv")
K=["config","seed"]
# 1. same case, different files -> identical
for st in ("rbs","terminal","scm2"):
    a=sw[(sw.strategic==st)&(sw.rate==130)].set_index(K).sort_index(); b=sr[sr.strategic==st].set_index(K).sort_index()
    for c in ("n_done","n_intrusions","n_resolutions","hold_min","served_pct","strategic_delay_min","ground_delay_min"): ok(f"sweep~risk {st} {c}",a[c],b[c],1e-9)
for r in (90,130,180):
    a=ab[(ab.arm=="aware")&(ab.rate==r)].set_index(K).sort_index(); b=sw[(sw.strategic=="rbs")&(sw.rate==r)].set_index(K).sort_index()
    for c in ("n_done","n_intrusions","served_pct"): ok(f"ablation-aware~sweep {r} {c}",a[c],b[c],1e-9)
# 0. every reported study has the same ten seeds (5-14) in every cell
SEEDS=set(range(5,15))
for name,df,keys in (("sweep",sw,["config","strategic","rate"]),("risk",sr,["config","strategic"]),("ablation",ab,["config","arm","rate"]),
                     ("tlof",tl,["config","strategic"]),("slots",ds,["dep_slot_s","config","strategic"]),("ports",pt,["config","strategic","dest"])):
    cells=df.groupby(keys).seed.apply(set)
    ok(f"seeds 5-14 in every {name} cell",sum(c!=SEEDS for c in cells),0,0)
pv=pd.read_csv(O+"energy_plan_vs_flown.csv"); ok("seeds 5-14 plan_vs_flown",len(set(pv.seed)^SEEDS),0,0)
# blind_tac vs aware: runs where removing the check changes an outcome = the number the caption states
a=ab[ab.arm=="aware"].set_index(["config","rate","seed"]).sort_index(); b=ab[ab.arm=="blind_tac"].set_index(["config","rate","seed"]).sort_index()
oc=["n_done","n_hold_exhausted","pct_arr_below_reserve"]
nch=int(((b[oc]-a[oc]).abs()>1e-9).any(axis=1).sum())
import re as _re
cap=open(T+"fig_energy_ablation.tex").read()
mm=_re.search(r"changes an outcome in only (\d+) of (\d+) paired runs",cap)
ok("ablation caption: runs changed by the check",[int(mm.group(1)),int(mm.group(2))] if mm else [0,len(a)],[nch,len(a)],0)
# 2. demand.dat
d=dat("data_vhatt/demand.dat")
for i,cfg in enumerate(("direct","routed")):
    g=sw[(sw.strategic=="rbs")&(sw.config==cfg)].groupby("rate")
    for j,c in enumerate(("served_per_hr","n_intrusions","ground_delay_min")):
        ok(f"demand.dat {cfg} {c} mean",d[:,1+6*i+2*j],g[c].mean().values); ok(f"demand.dat {cfg} {c} sd",d[:,2+6*i+2*j],g[c].std(ddof=0).values)
# 3. strategic.dat
d=dat("data_vhatt/strategic.dat")
for i,st in enumerate(("terminal","rbs","scm2")):
    for k,cfg in enumerate(("direct","routed")):
        g=sw[(sw.strategic==st)&(sw.config==cfg)&(sw.rate==130)]
        for j,c in enumerate(("served_pct","n_intrusions","n_resolutions","ground_delay_min")):
            ok(f"strategic.dat {st} {cfg} {c}",[d[i,1+8*k+2*j],d[i,2+8*k+2*j]],[g[c].mean(),g[c].std(ddof=0)])
# 4. paired: distance and port sums equal LoS count; phase sums = 2*LoS
for dd,st in (("data_paired","rbs"),("data_paired_terminal","terminal"),("data_paired_scm2","scm2")):
    for k,cfg in enumerate(("direct","routed")):
        n=sr[(sr.strategic==st)&(sr.config==cfg)].n_intrusions.mean()
        w5=sr[(sr.strategic==st)&(sr.config==cfg)].intr_within_5000m.mean()
        dist=dat(dd+"/distance.dat"); ph=dat(dd+"/phase.dat"); po=dat(dd+"/port_intr.dat")
        ok(f"{dd} {cfg} distance sum",dist[:,1+2*k].sum(),n); ok(f"{dd} {cfg} 0-5km",dist[0,1+2*k],w5)
        ok(f"{dd} {cfg} phase sum",ph[:,1+2*k].sum(),2*n)
        ok(f"{dd} {cfg} port sum",po[:,1+2*k].sum(),n,0.05)
        pr=dat(dd+"/port_reserve.dat")
        codes=open(T+dd+"/codes.txt").read().split()
        g=pt[(pt.strategic==st)&(pt.config==cfg)].groupby("dest")
        ok(f"{dd} {cfg} port margin",pr[:,1+4*k],g.median_margin_pp.mean().reindex(codes).values,0.05)
        ok(f"{dd} {cfg} port below",pr[:,3+4*k],g.pct_below.mean().reindex(codes).values,0.05)
# 5. ablation dat
d=dat("data_ablation/seq.dat")
A=ab[ab.arm=="aware"].set_index(["config","rate","seed"]); S=ab[ab.arm=="blind_seq"].set_index(["config","rate","seed"])
for j,c in enumerate(("n_hold_exhausted","pct_arr_below_reserve","served_pct")):
    for k,cfg in enumerate(("direct","routed")):
        x=(S[c]-A[c]).xs(cfg,level=0).groupby(level=0)
        ok(f"seq.dat {cfg} {c} mean",d[:,2+4*j+2*k],x.mean().values,2e-3); ok(f"seq.dat {cfg} {c} sd",d[:,3+4*j+2*k],x.std(ddof=0).values,2e-3)
# 6. T3 tex vs csv
import re
tex=open("docs/tables/tab_t3_scheduler_risk.tex").read()
def cells(lab,txt):
    raw=re.search(re.escape(lab)+r" & (.*?) \\\\",txt).group(1).split(" & ")
    mean=[float(x.split("\\,")[0]) for x in raw]
    sd=[float(re.search(r"\$\\pm\$([0-9.]+)",x).group(1)) if "pm" in x else 0.0 for x in raw]
    return mean,sd
row=lambda lab: cells(lab,tex)[0]
rsd=lambda lab: cells(lab,tex)[1]
order=[(c,s) for c in ("direct","routed") for s in ("terminal","rbs","scm2")]
m=lambda f: [f(sr[(sr.config==c)&(sr.strategic==s)]).mean() for c,s in order]
ok("T3 served",row("Served [\\%]"),np.round(m(lambda d:d.served_pct)),0.51)
ok("T3 LoS",row("Losses of separation"),m(lambda d:d.n_intrusions),0.51)
ok("T3 beyond600",row("LoS beyond 600\\,m of a vertiport"),m(lambda d:d.n_intrusions-d.intr_within_600m),0.51)
ok("T3 below",row("Arrivals below reserve [\\%]"),m(lambda d:d.pct_arr_below_reserve),0.051)
ok("T3 holds",row("Holds run to reserve"),m(lambda d:d.n_hold_exhausted),0.51)
ok("T3 hold min",row("Holding [min/demand flight]"),m(lambda d:d.hold_min),0.051)
sdv=lambda f: [f(sr[(sr.config==c)&(sr.strategic==s)]).std(ddof=0) for c,s in order]
ok("T3 LoS sd",rsd("Losses of separation"),sdv(lambda d:d.n_intrusions),0.51)
ok("T3 holds sd",rsd("Holds run to reserve"),sdv(lambda d:d.n_hold_exhausted),0.51)
ok("T3 beyond600 sd",rsd("LoS beyond 600\\,m of a vertiport"),sdv(lambda d:d.n_intrusions-d.intr_within_600m),0.51)
# 7. T4 tex vs csvs
tex=open("docs/tables/tab_t4_departure.tex").read()
blocks=tex.split(r"\textit{Structured routes}")
arms=[sr]+[ds[ds.dep_slot_s==s] for s in (90,60,30)]+[tl]
for bi,cfg in enumerate(("direct","routed")):
    for lab,st,c,tol in (("CD-RBS: served [\\%]","rbs","served_pct",.51),("CD-RBS: holding [min/demand flight]","rbs","hold_min",.051),
                         ("CD-RBS: arrivals below reserve [\\%]","rbs","pct_arr_below_reserve",.051),("CD-RBS: holds run to reserve","rbs","n_hold_exhausted",.51),
                         ("CD-RBS: losses of separation","rbs","n_intrusions",.51),("Losses of separation, SDR","terminal","n_intrusions",.51),("Losses of separation, IER","scm2","n_intrusions",.51)):
        v,vs=cells(lab,blocks[bi])
        ok(f"T4 {cfg} {lab}",v,[a[(a.config==cfg)&(a.strategic==st)][c].mean() for a in arms],tol)
        ok(f"T4 {cfg} {lab} sd",vs,[a[(a.config==cfg)&(a.strategic==st)][c].std(ddof=0) for a in arms],tol)
# 8. T4 baselines: variant demand identical (n_filed equal per seed) to default
for a,name in ((tl,"tlof"),)+tuple((ds[ds.dep_slot_s==s],f"slot{s}") for s in (90,60,30)):
    x=a.set_index(["config","strategic","seed"]).sort_index().n_filed; y=sr.set_index(["config","strategic","seed"]).sort_index().n_filed
    ok(f"same demand {name}",x,y.loc[x.index],0)
# 9. T2 tex vs csv
tex=open("docs/tables/tab_t2_ablation.tex").read().replace("$-$","-")
rows=[l for l in tex.splitlines() if re.match(r"^(Point-to-point|Structured routes|) & (90|130|180) &",l)]
B=ab[ab.arm=="blind_tac"].set_index(["config","rate","seed"])
assert len(rows)==6, rows
for l,(cfg,r) in zip(rows,[(c,r) for c in ("direct","routed") for r in (90,130,180)]):
    v=[float(x) for x in l.rstrip(" \\").split(" & ")[2:]]
    e=lambda X,c:X[c].xs((cfg,r),level=[0,1])
    exp=[e(A,"n_hold_exhausted").mean(),e(S,"n_hold_exhausted").mean(),(e(S,"n_hold_exhausted")-e(A,"n_hold_exhausted")).mean(),
         (e(S,"pct_arr_below_reserve")-e(A,"pct_arr_below_reserve")).mean(),(e(S,"served_pct")-e(A,"served_pct")).mean(),
         (e(B,"n_hold_exhausted")-e(A,"n_hold_exhausted")).mean(),(e(B,"pct_arr_below_reserve")-e(A,"pct_arr_below_reserve")).mean()]
    ok(f"T2 {cfg} {r}",v,exp,0.51)
# 10. invariants
ok("no ordinary FATO overlap", sr.n_fato_ordinary_overlap.sum(),0,0); ok("no reserve reached en route", sr.n_served_reserve_enroute.sum(),0,0)
for a,n in ((tl,"tlof"),(ds,"slots")): ok(f"no ordinary overlap {n}",a.n_fato_ordinary_overlap.sum(),0,0)
ok("tlof overlaps zero", tl.n_tlof_overlap.sum(),0,0)
# 11. hidden-caption numbers vs data
cap=open(T+"fig_reserve_port_vhatt.tex").read()
mm=re.search(r"CD-RBS \(([0-9]+)\\% point-to-point, ([0-9]+)\\% structured routes\)",cap)
codes=open(T+"data_paired/codes.txt").read().split(); tha=codes.index("THA")
g=pt[(pt.strategic=="rbs")&(pt.dest=="THA")].groupby("config").pct_below.mean()
ok("reserve caption THA %",[float(mm.group(1)),float(mm.group(2))],[g["direct"],g["routed"]],0.51)
cap=open(T+"fig_energy_ablation.tex").read()
mm=re.search(r"FCFL sequencing, ([0-9.]+) per run",cap)
ok("ablation caption FCFL max",float(mm.group(1)),(S.n_hold_exhausted-A.n_hold_exhausted).groupby(level=[0,1]).mean().max(),0.051)
for f in ("fig_vhatt_demand","fig_vhatt_strategic","fig_where_vhatt","fig_reserve_port_vhatt","fig_energy_ablation","fig_vhatt_geometry","fig_vhatt_vertiport","fig_vhatt_tput"):
    t=open(T+f+".tex").read().lower()
    ok(f"{f}: no 'three seed'/'3 seeds'", int("three seed" in t or "three-seed" in t or "3 seeds" in t),0,0)
print("checks failed:",len(bad))
