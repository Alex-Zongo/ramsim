"""Terminal-area utilisation probe (2026-11-30): per vertiport, FATO reservation
fraction, aircraft on approach / holding, departures waiting, gate occupancy,
arrival and departure rates; plus where reserve-triggered flights land.
130 flights/h, 6 h, seeds 5-7, CD-RBS / SDR / IER, both networks.
Usage: python research/sweeps/terminal_probe.py research/sweeps/out/terminal_probe.json
"""
import sys, os, math, json, collections
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT,"src"))
from concurrent.futures import ProcessPoolExecutor
import numpy as np

def run(args):
    network, seed, strat = args
    from ramsim.networks import load_network
    from ramsim.network_sim import NetworkSim, SimParams, build_schedule, set_operational_altitude, Phase
    from ramsim.build_models import build_joby
    from ramsim.fleet import AnticipatoryDispatcher
    from ramsim.deconfliction import RationBySchedule, RightOfWayMVP, VertiportCapacityAwareStrategic, MeteringFixCapacityAwareStrategic
    S={"rbs":RationBySchedule,"terminal":VertiportCapacityAwareStrategic,"scm2":MeteringFixCapacityAwareStrategic}
    m=set_operational_altitude(build_joby()); net=load_network(network)
    sched=build_schedule(rate_per_hr=130, hours=6, max_leg_km=m.max_range_km(soc0=0.90), net=net, seed=seed, routed=bool(net.routes))
    if isinstance(sched,tuple): sched=sched[0]
    net=load_network(network)
    sim=NetworkSim(m, SimParams(dt=4.0, record_tracks=False), seed=1, net=net,
                   strategic=S[strat](), tactical=RightOfWayMVP(), dispatcher=AnticipatoryDispatcher())
    sim.start(list(sched))
    codes=sorted(sim.net.codes)
    acc={c:collections.Counter() for c in codes}; n=0
    T=7*3600
    while sim.t < T:
        sim.step()
        if sim.t < 1800 or sim.t > 6*3600: continue   # steady window 0.5-6 h
        n+=1; t=sim.t
        for c in codes:
            nd=sim.nodes[c]
            ff=nd.fato_free_at or [0]
            acc[c]["fato_busy"]+=sum(1 for x in ff if x>t)/len(ff)
            acc[c]["gates"]+=nd.gates_used/max(nd.ops.n_gates,1)
        for f in sim.flights:
            if f.phase is Phase.TMA_HOLD: acc[f.dest]["hold"]+=1
            elif f.phase is Phase.APPROACH: acc[f.dest]["appr"]+=1
            elif f.phase is Phase.SCHEDULED and f.dep_time<=t: acc[f.origin]["dep_wait"]+=1
    ex=sim.executed_schedule()
    alt=ex[ex.status=="recovered_alt"]
    same=int((alt.requested_dest==alt.landed_at).sum())
    ev=sim.events_df()
    dv=ev[ev.kind=="divert_alternate"] if len(ev) else ev
    # distance to original destination at diversion
    dd=[]
    for _,r in dv.iterrows():
        f=next(g for g in sim.flights if g.fid==r.fid)
        o=sim.nodes[f.dest0 or f.dest]; dd.append(math.hypot(r.x-o.x,r.y-o.y)/1000)
    dem=ex[~ex.is_reposition]
    arr=dem[dem.status=="served"]
    win=arr[(arr.arr_time_s>=1800)&(arr.arr_time_s<=6*3600)]
    hrs=(6*3600-1800)/3600
    deps=ex[(ex.actual_dep_s>=1800)&(ex.actual_dep_s<=6*3600)]
    F=[f for f in sim.flights if not f.is_reposition]
    gd=np.mean([f.ground_delay for f in F])/60; sd=np.mean([f.strategic_delay_s for f in F])/60
    per={c:dict(fato=acc[c]["fato_busy"]/n, gates=acc[c]["gates"]/n, hold=acc[c]["hold"]/n,
               appr=acc[c]["appr"]/n, dep_wait=acc[c]["dep_wait"]/n,
               arr_h=int((win.landed_at==c).sum())/hrs, dep_h=int((deps.origin==c).sum())/hrs) for c in codes}
    reasons=dem.divert_reason.value_counts().to_dict() if "divert_reason" in dem else {}
    return dict(network=network, seed=seed, strat=strat, spacing=getattr(sim.strategic,"spacing",None),
                n_alt=len(alt), alt_same=same, alt_pairs=collections.Counter(zip(alt.requested_dest,alt.landed_at)).most_common(6),
                div_km=dd, gd=gd, sd=sd, per=per, reasons={str(k):int(v) for k,v in reasons.items()})

if __name__=="__main__":
    jobs=[(n,s,st) for n in ("tn_vhatt","tn_vhatt_routed") for s in (5,6,7) for st in ("rbs","terminal","scm2")]
    with ProcessPoolExecutor(4) as ex: res=list(ex.map(run,jobs))
    json.dump(res, open(sys.argv[1],"w"), default=str)
    print("done")
