"""Does BlueSkyMVP's 6x manoeuvre energy hurt where margin is thin?
TN legs run up to ~150 km against a 150 km range, so raising the reserve is the
direct way to squeeze margin. If the speed-change cost matters anywhere, here."""
import numpy as np
from ramsim.networks import load_network
from ramsim.build_models import build_joby
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule, set_operational_altitude,
                         PowerTable, ResolutionTable)
from ramsim.deconfliction import VertiportCapacityAwareStrategic, MVPResolver, BlueSkyMVP
M = set_operational_altitude(build_joby("current"))
PT, RT = PowerTable(M), ResolutionTable(M, M.ac.v_cruise)
NET = load_network("tn"); LEG = M.max_range_km(soc0=0.90); SEEDS = [1,2,3,4,5,6]
SCH = {s: build_schedule(70.0, 2.0, LEG, seed=s, net=NET, model=M) for s in SEEDS}

def run(reserve, fac, seed):
    M.bat.reserve_min_cruise = reserve
    sim = NetworkSim(M, SimParams(dt=4.0, fl_band_m=375.0, record_tracks=False),
                     seed=seed, net=NET, strategic=VertiportCapacityAwareStrategic(1.5),
                     tactical=fac(), pt=PT, rt=RT)
    r = sim.run(SCH[seed], 2.6*3600)
    ex = sim.executed_schedule(); d = ex[~ex.is_reposition]
    return dict(los=r["n_los"], los_e=r["n_los_energy"], los_k=r["n_los_kinematic"],
                div_e=r["n_divert_energy"], man_pct=r["manoeuvre_energy_pct"],
                soc=100*float(np.nanmean(d.soc_arr.to_numpy(float))) if d.soc_arr.notna().any() else np.nan,
                socmin=100*r["soc_min_mean"],
                served=100*(d.status=="served").sum()/max(len(d),1))

print("TN 70/h, 6 seeds. Squeezing margin by raising the reserve.")
print(f"{'reserve':>8} {'resolver':<10} {'served':>7} {'LoS':>6} {'LoS-en':>7} {'div-en':>7} {'man%':>7} {'SoCarr':>7} {'SoCmin':>7}")
for reserve in (10, 15, 20, 25):
    for label, fac in (("lateral", lambda: MVPResolver()), ("bluesky", lambda: BlueSkyMVP(coop=0.5))):
        rs = [run(reserve, fac, s) for s in SEEDS]
        m = {k: float(np.nanmean([x[k] for x in rs])) for k in rs[0]}
        print(f"{reserve:>8} {label:<10} {m['served']:7.1f} {m['los']:6.2f} {m['los_e']:7.2f} "
              f"{m['div_e']:7.2f} {m['man_pct']:7.3f} {m['soc']:7.1f} {m['socmin']:7.1f}")
print("DONE")
