"""Vertiport operations - capacity, bottleneck and divert analysis.

Vehicle parameters are DERIVED from the dynamics model at run time via
build_models.vehicle_ops_params(). An earlier revision read them from a
`vp_params.json` that no committed script produced, so this file could not run
on a clean checkout. Deriving them also guarantees the vertiport results stay
consistent with the vehicle model rather than a stale snapshot.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ramsim.vertiport import *
from ramsim.build_models import build_nasa, vehicle_ops_params

P = vehicle_ops_params(build_nasa())

def run(rate,pads,gates,chg,hours=6,seed=1,soc_mean=0.55):
    p=OpsParams(n_fato=pads,n_gates=gates,n_chargers=chg)
    s=VertiportSim(p,P['capacity_kwh'],P['usable_j'],P['p_loiter'],P['p_hover'],P['reserve'],seed=seed)
    return s.run(poisson_arrivals(rate,hours,soc_mean=soc_mean,seed=seed),hours*3600)
def avg(**kw):
    a=[run(seed=s,**kw) for s in (1,2,3,4,5)]
    return {k:np.mean([x[k] for x in a]) for k in a[0] if isinstance(a[0][k],(int,float))}

rates=[2,4,6,8,10,12,14]
U=[avg(rate=r,pads=1,gates=4,chg=3) for r in rates]
fig,ax=plt.subplots(1,3,figsize=(16.5,4.9))

ax[0].plot(rates,[100*u['util_pad'] for u in U],'o-',lw=2.3,label='pad (FATO)',color='#C44E52')
ax[0].plot(rates,[100*u['util_gate'] for u in U],'s-',lw=2.3,label='gates',color='#4C72B0')
ax[0].plot(rates,[100*u['util_charger'] for u in U],'^-',lw=2.3,label='chargers',color='#DD8452')
ax[0].plot(rates,[100*u['util_tma'] for u in U],'d--',lw=1.8,label='TMA holding',color='#55A868')
ax[0].set_xlabel('Arrival rate [ac/hr]'); ax[0].set_ylabel('Utilisation [%]')
ax[0].set_title('Which resource binds?\n(1 pad, 4 gates, 3 chargers)',weight='bold',fontsize=11)
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.25)

ax[1].plot(rates,[100*u['divert_rate'] for u in U],'o-',lw=2.6,color='#c92a2a',label='total diverts')
ax[1].plot(rates,[100*u['divert_energy']/max(u['n_arrivals'],1) for u in U],'s--',lw=2.0,
           color='#f0a500',label='energy-driven')
ax[1].fill_between(rates,0,[100*u['divert_energy']/max(u['n_arrivals'],1) for u in U],
                   color='#f0a500',alpha=0.2)
ax[1].set_xlabel('Arrival rate [ac/hr]'); ax[1].set_ylabel('Diverted [%]')
ax[1].set_title('Diversions: ground congestion\npropagates into airborne energy',weight='bold',fontsize=11)
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.25)

socs=[0.40,0.50,0.60,0.70,0.80]
S=[avg(rate=10,pads=1,gates=4,chg=3,soc_mean=s) for s in socs]
ax[2].plot([100*s for s in socs],[100*u['divert_rate'] for u in S],'o-',lw=2.6,color='#5b2c8d')
ax[2].axvline(100*P['reserve'],color='crimson',ls='--',lw=1.6)
ax[2].annotate(f"reserve floor\n{100*P['reserve']:.0f}%",(100*P['reserve'],
               max(100*u['divert_rate'] for u in S)*0.75),xytext=(8,0),
               textcoords='offset points',fontsize=9,color='crimson')
ax[2].set_xlabel('Mean arrival SoC [%]'); ax[2].set_ylabel('Diverted [%]')
ax[2].set_title('Arrival SoC dominates\n(10 ac/hr, fixed infrastructure)',weight='bold',fontsize=11)
ax[2].grid(alpha=0.25)
fig.suptitle('Vertiport operations — the pad is not the bottleneck; the ground/energy chain is',
             fontsize=13,weight='bold')
fig.tight_layout(); fig.savefig('v2_fig7_vertiport.png',dpi=150)
print('saved')