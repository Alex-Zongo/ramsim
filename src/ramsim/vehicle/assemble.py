"""
One call that builds the whole vehicle model, so every study, test and the
batched simulator fly the same aircraft.

    from ramsim.vehicle.assemble import assemble
    m = assemble()                                  # full load, everything on
    m = assemble(Loading(pax=2), slipstream=False)  # switch pieces off

Pieces, in order of what each adds:
    TableAero   the swept OpenVSP table: attached flow, -8..12 deg
    WideAero    every angle: stall to a flat plate (hover, descent)
    RotorSet    six blade-element rotors at their hubs, tilting about hinges
    Strips      wing + V-tail as a vortex lattice, for rotor slipstream
    mass        weight & balance from the loading: mass, CG, inertia
"""
from __future__ import annotations

import json
import os

from ramsim.vehicle.aero.table import TableAero
from ramsim.vehicle.aero.wide import WideAero
from ramsim.vehicle.geometry import MESH_DIR, Strips, planform, silhouettes
from ramsim.vehicle.mass import Loading, WeightBalance, layout_from_manifest
from ramsim.vehicle.sixdof import SixDOF

__all__ = ["assemble", "parts"]

_CACHE = {}


def parts(key: str = "jobys4evtol"):
    """Table, manifest, layout, silhouettes, strips: the loading-independent
    pieces, built once per process."""
    if key in _CACHE:
        return _CACHE[key]
    with open(os.path.join(MESH_DIR, key, "manifest.json")) as fh:
        man = json.load(fh)
    t = TableAero.load(key)
    L = layout_from_manifest(man, t.meta)
    sil = silhouettes(man, key)
    lo, hi = t.alpha_min, t.alpha_max
    for _ in range(60):                       # zero-lift body alpha of the table
        m = 0.5 * (lo + hi)
        if t.coeffs(m)["CL"] > 0:
            hi = m
        else:
            lo = m
    strips = Strips.from_mesh(man, L, alpha_zl_body=0.5 * (lo + hi), key=key)
    wide = WideAero(t, planform(sil), L.moment_ref_x)
    out = {"table": t, "manifest": man, "layout": L, "silhouettes": sil,
           "strips": strips, "wide": wide}
    _CACHE[key] = out
    return out


def assemble(loading: Loading = None, key: str = "jobys4evtol", wide: bool = True,
             rotors: bool = True, slipstream: bool = True, **wb_kw) -> SixDOF:
    p = parts(key)
    wb = WeightBalance(p["layout"], **wb_kw)
    r = wb.evaluate(loading or Loading())
    kw = r.sixdof_kwargs(rotors=rotors)
    aero = p["wide"] if wide else p["table"]
    m = SixDOF(aero, strips=p["strips"] if (slipstream and rotors) else None, **kw)
    m.mass_result = r
    return m
