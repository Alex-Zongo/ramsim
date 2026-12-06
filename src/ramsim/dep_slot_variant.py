"""
Shorter departure FATO slot: a sensitivity variant of NetworkSim (2026-12-01).

DEFAULT MODEL (NetworkSim, rule R1). A departure reserves a FATO for one full
slot (`fato_slot_s`, 150 s) from take-off, the same occupancy as an arrival
after touchdown.

THIS VARIANT keeps rule R1 but shortens the departure's own reservation to
`dep_slot_s` (for example 60 s, about the time a take-off needs to climb out of
the FATO's protected volume). It sits between the default (150 s) and the TLOF
variant (`ramsim.tlof_variant`, no departure FATO reservation at all):

  S1  A departure is released only onto a free FATO (unchanged).
  S2  It reserves that FATO for [take-off, take-off + dep_slot_s].

Arrivals (R2-R5), strategic and tactical layers, energy and sequencing are
inherited unchanged. The default model is not modified.

Use:  from ramsim.dep_slot_variant import make_dep_slot_sim
      Sim = make_dep_slot_sim(60.0)           # a NetworkSim subclass
"""
from __future__ import annotations

from ramsim.network_sim import Flight, NetworkSim


class DepSlotNetworkSim(NetworkSim):
    """NetworkSim whose departure FATO reservation lasts `dep_slot_s`."""

    variant = "dep_slot"
    dep_slot_s: float = 60.0

    def _reserve_fato(self, node, f: Flight, kind: str, priority: bool = False) -> dict:
        rec = super()._reserve_fato(node, f, kind, priority)
        if kind == "dep":
            rec["end"] = self.t + float(self.dep_slot_s)      # S2
            self._fato_refresh(node, rec["pad"])
        return rec

    def summary(self):
        out = super().summary()
        out["variant"] = f"dep_slot_{self.dep_slot_s:g}s"
        return out


def make_dep_slot_sim(dep_slot_s: float, base=DepSlotNetworkSim):
    """A subclass with the given departure slot (keeps pickling simple)."""
    return type(f"DepSlot{int(dep_slot_s)}NetworkSim", (base,),
                {"dep_slot_s": float(dep_slot_s)})
