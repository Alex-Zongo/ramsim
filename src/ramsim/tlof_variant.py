"""
TLOF departure procedure: a sensitivity variant of NetworkSim (2026-12-01).

DEFAULT MODEL (NetworkSim, rule R1). A departure reserves a FATO for one full
slot (150 s) from take-off, exactly as an arrival holds one after touchdown.

THIS VARIANT follows the reference vertiport model (Chen et al., ICNS 2024)
for departures: the aircraft lifts off from a TLOF and never overflies the
FATO, but it must confirm that a FATO is clear at the moment of lift-off.

  D1  A departure needs, at release: the minimum movement spacing (as in the
      default), at least one FATO not reserved at that instant (the clear
      check), and a free TLOF.
  D2  It reserves the TLOF for `tlof_occupancy_s` from lift-off. It makes NO
      FATO reservation.
  A1  An arrival follows the default FATO lifecycle (R2, R3) unchanged, and
      additionally needs a free TLOF to be cleared to approach.
  A2  At touchdown it moves to a TLOF, which it occupies for
      `tlof_occupancy_s` before taxiing to its gate. A priority arrival that
      finds every TLOF occupied still lands; that overlap is counted
      (`n_tlof_overlap`), like a priority FATO overlap.

Everything else (strategic layers, tactical layer, energy, sequencing,
priority clearance) is inherited unchanged. The default model is not
modified: this module only subclasses it.

Use:  from ramsim.tlof_variant import TlofNetworkSim   (same constructor)
"""
from __future__ import annotations

from typing import List

from ramsim.network_sim import Flight, NetworkSim, Node


class TlofNetworkSim(NetworkSim):
    """NetworkSim with TLOF departures (D1, D2) and TLOF use after touchdown (A1, A2)."""

    variant = "tlof_departures"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tlof_free_at = {}            # node code -> [free-at time per TLOF]
        self.tlof_history: List[dict] = []
        self.n_tlof_overlap = 0

    # ---- TLOF bookkeeping ----------------------------------------------------
    def _tlofs(self, node: Node) -> list:
        n = max(int(getattr(node.ops, "n_tlof", 1)), 1)
        lst = self.tlof_free_at.get(node.code)
        if lst is None or len(lst) != n:
            lst = self.tlof_free_at[node.code] = [0.0] * n
        return lst

    def _tlof_free(self, node: Node) -> bool:
        return min(self._tlofs(node)) <= self.t

    def _book_tlof(self, node: Node, f: Flight, kind: str) -> None:
        lst = self._tlofs(node)
        i = min(range(len(lst)), key=lambda k: lst[k])
        overlap = lst[i] > self.t
        if overlap:
            self.n_tlof_overlap += 1
        occ = float(getattr(node.ops, "tlof_occupancy_s", 45.0))
        start = max(lst[i], self.t)
        lst[i] = start + occ
        self.tlof_history.append(dict(node=node.code, tlof=i, fid=f.fid, kind=kind,
                                      start=self.t, end=lst[i], overlap=overlap))

    # ---- departures: D1, D2 ----------------------------------------------------
    def can_depart(self, node: Node) -> bool:
        # minimum movement spacing and the FATO clear check (inherited), plus a
        # free TLOF to lift off from
        return super().can_depart(node) and self._tlof_free(node)

    def _reserve_fato(self, node, f: Flight, kind: str, priority: bool = False) -> dict:
        if kind != "dep":
            return super()._reserve_fato(node, f, kind, priority)
        # D2: lift off from a TLOF; no FATO reservation
        self._book_tlof(node, f, "dep")
        return dict(node=node.code, pad=None, fid=f.fid, kind="dep_tlof",
                    priority=False, start=self.t, end=self.t, overlap=False)

    # ---- arrivals: A1, A2 ------------------------------------------------------
    def can_land(self, node: Node, d_from: float = None) -> bool:
        return super().can_land(node, d_from) and self._tlof_free(node)

    def _close_fato(self, f: Flight, node: Node, at_touchdown: bool) -> None:
        super()._close_fato(f, node, at_touchdown)
        if at_touchdown:
            self._book_tlof(node, f, "arr")

    # ---- reporting -------------------------------------------------------------
    def summary(self) -> dict:
        out = super().summary()
        out["variant"] = self.variant
        out["n_tlof_overlap"] = self.n_tlof_overlap
        out["n_tlof_movements"] = len(self.tlof_history)
        return out
