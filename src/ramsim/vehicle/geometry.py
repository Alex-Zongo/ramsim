"""
Geometry the dynamics needs that the aero table does not carry: outlines,
planform areas and the wing's spanwise strips, all measured off the exported
mesh (research/viewer/tigar/static/mesh/<key>/*.obj).

OpenVSP frame throughout: x aft, y right, z up, metres. The mesh is stored in
the viewer frame (X span, Y up, Z aft) and converted on read.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MESH_DIR = os.path.join(ROOT, "research", "viewer", "tigar", "static", "mesh")

__all__ = ["obj_vertices", "silhouettes", "polygon_area", "planform",
           "Strips", "MESH_DIR"]


def obj_vertices(path: str) -> np.ndarray:
    """Vertices of an exported OBJ, OpenVSP frame, metres."""
    V = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                X, Y, Z = (float(v) for v in line.split()[1:4])
                V.append((Z, X, Y))
    return np.array(V)


def _hull(pts):
    """2-D convex hull, Andrew's monotone chain."""
    P = sorted(set((round(float(x), 4), round(float(y), 4)) for x, y in pts))
    if len(P) < 3:
        return P

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p_ in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p_) <= 0:
            lo.pop()
        lo.append(p_)
    for p_ in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p_) <= 0:
            up.pop()
        up.append(p_)
    return lo[:-1] + up[:-1]


def silhouettes(manifest: dict, key: str = "jobys4evtol", n_bins: int = 48) -> dict:
    """Top (x, y) and side (x, z) outlines of every non-rotor component.

    Each outline is the min/max envelope of the vertices in bins along the
    component's natural axis -- x for bodies, span for planforms -- which is
    exact for slender bodies and straight-edged surfaces. A lifting surface
    seen from the side is a thin sliver (the V-tail's two panels overlap in
    projection) whose binned envelope follows the mesh's chordwise
    jaggedness, so the side view of a lifting surface is its convex hull.
    """
    d = os.path.join(MESH_DIR, key)
    out = {}
    for c in manifest["components"]:
        if c.get("role") == "rotor":
            continue
        path = os.path.join(d, c["obj"])
        if not os.path.exists(path):
            continue
        P = obj_vertices(path)
        if len(P) < 3:
            continue

        def env(ax, ay):
            a, v = P[:, ax], P[:, ay]
            edges = np.linspace(a.min(), a.max(), n_bins + 1)
            idx = np.clip(np.digitize(a, edges) - 1, 0, n_bins - 1)
            up, lo = [], []
            for k in range(n_bins):
                sel = idx == k
                if not sel.any():
                    continue
                am = float(a[sel].mean())
                up.append((am, float(v[sel].max())))
                lo.append((am, float(v[sel].min())))
            return up + lo[::-1]
        lifting = c.get("role") == "lifting"
        top = env(1, 0) if lifting else env(0, 1)
        if lifting:
            top = [(x, y) for (y, x) in top]
        side = _hull(P[:, [0, 2]]) if lifting else env(0, 2)
        rec = {"role": c.get("role"),
               "top": [[round(x, 3), round(y, 3)] for x, y in top],
               "side": [[round(x, 3), round(z, 3)] for x, z in side]}
        if c.get("role") == "lifting":
            a, xs = P[:, 1], P[:, 0]
            edges = np.linspace(0.0, a.max(), 25)
            ch = []
            for k in range(24):
                sel = (a >= edges[k]) & (a < edges[k + 1])
                if sel.any():
                    ch.append([float(0.5 * (edges[k] + edges[k + 1])),
                               float(xs[sel].min()), float(xs[sel].max()),
                               float(P[sel, 2].mean())])
            rec["chord_by_y"] = ch
        out[c["name"]] = rec
    return out


def polygon_area(pts) -> float:
    """Shoelace area of a closed polygon given as [[a, b], ...]."""
    if len(pts) < 3:
        return 0.0
    P = np.asarray(pts, float)
    x, y = P[:, 0], P[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _centroid_x(pts) -> float:
    P = np.asarray(pts, float)
    x, y = P[:, 0], P[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = 0.5 * cr.sum()
    return float(((x + np.roll(x, -1)) * cr).sum() / (6 * A)) if abs(A) > 1e-12 else float(x.mean())


def planform(sil: dict) -> dict:
    """Top-view and side-view areas and their x-centroids, from the
    silhouettes. Sums component outlines, so where the wing passes through
    the fuselage it is counted twice -- about 1.5 m^2 on this aircraft, a 5%
    over-estimate that is stated rather than corrected."""
    top = [(polygon_area(v["top"]), _centroid_x(v["top"])) for v in sil.values()]
    side = [(polygon_area(v["side"]), _centroid_x(v["side"])) for v in sil.values()
            if "left" not in str(v)]
    At = sum(a for a, _ in top)
    As = sum(a for a, _ in side)
    return {"A_top_m2": At, "x_top_m": sum(a * x for a, x in top) / At,
            "A_side_m2": As, "x_side_m": sum(a * x for a, x in side) / As}


@dataclass
class Strips:
    """Lifting surfaces cut into spanwise strips, for the slipstream model.

    OpenVSP frame (x aft, y right, z up), metres: each strip's quarter-chord
    point, chord, panel length (along the dihedral), its 'up' unit normal
    (vertical for the wing, tilted by the dihedral for the V-tail), its
    section lift slope, its zero-lift offset (the angle to ADD to the local
    flow angle: body zero-lift angle and twist for the wing, rigged incidence
    for the tail), and which surface it belongs to. Strips inside the
    fuselage are KEPT (carry-through; a slipstream rarely reaches them).
    """
    P: np.ndarray            # (J,3)
    chord: np.ndarray
    ds: np.ndarray
    nu: np.ndarray           # (J,3) up normal
    a: np.ndarray            # section lift slope, /rad
    ashift: np.ndarray       # rad
    surface: np.ndarray      # 0 wing, 1 tail

    @classmethod
    def from_mesh(cls, manifest: dict, layout, alpha_zl_body: float,
                  key: str = "jobys4evtol", wing_rig=(6.0, 2.0), tail_rig=(1.4, 0.0),
                  n_wing: int = 24, n_tail: int = 10):
        sil = silhouettes(manifest, key)
        out = []
        for name, rec in sil.items():
            if "chord_by_y" not in rec:
                continue
            is_wing = "wing" in name.lower()
            ch = np.array(rec["chord_by_y"])           # y, le, te, z (y >= 0)
            # the wing runs through the fuselage: a lattice with a gap at the
            # root is two half-wings with tip vortices at the fuselage side
            y0 = 0.0 if is_wing else max(ch[0, 0], 0.15)
            y1 = ch[-1, 0] + 0.5 * (ch[-1, 0] - ch[-2, 0])
            nn = n_wing if is_wing else n_tail
            yy = np.linspace(y0, y1, nn + 1)
            yc = 0.5 * (yy[1:] + yy[:-1])
            le = np.interp(yc, ch[:, 0], ch[:, 1])
            te = np.interp(yc, ch[:, 0], ch[:, 2])
            zz = np.interp(yc, ch[:, 0], ch[:, 3])
            c = np.maximum(te - le, 0.05)
            dz = np.gradient(zz, yc)
            gam = np.arctan(dz)                        # dihedral, rad
            ds = np.diff(yy) / np.cos(gam)
            root, wash = wing_rig if is_wing else tail_rig
            inc = np.radians(root - wash * (yc - yc[0]) / (yc[-1] - yc[0]))
            if is_wing:
                c_mean = np.sum(inc * c * ds) / np.sum(c * ds)
                shift = -alpha_zl_body + (inc - c_mean)
                aspan = 2 * y1
                AR = aspan ** 2 / (2 * np.sum(c * ds))
            else:
                shift = inc                            # symmetric section
                AR = (2 * np.sum(ds)) ** 2 / (2 * np.sum(c * ds))
            a = 2 * math.pi * AR / (AR + 2) * 0.95
            for sg in (1.0, -1.0):
                P = np.stack([le + 0.25 * c, sg * yc, zz], axis=1)
                nu = np.stack([np.zeros_like(gam), -sg * np.sin(gam), np.cos(gam)], axis=1)
                out.append((P, c, ds, nu, np.full(nn, a), shift, np.full(nn, 0 if is_wing else 1)))
        cat = lambda i: np.concatenate([o[i] for o in out])
        return cls(P=cat(0), chord=cat(1), ds=cat(2), nu=cat(3), a=cat(4), ashift=cat(5),
                   surface=cat(6))

    @property
    def n(self):
        return len(self.chord)

    def body(self, ref_vsp):
        """Positions and normals in BODY axes (x fwd, y right, z down) about
        ref_vsp."""
        d = self.P - np.asarray(ref_vsp, float)
        P = np.stack([-d[:, 0], d[:, 1], -d[:, 2]], axis=1)
        nu = np.stack([-self.nu[:, 0], self.nu[:, 1], -self.nu[:, 2]], axis=1)
        return P, nu
