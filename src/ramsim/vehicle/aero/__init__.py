"""
ramsim.vehicle.aero -- aerodynamic baselines for the vehicle model.

This package holds provenance for the third-party OpenVSP geometry, the tools
that prepare and sweep it, and (Phase 2) the table the simulator reads.
Nothing in ramsim imports it, so an absent model file cannot break a
simulation.

  See docs/HANDOFF_VEHICLE.md for status, limitations and what is next, and
  ENVIRONMENT.md here for the technical record.

  __init__.py      provenance: which geometry, whose, which bytes
  inspect_vsp.py   what is in a file, and what is missing from it
  prepare_vsp.py   add control surfaces / actuator disks, in code
  sweep.py         run VSPAERO + ParasiteDrag + MassProp -> one JSON table
  export_mesh.py   per-component OBJs + hinge lines for the Tigar viewer

WHY A TABLE AND NOT A SOLVER CALL. VSPAERO is a vortex-lattice code with an
empirical viscous buildup; one polar takes seconds to minutes. A traffic
simulation evaluates the aero model millions of times, so the solver runs
OFFLINE, once, over a grid of (alpha, beta, Mach, control deflection, tilt),
and the simulation interpolates the result. That also means the expensive
artefact is a data file we can version and ship, and OpenVSP is a developer
dependency rather than a runtime one.

WHY NOT COMMIT THE GEOMETRY. The .vsp3 files are third-party: published to the
OpenVSP Hangar by other people, and the Hangar states no redistribution terms
we could read (the site renders client-side). Vendoring a few megabytes of
someone else's CAD under an unknown licence is a decision for a human, not a
default. So the files are gitignored and this module records their identity
instead: a collaborator fetches them, drops them in, and `verify()` tells them
whether they have the same bytes the swept tables were built from. That is the
part that actually matters for reproducibility -- a committed file nobody can
re-derive is not more reproducible than a hash anyone can check.

UNITS ARE LOAD-BEARING. The two geometries are in DIFFERENT unit systems -- the
Joby model is in FEET, the RAM6 concept in METRES -- and every reference area,
span and chord read out of a file is in that file's units. A reference area off
by 10.76 produces a drag coefficient off by 10.76 and no error message. The
manifest records `units` per model for exactly this reason, and
`VspModel.to_metres` raises on an unrecognised value rather than defaulting.

USAGE

    from ramsim.vehicle import aero
    aero.models()                     # the keys, default first
    aero.vsp_path("jobys4evtol")      # where to put the file / where it is
    aero.verify("jobys4evtol")        # -> VspModel; raises if missing/altered
    aero.verify("jobys4evtol", record=True)   # first time: pin the hash
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
VSP_DIR = os.path.join(HERE, "vsp")
MANIFEST = os.path.join(VSP_DIR, "MANIFEST.json")

__all__ = ["VSP_DIR", "MANIFEST", "VspModel", "manifest", "models",
           "vsp_path", "sha256", "verify", "VspModelError"]


class VspModelError(RuntimeError):
    """The geometry is missing, or is not the geometry the manifest names."""


@dataclass(frozen=True)
class VspModel:
    """A geometry file and what we know about where it came from."""
    key: str
    path: str
    sha256: str
    name: str
    source_url: str
    author: str
    year: object
    licence: str
    retrieved: str
    units: str
    derivation: str = ""
    geometry: dict = None
    caveats: tuple = ()

    @property
    def size_mb(self) -> float:
        return os.path.getsize(self.path) / 1e6

    @property
    def to_metres(self) -> float:
        """Multiply a LENGTH from this file by this to get metres.

        Areas take the square of it. There is no guessing here: the factor
        comes from the manifest's `units`, and an unrecognised value raises
        rather than defaulting to 1.0 -- a silent 3.28x is worse than a stop.
        """
        u = (self.units or "").strip().lower()
        if u in ("m", "metre", "meter", "metres", "meters"):
            return 1.0
        if u in ("ft", "foot", "feet"):
            return 0.3048
        if u in ("in", "inch", "inches"):
            return 0.0254
        raise VspModelError(
            "model %r declares units %r, which this module does not know. "
            "Fix `units` in MANIFEST.json; do not assume metres."
            % (self.key, self.units))


def manifest() -> dict:
    """The provenance record. Hand-maintained; see vsp/README.md."""
    with open(MANIFEST) as fh:
        return json.load(fh)


def models() -> list:
    """Keys of the geometries this repo knows about, default first."""
    m = manifest()
    keys = sorted(m["models"])
    d = m.get("default")
    return ([d] + [k for k in keys if k != d]) if d in m["models"] else keys


def _entry(key: Optional[str] = None):
    m = manifest()
    key = key or m.get("default") or models()[0]
    if key not in m["models"]:
        raise VspModelError("no such model %r; known: %s"
                            % (key, ", ".join(models())))
    return key, m["models"][key]


def vsp_path(key: Optional[str] = None) -> str:
    """Absolute path the geometry is expected at.

    Returns the path whether or not the file exists -- it is also the answer to
    "where do I put it?", which is the question asked more often.
    """
    _, e = _entry(key)
    return os.path.join(VSP_DIR, e["filename"])


def sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify(key: Optional[str] = None, record: bool = False) -> VspModel:
    """Check one geometry on disk against the manifest.

    `record=True` is for the first person to fetch the file: it writes the
    observed hash into the manifest instead of comparing against it. That is a
    deliberate, explicit act -- the default refuses to overwrite a recorded
    hash, because silently accepting new bytes would defeat the point.
    """
    key, e = _entry(key)
    p = os.path.join(VSP_DIR, e["filename"])
    if not os.path.exists(p):
        raise VspModelError(
            "OpenVSP geometry not found at %s\n"
            "Fetch it from %s and copy it there (see %s)."
            % (p, e.get("source_url", "the source in MANIFEST.json"),
               os.path.join(VSP_DIR, "README.md")))
    got = sha256(p)
    want = (e.get("sha256") or "").strip().lower()
    if record:
        if want and want != got:
            raise VspModelError(
                "MANIFEST.json already records sha256 %s for %r but the file "
                "on disk is %s. Refusing to overwrite: either you have a "
                "different revision of the model (say so in `caveats` and "
                "clear `sha256` by hand) or the file is corrupt."
                % (want, key, got))
        if not want:
            m = manifest()
            m["models"][key]["sha256"] = got
            with open(MANIFEST, "w") as fh:
                json.dump(m, fh, indent=2)
                fh.write("\n")
    elif not want:
        raise VspModelError(
            "MANIFEST.json records no sha256 for %s. Run "
            "verify(%r, record=True) once to pin the bytes you fetched."
            % (e["filename"], key))
    elif want != got:
        raise VspModelError(
            "OpenVSP geometry at %s does not match the manifest.\n"
            "  manifest: %s\n  on disk : %s\n"
            "Any swept aero table in this repo was built from the manifest "
            "revision, so they cannot be compared until this is resolved."
            % (p, want, got))
    return VspModel(key=key, path=p, sha256=got, name=e.get("name", ""),
                    source_url=e.get("source_url", ""),
                    author=e.get("author", ""), year=e.get("year"),
                    licence=e.get("licence", ""),
                    retrieved=e.get("retrieved", ""), units=e.get("units", ""),
                    derivation=e.get("derivation", ""),
                    geometry=e.get("geometry") or {},
                    caveats=tuple(e.get("caveats") or ()))
