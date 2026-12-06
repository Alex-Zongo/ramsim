"""
The vehicle package: that it is importable both ways, and that the two ways are
the same thing.

The golden test proves the move did not change any number. This proves it did
not change any IMPORT -- which is the other half of "pure move", and the half
that a simulation run cannot detect, because the simulator was updated to the
new paths while research/, the viewer and the figure scripts were not.
"""
from __future__ import annotations

import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# (old dotted path, new dotted path) for every module the move touched.
MOVED = [("ramsim.evtol_config", "ramsim.vehicle.config"),
         ("ramsim.evtol_dynamics_v2", "ramsim.vehicle.dynamics"),
         ("ramsim.evtol_maneuver", "ramsim.vehicle.maneuver"),
         ("ramsim.build_models", "ramsim.vehicle.build")]


@pytest.mark.parametrize("old,new", MOVED)
def test_old_path_is_the_same_module_object(old, new):
    """Not "has the same contents" -- IS the same module.

    Two module objects with equal contents would mean two copies of every
    module-level default and two classes that fail each other's isinstance
    checks. The shims swap sys.modules precisely to avoid that, and this is the
    assertion that catches it if a future Python changes when importlib reads
    sys.modules back.
    """
    import importlib
    assert importlib.import_module(old) is importlib.import_module(new)


@pytest.mark.parametrize("old,new", MOVED)
def test_both_import_forms_work(old, new):
    """`import a.b as c` and `from a.b import name` take different paths
    through importlib, and the shim has to satisfy both."""
    ns = {}
    exec(f"import {old} as m", ns)          # noqa: S102 - testing import forms
    exec(f"from {old} import __doc__ as d", ns)
    assert ns["m"].__name__ == new


def test_first_tier_api():
    """The one-call surface: a vehicle and a power number, no classes."""
    from ramsim.vehicle import build_joby, min_power_speed, KT
    m = build_joby("current")
    v, p_w = min_power_speed(m)               # (V [m/s], P [W])
    assert 25.0 < v < 60.0                   # ~50-110 kt, sanity only
    assert 50e3 < p_w < 400e3                # loiter draw, order of magnitude
    assert 0.5 < KT < 0.6
    assert m.max_range_km(soc0=0.90) > 50.0


def test_second_tier_api():
    """The customisation surface: the classes a user swaps out."""
    from ramsim.vehicle.dynamics import EVTOLModel
    from ramsim.vehicle import config as cfg
    assert hasattr(cfg, "JOBY_S4_CLASS") and hasattr(cfg, "NASA_6TR_E")
    from ramsim.vehicle import build_joby
    assert isinstance(build_joby("current"), EVTOLModel)


def test_vehicle_does_not_import_the_traffic_layers():
    """The claim that makes the package releasable on its own.

    The vehicle model may not reach upward into the simulator: if it did, anyone
    wanting the dynamics would inherit the network simulator, the deconfliction
    layers and their dependencies. Checked on the source rather than at runtime,
    because a conditional import inside a function would pass a runtime check.
    """
    import re
    bad = re.compile(r"^\s*(?:from|import)\s+ramsim\.(?!vehicle\b)")
    offenders = []
    vdir = os.path.join(ROOT, "src", "ramsim", "vehicle")
    for base, _, files in os.walk(vdir):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            p = os.path.join(base, fn)
            with open(p) as fh:
                for i, line in enumerate(fh, 1):
                    if bad.match(line):
                        offenders.append(f"{os.path.relpath(p, ROOT)}:{i}: "
                                         f"{line.strip()}")
    assert not offenders, ("ramsim.vehicle must not import the traffic layers:\n  "
                           + "\n  ".join(offenders))


def test_aero_manifest_is_well_formed():
    """Every model must carry provenance AND units.

    `units` is the one field that silently corrupts results if it is wrong:
    the two geometries we have are in different unit systems, so a missing or
    unrecognised value has to fail loudly rather than default.
    """
    from ramsim.vehicle import aero
    m = aero.manifest()
    assert m["default"] in m["models"]
    assert aero.models()[0] == m["default"], "default must be listed first"
    for key, e in m["models"].items():
        assert e["filename"].endswith(".vsp3"), key
        assert "airshow.openvsp.org" in e["source_url"], key
        assert e["author"] and not e["author"].startswith("TODO"), key
        assert e["licence"] and not e["licence"].startswith("TODO"), key
        assert e["units"] in ("m", "ft", "in"), (key, e.get("units"))
        assert aero.vsp_path(key).endswith(e["filename"]), key


def test_aero_rejects_an_unknown_unit():
    """to_metres must refuse to guess. A silent 3.28x is worse than a stop."""
    from ramsim.vehicle import aero
    bad = aero.VspModel(key="x", path=__file__, sha256="", name="", units="cubits",
                        source_url="", author="", year=0, licence="", retrieved="")
    with pytest.raises(aero.VspModelError) as e:
        bad.to_metres
    assert "cubits" in str(e.value)
    assert aero.VspModel(key="x", path=__file__, sha256="", name="", units="ft",
                         source_url="", author="", year=0, licence="",
                         retrieved="").to_metres == 0.3048


def test_aero_reports_a_missing_model_clearly():
    """The .vsp3 files are not in the repo, so this is the path every
    collaborator hits first. It must say where to put the file."""
    from ramsim.vehicle import aero
    key = aero.models()[0]
    if os.path.exists(aero.vsp_path(key)):
        pytest.skip("geometry present; nothing to assert about its absence")
    with pytest.raises(aero.VspModelError) as e:
        aero.verify(key)
    assert aero.manifest()["models"][key]["source_url"] in str(e.value)
    assert aero.VSP_DIR in str(e.value)


def test_aero_unknown_key_names_the_known_ones():
    from ramsim.vehicle import aero
    with pytest.raises(aero.VspModelError) as e:
        aero.verify("not-a-model")
    for k in aero.models():
        assert k in str(e.value)


def test_aero_is_not_imported_by_the_simulator():
    """An absent geometry file may not be able to break a simulation run."""
    import subprocess
    import sys
    out = subprocess.run(
        [sys.executable, "-c",
         "import ramsim.network_sim, ramsim.vehicle, sys;"
         "print('ramsim.vehicle.aero' in sys.modules)"],
        capture_output=True, text=True,
        cwd=ROOT, env={**os.environ,
                       "PYTHONPATH": os.path.join(ROOT, "src")})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False", out.stdout
