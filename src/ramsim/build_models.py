"""Compatibility shim: this module moved to `ramsim.vehicle.build`.

Kept so that the ~45 call sites across research/, tests/ and the viewer did not
have to be rewritten in the same commit as the move -- a packaging change that
also edits 45 files cannot be proven neutral by reading it. Prefer the new path
in new code; this one is not going away on any announced schedule, because it
costs three lines.

The swap below makes `ramsim.build_models` and `ramsim.vehicle.build` the SAME
module object, not two namespaces with equal contents: importlib re-reads
sys.modules after executing a module and binds what it finds there, so both
`import ramsim.build_models as x` and `from ramsim.build_models import y` resolve to the
real module. Identity matters -- two copies would mean two sets of module-level
state and isinstance checks that disagree. tests/test_vehicle_package.py asserts
it, so a change in import machinery shows up as a test failure rather than as a
mystery.
"""
import sys

from ramsim.vehicle import build as _real

sys.modules[__name__] = _real
