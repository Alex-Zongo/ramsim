"""Make the tests work whether or not the package is installed.

If `ramsim` is importable (the normal case -- `pip install -e .`), use it as
installed. If not, fall back to src/ so a fresh clone can run the suite without a
build step. The fallback is second so an installed package always wins; otherwise
the tests could silently pass against stale source while the wheel is broken.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    import ramsim  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, os.path.join(ROOT, "src"))
