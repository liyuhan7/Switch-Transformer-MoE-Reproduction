"""Pytest bootstrap: make first-party packages importable from the repo root.

Guarantees that ``configs``, ``data``, ``losses``, ``models``, ``utils`` and
``tests`` resolve to this checkout for both ``pytest`` and ``python -m pytest``,
independent of the working directory and of any same-named package in
site-packages.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if sys.path[:1] != [str(ROOT)]:
    sys.path.insert(0, str(ROOT))
