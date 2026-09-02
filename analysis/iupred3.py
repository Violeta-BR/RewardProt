#!/usr/bin/env python3
"""Executable wrapper for the copied IUPred3 source tree.

This keeps the original IUPred3 command-line interface but ensures the code runs
with the active Python interpreter from the conda environment.
"""

from __future__ import annotations

import os
import runpy
import sys


IUPRED3_DIR = os.environ.get("IUPRED3_DIR")
if not IUPRED3_DIR:
    raise SystemExit(
        "Set IUPRED3_DIR to your IUPred3 installation, e.g.\n"
        "  export IUPRED3_DIR=/path/to/iupred3\n"
        "IUPred3 is distributed separately: https://iupred3.elte.hu/")
IUPRED3_SCRIPT = os.path.join(IUPRED3_DIR, "iupred3.py")

if not os.path.isfile(IUPRED3_SCRIPT):
		raise FileNotFoundError(f"IUPred3 not found at {IUPRED3_SCRIPT}")

if IUPRED3_DIR not in sys.path:
		sys.path.insert(0, IUPRED3_DIR)

runpy.run_path(IUPRED3_SCRIPT, run_name="__main__")
