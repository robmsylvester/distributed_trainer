#!/usr/bin/env python3
"""Repo-root launcher for the GPU-aware bootstrap.

Works before the package is installed (adds the repo to ``sys.path``).

    python install.py
    python install.py --dev
    python install.py --cpu
    python install.py --cuda 12.8
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from distributed_trainer.bootstrap import main

if __name__ == "__main__":
    raise SystemExit(main())
