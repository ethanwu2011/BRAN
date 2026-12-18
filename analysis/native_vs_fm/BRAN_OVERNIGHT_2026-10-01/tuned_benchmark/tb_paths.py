"""Import paths for the tuned benchmark folder.

The project root is appended so that existing project helpers can be
imported. Nothing here reads data.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # $BRAN_WORKSPACE


def install() -> None:
    """Put this folder first and the project root second on sys.path."""
    for path in (str(ROOT), str(HERE)):
        if path in sys.path:
            sys.path.remove(path)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(HERE))
