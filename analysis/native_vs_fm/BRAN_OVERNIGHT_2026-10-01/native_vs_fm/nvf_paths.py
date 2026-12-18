"""Import paths for the native versus foundation-model readout analysis.

This folder imports the tuned benchmark code and the project helpers read
only. Bytecode writing is switched off before any import so that no cache
files appear in the tuned benchmark folder or the project root.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
OVERNIGHT = HERE.parent
ROOT = OVERNIGHT.parent  # $BRAN_WORKSPACE
TUNED = OVERNIGHT / "tuned_benchmark"
TUNED_RUNNER_NAME = "tb_run"


def install() -> None:
    """Put this folder first, the tuned benchmark second and the root third."""
    for path in (str(ROOT), str(TUNED), str(HERE)):
        if path in sys.path:
            sys.path.remove(path)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(TUNED))
    sys.path.insert(0, str(HERE))


def tuned_runner():
    """Import the unchanged tuned benchmark runner under a distinct name.

    Its file is called run.py, which is too generic to import by name. The
    module executes exactly as written. Its own path helper reorders sys.path,
    which is harmless because every module in this folder has an nvf prefix.
    """
    if TUNED_RUNNER_NAME in sys.modules:
        return sys.modules[TUNED_RUNNER_NAME]
    spec = importlib.util.spec_from_file_location(TUNED_RUNNER_NAME, TUNED / "run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[TUNED_RUNNER_NAME] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(TUNED_RUNNER_NAME, None)
        raise
    return module
