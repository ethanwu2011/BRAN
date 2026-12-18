"""Import paths for the Figure 6 discovery expansion (F6X).

Order on sys.path is this folder first, then the D2R folder, then the
knhanes_modalities folder, then the project root. Both earlier folders hold a
module named ``run``, so F6X never imports ``run`` by name. The D2R runner is
loaded by file path in the selftest only (``load_d2r_run``).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = Path("$BRAN_WORKSPACE")
OVERNIGHT = PROJECT_ROOT / "BRAN_OVERNIGHT_2026-10-01"
D2R_DIR = OVERNIGHT / "discovery_retina_taught_axis"
KNM_DIR = OVERNIGHT / "knhanes_modalities"
D2R_ATTEMPT3_DIR = D2R_DIR / "EXECUTE_ATTEMPT3"
KNM_ATTEMPT1_DIR = KNM_DIR / "results" / "attempt_01"

for _path in (str(KNM_DIR), str(D2R_DIR), str(HERE)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


def load_d2r_run():
    """Load the D2R runner module by path under a private name (selftest only)."""
    name = "f6x_d2r_run_module"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, D2R_DIR / "run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
