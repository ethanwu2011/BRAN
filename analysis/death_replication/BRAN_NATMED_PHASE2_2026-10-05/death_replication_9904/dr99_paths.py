"""Import paths for the NHANES 1999 to 2004 death replication (DR99).

Order on sys.path is this folder first, then the F6X folder, the D2R folder,
the knhanes_modalities folder and the project root. ``f6x_paths`` arranges
the last four exactly as F6X attempt 2 ran with them. Two earlier analysis
folders hold a module named ``run``, so DR99 never imports ``run`` by name.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = Path("$BRAN_WORKSPACE")
F6X_DIR = PROJECT_ROOT / "BRAN_NATMED_PUSH_2026-10-02" / "fig6_discovery_expansion"
D2R_DIR = PROJECT_ROOT / "BRAN_OVERNIGHT_2026-10-01" / "discovery_retina_taught_axis"
KNM_DIR = PROJECT_ROOT / "BRAN_OVERNIGHT_2026-10-01" / "knhanes_modalities"
D2R_ATTEMPT3_DIR = D2R_DIR / "EXECUTE_ATTEMPT3"
KNM_ATTEMPT1_DIR = KNM_DIR / "results" / "attempt_01"
F6X_ATTEMPT1_DIR = F6X_DIR / "EXECUTE_ATTEMPT1"
F6X_ATTEMPT2_DIR = F6X_DIR / "EXECUTE_ATTEMPT2"

if str(F6X_DIR) not in sys.path:
    sys.path.insert(0, str(F6X_DIR))
import f6x_paths  # noqa: E402,F401  (places F6X, D2R and knhanes_modalities on sys.path)

if str(HERE) in sys.path:
    sys.path.remove(str(HERE))
sys.path.insert(0, str(HERE))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


def load_module_from(path: Path, name: str):
    """Load an earlier runner module by file path under a private name (selftest fixtures only)."""
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
