"""Test bootstrap: let the math tests import ssd submodules on CPU-only boxes.

ssd/__init__.py pulls in the full engine (flashinfer, sgl_kernel — GPU-only
wheels). The math tests only need ssd.engine.spec_sched, ssd.engine.flash_ssd_attn,
ssd.engine.helpers.mask_helpers and ssd.utils.async_helpers — none of which
need a GPU. On a box without flashinfer we register the `ssd` package
namespace WITHOUT executing its __init__, so submodule imports work directly.
On the GPU box the real package is used, so these tests also guard against
import rot there.
"""

import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ssd.paths hard-requires these; tests never touch real models/datasets.
os.environ.setdefault("SSD_HF_CACHE", "/tmp/ssd-hf-cache")
os.environ.setdefault("SSD_DATASET_DIR", "/tmp/ssd-datasets")

try:
    import flashinfer  # noqa: F401  (GPU box: real package import works)
except ImportError:
    for name, path in [
        ("ssd", ROOT / "ssd"),
        ("ssd.engine", ROOT / "ssd" / "engine"),
        ("ssd.engine.helpers", ROOT / "ssd" / "engine" / "helpers"),
        ("ssd.utils", ROOT / "ssd" / "utils"),
        ("ssd.utils.async_helpers", ROOT / "ssd" / "utils" / "async_helpers"),
    ]:
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(path)]
            sys.modules[name] = pkg
