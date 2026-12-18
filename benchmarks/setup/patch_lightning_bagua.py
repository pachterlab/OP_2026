#!/usr/bin/env python3
"""Patch pytorch_lightning 1.9 for Python 3.11 compatibility.

pytorch-lightning 1.9 unconditionally imports several distributed backends
(BaguaStrategy, ColossalAIStrategy) and the FSDP precision plugin in their
__init__.py files. Each triggers a torch.distributed.fsdp import chain that
crashes on Python 3.11 with:

    ValueError: mutable default ... for field tensor_properties

None of these are used in PING benchmarks. This script removes the problematic
import lines from strategies/__init__.py and plugins/precision/__init__.py so
the package loads without pulling in the broken FSDP code.
"""

import importlib.util
import pathlib
import re
import sys

if sys.version_info < (3, 11):
    print("[skip] Python < 3.11: pytorch_lightning 1.9 FSDP crash does not occur")
    raise SystemExit(0)

spec = importlib.util.find_spec("pytorch_lightning")
if spec is None:
    print("[skip] pytorch_lightning not found", file=sys.stderr)
    raise SystemExit(0)

pl_root = pathlib.Path(spec.origin).parent

PATCHES = {
    pl_root / "strategies" / "__init__.py": [
        r".*BaguaStrategy.*\n",
        r".*ColossalAIStrategy.*\n",
        r".*DDPFullyShardedNativeStrategy.*\n",
    ],
    pl_root / "plugins" / "precision" / "__init__.py": [
        r".*FullyShardedNativeNativeMixedPrecisionPlugin.*\n",
    ],
}

for path, patterns in PATCHES.items():
    if not path.exists():
        print(f"[skip] {path} not found")
        continue
    original = path.read_text()
    patched = original
    for pattern in patterns:
        patched = re.sub(pattern, "", patched)
    if patched == original:
        print(f"[skip] {path.name} already patched")
    else:
        path.write_text(patched)
        removed = len(original.splitlines()) - len(patched.splitlines())
        print(f"[patch] removed {removed} line(s) from {path}")
