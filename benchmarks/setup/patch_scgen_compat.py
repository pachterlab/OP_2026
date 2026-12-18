#!/usr/bin/env python3
"""Patch scgen 2.x for scvi-tools API compatibility.

scgen was written against the scvi-tools 0.x API but has two compatibility issues:

Against scvi-tools 0.20.3 (ping-cpa env):
  scvi._compat.Literal raises DeprecationWarning as an exception at import time.
  Fix: import Literal from typing directly.

Against scvi-tools 1.x (ping env), additionally:
  - LossRecorder was renamed to LossOutput with keyword-only constructor arguments.
  - Inference output keys changed from "qz_m"/"qz_v" to "qzm"/"qzv".

All changes are in scgen/_scgenvae.py only.
"""

import importlib.util
import pathlib
import sys

spec = importlib.util.find_spec("scgen")
if spec is None:
    print("[skip] scgen not found", file=sys.stderr)
    raise SystemExit(0)

path = pathlib.Path(spec.origin).parent / "_scgenvae.py"

if not path.exists():
    print(f"[skip] {path} not found")
    raise SystemExit(0)

text = path.read_text()

if "scvi._compat" not in text and "LossRecorder" not in text:
    print(f"[skip] {path.name} already patched")
    raise SystemExit(0)

# Fix 1 (all scvi versions): _compat.Literal → typing.Literal
text = text.replace(
    "from scvi._compat import Literal",
    "from typing import Literal",
)

# Check scvi version to determine which additional fixes apply
scvi_spec = importlib.util.find_spec("scvi")
scvi_version = (0, 0)
if scvi_spec is not None:
    try:
        import importlib.metadata
        ver = importlib.metadata.version("scvi-tools")
        parts = ver.split(".")
        scvi_version = (int(parts[0]), int(parts[1]))
    except Exception:
        pass

if scvi_version >= (1, 0):
    # Fix 2 (scvi >= 1.0): LossRecorder renamed to LossOutput
    text = text.replace(
        "from scvi.module.base import BaseModuleClass, LossRecorder, auto_move_data",
        "from scvi.module.base import BaseModuleClass, LossOutput, auto_move_data",
    )
    text = text.replace(
        "return LossRecorder(loss, rl, kld)",
        "return LossOutput(loss=loss, reconstruction_loss=rl, kl_local=kld)",
    )
    # Fix 3 (scvi >= 1.0): inference output keys changed
    text = text.replace(
        'outputs = dict(z=z, qz_m=qz_m, qz_v=qz_v)',
        'outputs = dict(z=z, qzm=qz_m, qzv=qz_v)',
    )
    text = text.replace('inference_outputs["qz_m"]', 'inference_outputs["qzm"]')
    text = text.replace('inference_outputs["qz_v"]', 'inference_outputs["qzv"]')
    print(f"[patch] patched scgen/_scgenvae.py for scvi-tools {scvi_version[0]}.x API (full patch)")
else:
    print(f"[patch] patched scgen/_scgenvae.py for scvi-tools 0.x API (Literal only)")

path.write_text(text)
