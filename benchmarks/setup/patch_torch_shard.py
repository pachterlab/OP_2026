#!/usr/bin/env python3
"""Fix a Python 3.11 dataclass incompatibility in torch.distributed._shard.

torch's ShardMetadata dataclass has a field with a mutable default:

    tensor_properties: TensorProperties = TensorProperties(...)

Python 3.11 raises ValueError for this. The fix is to replace the default
with field(default_factory=...), which is what torch 2.x adopted upstream.
"""

import importlib.util
import pathlib
import re
import sys

if sys.version_info < (3, 11):
    print("[skip] Python < 3.11: ShardMetadata dataclass crash does not occur")
    raise SystemExit(0)

spec = importlib.util.find_spec("torch")
if spec is None:
    print("[skip] torch not found", file=sys.stderr)
    raise SystemExit(0)

metadata_path = (
    pathlib.Path(spec.origin).parent
    / "distributed" / "_shard" / "sharded_tensor" / "metadata.py"
)

if not metadata_path.exists():
    print(f"[skip] {metadata_path} not found")
    raise SystemExit(0)

text = metadata_path.read_text()

if "default_factory=TensorProperties" in text:
    print(f"[skip] {metadata_path} already patched")
    raise SystemExit(0)

# Ensure `field` is imported from dataclasses
if "from dataclasses import" in text:
    text = re.sub(
        r"(from dataclasses import\b[^\n]*)",
        lambda m: m.group(0) if "field" in m.group(0)
                  else m.group(0).rstrip() + ", field",
        text,
        count=1,
    )
else:
    text = "from dataclasses import field\n" + text

# Replace mutable default: TensorProperties(...) → field(default_factory=...)
# Handles both TensorProperties() and TensorProperties(dtype=..., ...)
text = re.sub(
    r"(tensor_properties\s*:\s*TensorProperties\s*=\s*)TensorProperties\([^)]*\)",
    r"\1field(default_factory=TensorProperties)",
    text,
)

metadata_path.write_text(text)
print(f"[patch] fixed ShardMetadata.tensor_properties default in {metadata_path}")

# Also delete cached bytecode so Python picks up the change
for pyc in metadata_path.parent.glob("__pycache__/metadata*.pyc"):
    pyc.unlink()
    print(f"[clean] removed {pyc}")
