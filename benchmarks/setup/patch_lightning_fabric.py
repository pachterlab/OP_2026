#!/usr/bin/env python3
"""Remove pkg_resources.declare_namespace calls from lightning packages.

lightning_fabric and pytorch_lightning 1.9.x both call
pkg_resources.declare_namespace(__name__) in their __init__.py files. In conda
environments where conda and pip both manage setuptools, pkg_resources can fail
to import even though setuptools is installed. This affects Python 3.10 and 3.11.

The declare_namespace call is only needed for old-style namespace packages and
is not required for these packages to function correctly.
"""

import importlib.util
import pathlib
import sys

PACKAGES = ["lightning_fabric", "pytorch_lightning"]

any_patched = False
for pkg in PACKAGES:
    spec = importlib.util.find_spec(pkg)
    if spec is None:
        print(f"[skip] {pkg} not found", file=sys.stderr)
        continue

    path = pathlib.Path(spec.origin)
    text = path.read_text()

    if "pkg_resources" not in text:
        print(f"[skip] pkg_resources already absent from {path.name} ({pkg})")
        continue

    patched = "\n".join(
        line for line in text.splitlines()
        if "pkg_resources" not in line
    )
    path.write_text(patched)
    print(f"[patch] removed pkg_resources.declare_namespace from {path}")
    any_patched = True

if not any_patched:
    print("[skip] all packages already patched")
