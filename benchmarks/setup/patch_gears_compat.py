#!/usr/bin/env python3
"""Patch gears.py for pandas 2.0 compatibility.

Series.nonzero() was removed in pandas 2.0. Scipy sparse indexing calls
.nonzero() on boolean Series used as row selectors, so we convert to numpy.
"""

import site
from pathlib import Path


def patch() -> None:
    old = "self.adata.X[self.adata.obs.condition == 'ctrl']"
    new = "self.adata.X[(self.adata.obs.condition == 'ctrl').to_numpy()]"

    for sp in site.getsitepackages():
        target = Path(sp) / "gears" / "gears.py"
        if not target.exists():
            continue
        text = target.read_text()
        if new in text:
            print(f"[skip] already patched: {target}")
            return
        if old not in text:
            print(f"[skip] pattern not found: {target}")
            return
        target.write_text(text.replace(old, new))
        print(f"[patched] {target}")
        return

    print("[error] gears/gears.py not found in any site-packages directory")


if __name__ == "__main__":
    patch()
