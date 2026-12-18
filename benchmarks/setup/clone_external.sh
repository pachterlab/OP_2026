#!/usr/bin/env bash
# Clone the external baseline code the benchmarks load from external/ (via sys.path or PYTHONPATH),
# each at the commit the reported results were produced with.
#
# Usage: bash benchmarks/setup/clone_external.sh
#
# Existing checkouts are left untouched. external/ is gitignored.
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT"
mkdir -p external

clone_pinned() {  # clone_pinned <url> <directory under external/> <commit>
    local url="$1" dest="external/$2" commit="$3"
    if [ -d "$dest" ]; then
        echo "[skip] $dest already exists"
        return
    fi
    git clone "$url" "$dest"
    git -C "$dest" checkout --quiet "$commit"
    echo "[ok] $dest at ${commit:0:10}"
}

# PBMC drug baselines
clone_pinned https://github.com/BhattacharyaLab/scVIDR.git      scVIDR-main     bcb6a96c85cddc4eef052be739c122efb737fe0e
clone_pinned https://github.com/theislab/chemCPA.git            chemCPA-main    43e830eb0958c54e4aa64442c17ec0fed19b3f15
clone_pinned https://github.com/welch-lab/PerturbNet.git        PerturbNet-main e1375b2ca71c87d5b7277c45648ed06fe335a38d
clone_pinned https://github.com/bunnech/cellot.git              cellot-main     522d2b953da8ad244fcf36f64521487fdf763788

# K562 genetic baselines
clone_pinned https://github.com/biomap-research/scFoundation.git scFoundation   397631c495eddf9ad6644fc00c6ea8139e651245
clone_pinned https://github.com/BaiDing1234/AttentionPert.git   AttentionPert   8746d1a7f29c06784321340da19c8a8f42fa4eaf
clone_pinned https://github.com/insitro/sams-vae.git            sams-vae        10d781c9595b38e434f00b5670c1deb15ffaf632

# The CellOT steps put external/cellot_pkg on PYTHONPATH: it holds only the `cellot` package, so that
# nothing else at the root of the CellOT repository is importable.
if [ ! -d external/cellot_pkg/cellot ]; then
    mkdir -p external/cellot_pkg
    cp -R external/cellot-main/cellot external/cellot_pkg/cellot
    echo "[ok] external/cellot_pkg/cellot"
else
    echo "[skip] external/cellot_pkg/cellot already exists"
fi

echo "[note] scFoundation model weights are NOT fetched by this script (SharePoint"
echo "       link, no scriptable download) -- manually download models.ckpt from"
echo "       the link in external/scFoundation/model/models/download.txt and place"
echo "       it at external/scFoundation/model/models/models.ckpt before running"
echo "       any scFoundation-GEARS benchmark."
