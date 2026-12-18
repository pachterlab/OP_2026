#!/usr/bin/env bash
# Set up the PING benchmark environment on a Linux server.
# Requires: miniconda3 installed at ~/miniconda3. Run it from a clone of this repository.
#
# Creates two conda environments:
#   ping      — PING, scgen, CellOT, CellFlow, GEARS, CIPHER, D-SPIN (modern torch + scvi>=1.1)
#   ping-cpa  — CPA, ChemCPA, scgen, PerturbNet, scVIDR (modern torch + scvi==0.20.3)
# and clones the external baseline code into external/ (benchmarks/setup/clone_external.sh).
# The other environments the workflows name (GPU and per-method ones) are created by
# setup_baselines.sh.
#
# Usage: bash setup_server.sh [--env-only]
#
#   --env-only  Install conda environments only; skip data download and data
#               preparation. Useful for local testing.
#
# The script does not launch the benchmarks: the K562 datasets need raw GEO files downloaded by hand
# first, and the workflows must run in the order given in docs/REPRODUCIBILITY.md (sections 2 and 4).
#
# To run detached (survives disconnect):
#   tmux new-session -d -s setup "bash setup_server.sh"
#   tmux attach -t setup
set -euo pipefail

ENV_ONLY=false
for arg in "$@"; do
    case "$arg" in
        --env-only) ENV_ONLY=true ;;
    esac
done

# Tee all output to a log file alongside the script
LOG="$(dirname "${BASH_SOURCE[0]}")/logs/setup.log"
mkdir -p "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1
echo "=== Setup started: $(date) ==="

CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
# PyTorch wheel index: cpu by default; set e.g. TORCH_WHEELS=cu121 on a GPU host (the workflow steps
# marked "gpu": true run in the ping env there: GEARS and scFoundation-GEARS).
TORCH_WHEELS="${TORCH_WHEELS:-cpu}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$PROJECT"

_conda_packages() {
    conda install -y -c conda-forge "h5py>=3.10" rdkit setuptools numba llvmlite
    if [[ "$(uname)" != "Darwin" ]]; then
        conda install -y -c conda-forge pyarrow tokenizers polars libstdcxx-ng
    fi
}

_torch_modern() {
    if [[ "$(uname)" == "Darwin" ]]; then
        pip install torch
    else
        pip install torch --index-url "https://download.pytorch.org/whl/$TORCH_WHEELS"
    fi
}

source "$CONDA_SH"

# ── ping env (modern torch stack) ───────────────────────────────────────────

echo ""
echo "=== Creating conda environment: ping ==="
if conda env list | grep -qE "^ping\s"; then
    echo "[skip] conda env ping already exists"
else
    conda create -y -n ping python=3.11
fi
conda activate ping

echo "=== [ping] Installing conda packages ==="
_conda_packages

echo "=== [ping] Installing core package ==="
pip install -e .

echo "=== [ping] Installing PyTorch ==="
_torch_modern

echo "=== [ping] Installing jax + CellFlow ==="
pip install "jax[cpu]" optax cellflow-tools

echo "=== [ping] Installing scvi-tools ==="
pip install "umap-learn==0.5.7" "scikit-learn>=1.5,<1.6" "numba>=0.58,<0.62" "scvi-tools>=1.1"

echo "=== [ping] Installing GEARS ==="
pip install cell-gears torch_geometric

echo "=== [ping] Installing scFoundation inference deps ==="
pip install einops local-attention torchvision

echo "=== [ping] Installing utilities ==="
pip install dspin certifi

echo "=== [ping] Upgrading pytorch-lightning ==="
pip install --upgrade pytorch-lightning lightning lightning-fabric

echo "=== [ping] Installing CellOT ==="
pip install git+https://github.com/bunnech/cellot.git@522d2b953da8ad244fcf36f64521487fdf763788

echo "=== [ping] Installing CIPHER ==="
pip install git+https://github.com/GoyalLab/CIPHER.git@11f0fca33b891d83032ea7788c216d02b67ca6e5

# ── ping-cpa env (modern torch; cpa-tools installed no-deps) ─────────────────

echo ""
echo "=== Creating conda environment: ping-cpa ==="
if conda env list | grep -qE "^ping-cpa\s"; then
    echo "[skip] conda env ping-cpa already exists"
else
    conda create -y -n ping-cpa python=3.10
fi
conda activate ping-cpa

echo "=== [ping-cpa] Installing conda packages ==="
_conda_packages

echo "=== [ping-cpa] Installing core package ==="
pip install -e .
pip install --upgrade setuptools

echo "=== [ping-cpa] Installing PyTorch ==="
_torch_modern

echo "=== [ping-cpa] Installing scvi-tools 0.20.3 + pytorch-lightning 1.9 ==="
pip install "scvi-tools==0.20.3" "pytorch-lightning>=1.9,<1.10"

echo "=== [ping-cpa] Installing CPA ==="
pip install cpa-tools

echo "=== [ping-cpa] Installing PerturbNet (no-deps: skips unavailable tensorflow==1.15) ==="
pip install --no-deps --ignore-requires-python git+https://github.com/welch-lab/PerturbNet.git

echo "=== [ping-cpa] Installing utilities ==="
pip install certifi

echo "=== [ping-cpa] Pinning numpy<2 and pyarrow<14 (compiled against older ABIs) ==="
pip install "numpy<2" "pyarrow>=6.0.1,<14"

echo "=== [ping-cpa] Patching torch ShardMetadata (Python 3.11 mutable-default fix) ==="
LD_LIBRARY_PATH="$HOME/miniconda3/envs/ping-cpa/lib:${LD_LIBRARY_PATH:-}" \
    python3 benchmarks/setup/patch_torch_shard.py

echo "=== [ping-cpa] Installing scgen (uses scvi 0.x API, compatible with scvi-tools 0.20.3) ==="
pip install scgen

echo "=== [ping-cpa] Patching scgen for scvi 0.x API (fixes deprecated _compat.Literal import) ==="
LD_LIBRARY_PATH="$HOME/miniconda3/envs/ping-cpa/lib:${LD_LIBRARY_PATH:-}" \
    python3 benchmarks/setup/patch_scgen_compat.py

echo "=== [ping-cpa] Patching BaguaStrategy (prevents Python 3.11 crash on import) ==="
LD_LIBRARY_PATH="$HOME/miniconda3/envs/ping-cpa/lib:${LD_LIBRARY_PATH:-}" \
    python3 benchmarks/setup/patch_lightning_bagua.py

echo "=== [ping-cpa] Patching lightning_fabric (removes pkg_resources namespace call) ==="
LD_LIBRARY_PATH="$HOME/miniconda3/envs/ping-cpa/lib:${LD_LIBRARY_PATH:-}" \
    python3 benchmarks/setup/patch_lightning_fabric.py

echo "=== [ping-cpa] Patching PerturbNet VAE (replaces TF1 vae.py with PyTorch drop-in) ==="
LD_LIBRARY_PATH="$HOME/miniconda3/envs/ping-cpa/lib:${LD_LIBRARY_PATH:-}" \
    python3 benchmarks/setup/patch_perturbnet_vae.py

# ── Shared external dependencies ─────────────────────────────────────────────

echo ""
echo "=== Cloning external dependencies (loaded via sys.path at runtime) ==="
bash benchmarks/setup/clone_external.sh

echo "=== Patching scFoundation for CPU-only inference (hardcoded .cuda() calls) ==="
"$HOME/miniconda3/envs/ping/bin/python3" benchmarks/setup/patch_scfoundation_compat.py

echo "=== Patching scVIDR for scvi 0.20.x (setup_anndata removed from scvi.data) ==="
LD_LIBRARY_PATH="$HOME/miniconda3/envs/ping-cpa/lib:${LD_LIBRARY_PATH:-}" \
    "$HOME/miniconda3/envs/ping-cpa/bin/python3" benchmarks/setup/patch_scvidr_compat.py

if [ "$ENV_ONLY" = true ]; then
    echo ""
    echo "Environment setup complete (--env-only: skipping data download and preparation)."
    exit 0
fi

# The D-SPIN PBMC releases, and GEARS's Norman release: only its GO files (go.csv, gene2go_all.pkl) are used, by the
# GEO-based K562 preparation scripts -- the expression matrix used is data/geo_norman_gears.
echo "=== Downloading data ==="
mkdir -p logs results
"$HOME/miniconda3/envs/ping/bin/python3" scripts/download_data.py --no-verify-ssl download all

echo "=== Preparing derived inputs ==="
"$HOME/miniconda3/envs/ping/bin/python3" scripts/prepare_data.py run pbmc-drug-panel-cd3

echo ""
echo "Setup complete. Next (docs/REPRODUCIBILITY.md):"
echo "  1. Download the raw GEO files for GSE133344 and GSE146194 (section 2)."
echo "  2. Run the workflows in the documented order (section 4), e.g."
echo "       python3 scripts/reproduce_results.py --results-root results run norman-genetic-perturbation"
