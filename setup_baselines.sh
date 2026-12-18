#!/usr/bin/env bash
# Create the per-method conda environments the baseline workflow steps name ("conda_env" in
# workflows/reproduction_workflows.json), beyond the ping and ping-cpa environments of setup_server.sh.
# Requires: miniconda3 installed at ~/miniconda3, Linux. Run it from a clone of this repository, after
# setup_server.sh (it uses the external/ checkouts that script clones).
#
# Usage: bash setup_baselines.sh [ENV ...]        (no arguments: all of them)
#
#   ping-cpa-gpu    CPA, scGen, CellOT, PerturbNet (leave-one-combination-out) on GPU   (scvi-tools 0.20.3)
#   cellflow-gpu    CellFlow on GPU                                                     (jax, CUDA 12)
#   biolord   biolord
#   scouter   Scouter
#   attentionpert   AttentionPert
#   samsvae   SAMS-VAE                              (the conda lock file of its own repository)
#   ping-state      ARC/STATE
#
# PyTorch wheels are CUDA 12.1 builds by default; set TORCH_WHEELS (e.g. cu118, cpu) for another build.
# Package versions are those of the environments the reported results were produced with.
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT"
TORCH_WHEELS="${TORCH_WHEELS:-cu121}"
TORCH_INDEX="https://download.pytorch.org/whl/$TORCH_WHEELS"

source "$HOME/miniconda3/etc/profile.d/conda.sh"

_create() {  # _create <env> <python version>; returns 1 if the env already exists
    if conda env list | grep -qE "^$1\s"; then
        echo "[skip] conda env $1 already exists"
        return 1
    fi
    conda create -y -n "$1" "python=$2"
}

setup_ping_cpa_gpu() {
    _create ping-cpa-gpu 3.10 || return 0
    conda activate ping-cpa-gpu
    conda install -y -c conda-forge "h5py>=3.10" rdkit setuptools numba llvmlite pyarrow tokenizers polars libstdcxx-ng
    pip install -e .
    pip install --upgrade setuptools
    pip install "scvi-tools==0.20.3" "pytorch-lightning>=1.9,<1.10"
    # scvi-tools 0.20.3 needs torch 2.0, which has no CUDA 12 build
    pip install "torch==2.0.0" --index-url https://download.pytorch.org/whl/cu118
    pip install cpa-tools
    pip install --no-deps --ignore-requires-python \
        git+https://github.com/welch-lab/PerturbNet.git@e1375b2ca71c87d5b7277c45648ed06fe335a38d
    pip install certifi
    pip install "numpy<2" "pyarrow>=6.0.1,<14"
    python3 benchmarks/setup/patch_torch_shard.py
    pip install scgen
    python3 benchmarks/setup/patch_scgen_compat.py
    python3 benchmarks/setup/patch_lightning_bagua.py
    python3 benchmarks/setup/patch_lightning_fabric.py
    python3 benchmarks/setup/patch_perturbnet_vae.py
    # CellOT is not installed here: its steps put external/cellot_pkg on PYTHONPATH.
    conda deactivate
}

setup_cellflow_gpu() {
    _create cellflow-gpu 3.11 || return 0
    conda activate cellflow-gpu
    pip install -e .
    pip install "jax[cuda12]==0.10.1" "cellflow-tools==0.0.9" optax
    pip install "umap-learn==0.5.7" "scikit-learn>=1.5,<1.6"
    conda deactivate
}

setup_biolord() {
    _create biolord 3.10 || return 0
    conda activate biolord
    conda install -y -c conda-forge "h5py>=3.9"
    pip install "torch==2.5.1" --index-url "$TORCH_INDEX"
    pip install "biolord==0.0.3" rdkit
    pip install -e .
    conda deactivate
}

setup_scouter() {
    _create scouter 3.10 || return 0
    conda activate scouter
    conda install -y -c conda-forge "h5py>=3.9"
    pip install "torch==2.5.1" --index-url "$TORCH_INDEX"
    pip install "scouter-learn==0.1.10"
    # PING is not installed here: the Scouter steps score with the ping environment's interpreter.
    conda deactivate
}

setup_attentionpert() {
    _create attentionpert 3.10 || return 0
    conda activate attentionpert
    conda install -y -c conda-forge "h5py>=3.9"
    pip install "torch==2.5.1" --index-url "$TORCH_INDEX"
    pip install torch_geometric "cell-gears==0.1.2"
    # AttentionPert itself is loaded from external/AttentionPert (--attentionpert-repo).
    conda deactivate
}

setup_samsvae() {
    if conda env list | grep -qE "^samsvae\s"; then
        echo "[skip] conda env samsvae already exists"
        return 0
    fi
    [ -d external/sams-vae ] || bash benchmarks/setup/clone_external.sh
    conda create -y --name samsvae --file external/sams-vae/env/conda-linux-64.lock
    conda activate samsvae
    pip install -e external/sams-vae
    conda deactivate
}

setup_ping_state() {
    _create ping-state 3.11 || return 0
    conda activate ping-state
    pip install "torch==2.5.1" --index-url "$TORCH_INDEX"
    pip install "arc-state==0.11.1"
    pip install -e .
    conda deactivate
}

ALL="ping-cpa-gpu cellflow-gpu biolord scouter attentionpert samsvae ping-state"
for env in ${@:-$ALL}; do
    echo ""
    echo "=== Creating conda environment: $env ==="
    case "$env" in
        ping-cpa-gpu)  setup_ping_cpa_gpu ;;
        cellflow-gpu)  setup_cellflow_gpu ;;
        biolord) setup_biolord ;;
        scouter) setup_scouter ;;
        attentionpert) setup_attentionpert ;;
        samsvae) setup_samsvae ;;
        ping-state)    setup_ping_state ;;
        *) echo "unknown environment: $env (one of: $ALL)"; exit 1 ;;
    esac
done

echo ""
echo "Done. Inputs the baselines need that no script downloads (see docs/REPRODUCIBILITY.md):"
echo "  - scFoundation weights:  external/scFoundation/model/models/models.ckpt"
echo "  - Scouter embeddings:    data/scouter_embd/GenePT_gene_embedding_ada_text.pickle"
echo "  - AttentionPert gene2vec: data/attnpert_gene2vec/gene2vec_dim_200_iter_9_w2v.txt"
