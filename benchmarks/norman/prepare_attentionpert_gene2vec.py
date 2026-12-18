#!/usr/bin/env python3
"""Build AttentionPert's required gene2vec.npy for a given PertData gene panel.

AttentionPert's model (attnpert/model.py, ablation_strings["g2v"] == "Y" by
default, not exposed as a CLI flag in the upstream repo) hard-requires a
``gene2vec.npy`` array with one 200-d row per gene in ``pert_data.gene_names``
order -- see the upstream repo's own ``gene2vec_example.py``, which this
script mirrors (same lookup/fallback logic) but points at our own PertData
root/dataset instead of assuming a fresh ``./data`` layout, and seeds the
random fallback for reproducibility (the upstream script does not).

Source embeddings: the public Gene2vec project's pretrained
``gene2vec_dim_200_iter_9_w2v.txt`` (Du et al. 2019,
https://github.com/jingcheng-du/Gene2vec, pre_trained_emb/), a plain
word2vec-format text file mapping gene symbol -> 200-d vector from human GEO
co-expression data. Genes in our panel absent from that vocabulary (not an
AttentionPert-specific problem -- gene2vec covers ~24.4k human symbols, our
Norman panel has 33,694) get a random draw from N(mean, cov) fit across every
matched gene's vector, matching the upstream fallback exactly.

Usage:
  python benchmarks/norman/prepare_attentionpert_gene2vec.py \\
      --attentionpert-repo external/AttentionPert \\
      --adata-root data/geo_norman_gears --dataset-name norman \\
      --gene2vec-txt data/attnpert_gene2vec/gene2vec_dim_200_iter_9_w2v.txt \\
      --seed 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attentionpert-repo", required=True, help="Path to a cloned BaiDing1234/AttentionPert checkout.")
    p.add_argument("--adata-root", default="data/geo_norman_gears", help="PertData root (parent of --dataset-name).")
    p.add_argument("--dataset-name", default="norman")
    p.add_argument("--gene2vec-txt", required=True, help="Path to gene2vec_dim_200_iter_9_w2v.txt")
    p.add_argument("--output", default=None, help="Defaults to <adata-root>/<dataset-name>/gene2vec.npy")
    p.add_argument("--seed", type=int, default=0, help="Seeds the random fallback for genes absent from gene2vec.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(args.attentionpert_repo).resolve()))
    from attnpert import PertData  # noqa: E402  (needs sys.path insert above)

    adata_root = Path(args.adata_root)
    output_path = Path(args.output) if args.output else adata_root / args.dataset_name / "gene2vec.npy"

    print(f"Loading PertData({adata_root}) / {args.dataset_name} to get the canonical gene order ...")
    pert_data = PertData(str(adata_root))
    pert_data.load(data_path=str(adata_root / args.dataset_name))
    # pert_data.gene_names is None until get_dataloader() populates it
    # (attnpert/pertdata.py) -- any valid split works here, since gene order
    # doesn't depend on which split is active; reuses whatever cache exists
    # for seed 1 (harmless, not the split this array will actually be used
    # under later -- gene2vec.npy is seed-independent).
    pert_data.prepare_split(split="simulation", seed=1, train_gene_set_size=0.75)
    pert_data.get_dataloader(batch_size=32, test_batch_size=32)
    gene_symbols = list(pert_data.gene_names)
    print(f"  {len(gene_symbols)} genes (of which {len(pert_data.real_gene_names)} are real/measured)")

    print(f"Parsing {args.gene2vec_txt} ...")
    gene2vec: dict[str, np.ndarray] = {}
    with open(args.gene2vec_txt) as handle:
        lines = handle.readlines()
    # First line is a word2vec-format header ("<n_vectors> <dim>"), not data.
    for line in lines[1:]:
        parts = line.rstrip("\n").split(" ")
        # Trailing empty token from a line ending in a space (upstream file
        # format), matching the upstream gene2vec_example.py's own [1:-1] slice.
        vec = np.array([float(x) for x in parts[1:-1]], dtype=float)
        gene2vec[parts[0]] = vec
    all_vecs = np.array(list(gene2vec.values()))
    mean_vec = all_vecs.mean(axis=0)
    cov_vec = np.cov(all_vecs.T)
    print(f"  {len(gene2vec)} gene2vec symbols, dim={all_vecs.shape[1]}")

    rng = np.random.default_rng(args.seed)
    out = np.zeros((len(gene_symbols), all_vecs.shape[1]), dtype=float)
    n_missing = 0
    missing_examples: list[str] = []
    for i, symbol in enumerate(gene_symbols):
        vec = gene2vec.get(symbol)
        if vec is None:
            out[i] = rng.multivariate_normal(mean_vec, cov_vec)
            n_missing += 1
            if len(missing_examples) < 10:
                missing_examples.append(symbol)
        else:
            out[i] = vec

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, out)
    print(f"Saved {out.shape} -> {output_path}")
    print(f"  {n_missing}/{len(gene_symbols)} genes ({100 * n_missing / len(gene_symbols):.1f}%) "
          f"had no gene2vec entry and got a random N(mean, cov) draw (seed={args.seed}); "
          f"examples: {missing_examples}")


if __name__ == "__main__":
    main()
