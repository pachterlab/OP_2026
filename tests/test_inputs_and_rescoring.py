"""Tests for the input loaders of ping-fit, the cell weights of the program fit, the ping-annotate command and the
re-scoring of a result directory against the shared ground truth (benchmarks/helpers/rescore_against_canonical.py).

Synthetic data only; everything is written under pytest's tmp_path.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ping.fit.programs import (
    column_weighted_sums,
    mean_std_from_sums,
    program_fit_cell_weights,
    read_h5ad,
    read_table,
    weighted_fit_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fit_args(**overrides) -> argparse.Namespace:
    """The ping-fit arguments the loaders read, at their command-line defaults."""
    base = dict(
        condition_col="condition", batch_col=None, program_cols=None, normalization="none",
        input_layer="X", n_programs=0, obsm_key=None, program_names="", all_genes=False,
        write_program_scores=False, program_scores_output=None, force_refit_programs=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


# ---------------------------------------------------------------------------
# ping.fit.programs.read_table
# ---------------------------------------------------------------------------

class TestReadTable:
    @staticmethod
    def _frame() -> pd.DataFrame:
        return pd.DataFrame({
            "condition": ["ctrl", "ctrl", "drug", "drug"],
            "batch": ["b1", "b2", "b1", "b2"],
            "n_umi": [1000, 1200, 900, 1100],
            "P1": [0.1, 0.2, 0.3, 0.4],
            "P2": [1.0, 0.0, -1.0, 2.0],
            "note": ["a", "b", "c", "d"],
        })

    def test_named_columns_are_the_programs(self, tmp_path):
        path = tmp_path / "cells.csv"
        self._frame().to_csv(path, index=False)
        data, programs, meta = read_table(path, _fit_args(batch_col="batch", program_cols="P1,P2"), tmp_path)
        assert programs == ["P1", "P2"]
        assert list(data.columns) == ["condition", "batch", "P1", "P2"]  # n_umi and note are left out
        assert meta == {"input_kind": "table", "score_source": "columns"}
        np.testing.assert_allclose(data["P2"].to_numpy(), [1.0, 0.0, -1.0, 2.0])

    def test_program_columns_are_never_inferred(self, tmp_path):
        """Without --program-cols a table is refused: numeric metadata (n_umi here) must not become a program."""
        path = tmp_path / "cells.csv"
        self._frame().to_csv(path, index=False)
        with pytest.raises(ValueError, match="--program-cols is required"):
            read_table(path, _fit_args(), tmp_path)
        # an integer column is a program only when named as one
        _, programs, _ = read_table(path, _fit_args(program_cols="n_umi,P1"), tmp_path)
        assert programs == ["n_umi", "P1"]

    def test_tsv(self, tmp_path):
        path = tmp_path / "cells.tsv"
        self._frame().to_csv(path, index=False, sep="\t")
        data, programs, _ = read_table(path, _fit_args(program_cols="P2"), tmp_path)
        assert programs == ["P2"]
        assert list(data.columns) == ["condition", "P2"]

    def test_errors(self, tmp_path):
        path = tmp_path / "cells.csv"
        self._frame().to_csv(path, index=False)
        with pytest.raises(ValueError, match="condition column"):
            read_table(path, _fit_args(condition_col="sample", program_cols="P1"), tmp_path)
        with pytest.raises(ValueError, match="batch column"):
            read_table(path, _fit_args(batch_col="plate", program_cols="P1"), tmp_path)
        with pytest.raises(ValueError, match="program columns not found"):
            read_table(path, _fit_args(program_cols="P1,P9"), tmp_path)
        with pytest.raises(ValueError, match="not numeric"):
            read_table(path, _fit_args(program_cols="P1,note"), tmp_path)


# ---------------------------------------------------------------------------
# ping.fit.programs.read_h5ad
# ---------------------------------------------------------------------------

class TestReadH5ad:
    @staticmethod
    def _write(path: Path, n_features: int = 4, sparse: bool = False, with_obsm: bool = False):
        import anndata as ad
        import scipy.sparse as sp

        rng = np.random.default_rng(0)
        x = rng.poisson(2.0, size=(6, n_features)).astype(np.float32)
        obs = pd.DataFrame({"condition": ["ctrl"] * 3 + ["drug"] * 3, "batch": ["b1", "b2"] * 3,
                            "score_a": np.arange(6, dtype=float)}, index=[f"cell{i}" for i in range(6)])
        adata = ad.AnnData(X=sp.csr_matrix(x) if sparse else x, obs=obs,
                           var=pd.DataFrame(index=[f"g{j}" for j in range(n_features)]))
        adata.layers["counts"] = x * 2
        if with_obsm:
            adata.obsm["X_prog"] = rng.normal(size=(6, 3))
            adata.uns["X_prog_names"] = ["A", "B", "C"]
        adata.write_h5ad(path)
        return x

    def test_matrix_features_are_the_programs(self, tmp_path):
        path = tmp_path / "cells.h5ad"
        x = self._write(path, sparse=True)
        data, programs, meta = read_table(path, _fit_args(batch_col="batch"), tmp_path)  # dispatches on suffix
        assert programs == ["g0", "g1", "g2", "g3"]
        assert list(data.columns) == ["condition", "batch", *programs]
        np.testing.assert_allclose(data[programs].to_numpy(), x)
        assert meta["score_source"] == "h5ad_matrix" and meta["input_kind"] == "h5ad"

    def test_layer_and_feature_subset(self, tmp_path):
        path = tmp_path / "cells.h5ad"
        x = self._write(path)
        data, programs, _ = read_h5ad(path, _fit_args(input_layer="counts", program_cols="g2,g0"), tmp_path)
        assert programs == ["g2", "g0"]
        np.testing.assert_allclose(data[programs].to_numpy(), 2 * x[:, [2, 0]])

    def test_logcp10k_normalization_is_applied(self, tmp_path):
        path = tmp_path / "cells.h5ad"
        x = self._write(path).astype(float)
        data, programs, _ = read_h5ad(path, _fit_args(normalization="logcp10k"), tmp_path)
        want = np.log1p(x / x.sum(axis=1, keepdims=True) * 1e4)
        np.testing.assert_allclose(data[programs].to_numpy(), want, rtol=1e-6)

    def test_obs_columns_as_programs(self, tmp_path):
        path = tmp_path / "cells.h5ad"
        self._write(path)
        data, programs, meta = read_h5ad(path, _fit_args(program_cols="score_a"), tmp_path)
        assert programs == ["score_a"] and meta["score_source"] == "obs_columns"
        np.testing.assert_allclose(data["score_a"].to_numpy(), np.arange(6))

    def test_obsm_scores_take_names_from_uns_or_argument(self, tmp_path):
        path = tmp_path / "cells.h5ad"
        self._write(path, with_obsm=True)
        _, programs, meta = read_h5ad(path, _fit_args(obsm_key="X_prog"), tmp_path)
        assert programs == ["A", "B", "C"] and meta["score_source"] == "obsm"
        _, programs, _ = read_h5ad(path, _fit_args(obsm_key="X_prog", program_names="x,y,z"), tmp_path)
        assert programs == ["x", "y", "z"]
        with pytest.raises(ValueError, match="length does not match"):
            read_h5ad(path, _fit_args(obsm_key="X_prog", program_names="x,y"), tmp_path)
        with pytest.raises(ValueError, match="obsm key"):
            read_h5ad(path, _fit_args(obsm_key="missing"), tmp_path)

    def test_refuses_a_wide_matrix_without_programs(self, tmp_path):
        path = tmp_path / "wide.h5ad"
        self._write(path, n_features=501)
        with pytest.raises(ValueError, match="more than 500 features"):
            read_h5ad(path, _fit_args(), tmp_path)

    def test_errors(self, tmp_path):
        path = tmp_path / "cells.h5ad"
        self._write(path)
        with pytest.raises(ValueError, match="condition column"):
            read_h5ad(path, _fit_args(condition_col="sample"), tmp_path)
        with pytest.raises(ValueError, match="input layer"):
            read_h5ad(path, _fit_args(input_layer="spliced"), tmp_path)
        with pytest.raises(ValueError, match="not found in adata.obs or adata.var_names"):
            read_h5ad(path, _fit_args(program_cols="g0,nope"), tmp_path)

    def test_program_scores_are_written_once(self, tmp_path):
        import anndata as ad

        path = tmp_path / "cells.h5ad"
        x = self._write(path)
        out = tmp_path / "scores.h5ad"
        args = _fit_args(write_program_scores=True, program_scores_output=str(out))
        _, programs, meta = read_h5ad(path, args, tmp_path)
        written = ad.read_h5ad(out)
        assert list(written.var_names) == programs and meta["program_scores_output"] == str(out)
        np.testing.assert_allclose(np.asarray(written.X), x)
        assert list(written.obs["condition"]) == ["ctrl"] * 3 + ["drug"] * 3
        with pytest.raises(SystemExit):  # an existing basis is never overwritten silently
            read_h5ad(path, args, tmp_path)
        read_h5ad(path, _fit_args(write_program_scores=True, program_scores_output=str(out),
                                  force_refit_programs=True), tmp_path)


# ---------------------------------------------------------------------------
# Cell weights of the program fit
# ---------------------------------------------------------------------------

class TestProgramFitCellWeights:
    @staticmethod
    def _obs() -> pd.DataFrame:
        return pd.DataFrame({"cell_type": ["T"] * 400 + ["B"] * 100 + ["NK"] * 25})

    def test_gene_detection_minimum_is_the_median_group_size(self):
        from ping.fit import program_gene_min_cells

        obs = self._obs()
        assert program_gene_min_cells(obs, "cell_type") == 100  # groups of 400, 100, 25
        obs["condition"] = np.tile(["a", "b", "c"], 175)        # 9 joint groups: T 134/133/133, B 34/33/33, NK 9/8/8
        assert program_gene_min_cells(obs, "condition,cell_type") == 33
        assert program_gene_min_cells(obs, None) == 1
        with pytest.raises(ValueError, match="not found"):
            program_gene_min_cells(obs, "missing")

    def test_each_category_weighs_as_root_cell_count(self):
        obs = self._obs()
        weight = program_fit_cell_weights(obs, "cell_type")
        assert len(weight) == len(obs) and weight.mean() == pytest.approx(1.0)
        totals = {k: float(weight[(obs["cell_type"] == k).to_numpy()].sum()) for k in ("T", "B", "NK")}
        # sqrt(400) : sqrt(100) : sqrt(25) = 20 : 10 : 5
        assert totals["T"] / totals["NK"] == pytest.approx(4.0) and totals["B"] / totals["NK"] == pytest.approx(2.0)

    def test_two_columns_balance_their_joint_groups(self):
        obs = pd.DataFrame({"condition": ["ctrl"] * 16 + ["drug"] * 9, "cell_type": ["T"] * 12 + ["B"] * 4 + ["T"] * 9})
        weight = program_fit_cell_weights(obs, "condition, cell_type")  # groups of 12, 4 and 9 cells
        assert weight.mean() == pytest.approx(1.0)
        np.testing.assert_allclose(weight[[0, 12, 16]] * np.sqrt([12, 4, 9]), weight[0] * np.sqrt(12))
        # a column with one category adds nothing
        obs["line"] = "K562"
        np.testing.assert_allclose(program_fit_cell_weights(obs, "condition,line"),
                                   program_fit_cell_weights(obs, "condition"))

    def test_without_columns_every_cell_weighs_the_same(self):
        assert program_fit_cell_weights(self._obs(), None) is None
        assert program_fit_cell_weights(self._obs(), "") is None

    def test_missing_balance_column(self):
        with pytest.raises(ValueError, match="balance column"):
            program_fit_cell_weights(self._obs(), "cell_type,lineage")

    def test_weighted_fit_matrix_equals_repeating_each_cell(self):
        import scipy.sparse as sp

        rng = np.random.default_rng(0)
        matrix = rng.gamma(2.0, size=(30, 8))
        gene_weight = np.array([1.0, 0.5, 0.0, 2.0, 1.0, 0.0, 0.3, 1.0])
        repeats = rng.integers(1, 4, size=30)
        Z_rep, genes_rep, center_rep, scale_rep = weighted_fit_matrix(np.repeat(matrix, repeats, axis=0), gene_weight)
        Z, genes, center, scale = weighted_fit_matrix(matrix, gene_weight, cell_weight=repeats)
        np.testing.assert_array_equal(genes, genes_rep)
        np.testing.assert_allclose(center, center_rep)
        np.testing.assert_allclose(scale, scale_rep)
        np.testing.assert_allclose(Z.T @ Z, Z_rep.T @ Z_rep)  # same weighted squared error for any loadings
        Z_sparse, _, _, _ = weighted_fit_matrix(sp.csr_matrix(matrix), gene_weight, cell_weight=repeats)
        np.testing.assert_allclose(Z_sparse, Z)
        assert matrix.min() > 0  # the input is not modified in place

    def test_weighted_sums_accumulate_over_chunks(self):
        import scipy.sparse as sp

        rng = np.random.default_rng(1)
        matrix = sp.random(40, 6, density=0.4, random_state=1, format="csr")
        weight = rng.uniform(0.5, 2.0, size=40)
        whole = column_weighted_sums(matrix, weight)
        parts = [column_weighted_sums(matrix[s:s + 15], weight[s:s + 15]) for s in range(0, 40, 15)]
        for i in range(3):
            np.testing.assert_allclose(sum(p[i] for p in parts), whole[i])
        mean, std = mean_std_from_sums(*column_weighted_sums(matrix))
        np.testing.assert_allclose(mean, matrix.toarray().mean(axis=0))
        np.testing.assert_allclose(std, matrix.toarray().std(axis=0))


# ---------------------------------------------------------------------------
# ping-annotate
# ---------------------------------------------------------------------------

class TestAnnotateMain:
    @staticmethod
    def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
        genes = [f"g{j}" for j in range(80)]
        loadings = pd.DataFrame(0.01, index=["P01", "P02", "P03"], columns=genes)
        loadings.loc["P01", genes[:12]] = 5.0     # P01 is the "SET_A" program
        loadings.loc["P02", genes[40:52]] = 5.0   # P02 is the "SET_B" program
        loadings_path = tmp_path / "gene_program_loadings.csv"
        loadings.to_csv(loadings_path)
        first = tmp_path / "first.gmt"
        first.write_text("SET_A\tna\t" + "\t".join(genes[:12]) + "\n"
                         "SET_TINY\tna\t" + "\t".join(genes[:3]) + "\n")   # below --min-size, never tested
        second = tmp_path / "second.gmt"
        second.write_text("SET_B\tna\t" + "\t".join(genes[40:52]) + "\n"
                          "SET_A_COPY\tna\t" + "\t".join(genes[:12]) + "\n")
        return loadings_path, first, second

    def test_labels_and_outputs(self, tmp_path, capsys):
        from ping.annotate import main

        loadings_path, first, second = self._inputs(tmp_path)
        out = tmp_path / "annotation"
        main(["--loadings", str(loadings_path), "--gmt", f"first={first}", "--gmt", f"second={second}",
              "--ranking", "loading", "--n-top", "12", "--output-dir", str(out)])
        capsys.readouterr()

        annotations = pd.read_csv(out / "program_annotations_loading.csv", keep_default_na=False).set_index("program")
        assert annotations.loc["P01", "first_term"] == "SET_A"
        assert annotations.loc["P01", "label"] == "SET_A"          # the first collection with a hit gives the label
        assert annotations.loc["P01", "second_term"] == "SET_A_COPY"
        assert annotations.loc["P02", "first_term"] == "" and annotations.loc["P02", "label"] == "SET_B"
        assert annotations.loc["P03", "label"] == ""

        enrichment = pd.read_csv(out / "program_enrichment_loading.csv")
        assert "SET_TINY" not in set(enrichment.astype(str).to_numpy().ravel())

        summary = json.loads((out / "summary_loading.json").read_text())
        assert summary["n_programs"] == 3 and summary["n_background_genes"] == 80
        assert summary["n_programs_annotated"] == 2
        assert summary["n_programs_with_first_hit"] == 1 and summary["n_programs_with_second_hit"] == 2

    def test_rejects_a_gmt_argument_without_a_name(self, tmp_path):
        from ping.annotate import main

        loadings_path, first, _ = self._inputs(tmp_path)
        with pytest.raises(ValueError, match="NAME=PATH"):
            main(["--loadings", str(loadings_path), "--gmt", str(first), "--output-dir", str(tmp_path / "o")])


# ---------------------------------------------------------------------------
# benchmarks/helpers/rescore_against_canonical.py
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rescore_main():
    path = REPO_ROOT / "benchmarks" / "helpers" / "rescore_against_canonical.py"
    spec = importlib.util.spec_from_file_location("rescore_against_canonical_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


class TestRescoreAgainstCanonical:
    PROGRAMS = ["P1", "P2", "P3"]

    def _result_dir(self, tmp_path: Path) -> tuple[Path, Path, np.ndarray, np.ndarray]:
        """A result directory and a canonical observed response keyed differently (other condition ids, other
        row and column order)."""
        rng = np.random.default_rng(0)
        d = tmp_path / "result"
        d.mkdir()
        conditions = pd.DataFrame({
            "condition_id": ["holdout:A__single", "holdout:B__single", "holdout:A__pair:s9"],
            "prediction_role": ["single", "single", "pair"],
            "combo_key": ["A", "B", "A|C"],
        })
        conditions.to_csv(d / "prediction_conditions.csv", index=False)
        truth_raw = rng.normal(size=(3, 3))
        pred = truth_raw + 0.1 * rng.normal(size=(3, 3))  # a good prediction
        pd.DataFrame(pred, index=conditions["condition_id"], columns=self.PROGRAMS).to_csv(
            d / "predicted_response.csv")
        # the run's own (stale) observed response and summary
        pd.DataFrame(np.zeros((3, 3)), index=conditions["condition_id"], columns=self.PROGRAMS).to_csv(
            d / "observed_response.csv")
        pd.DataFrame([{"model": "ping", "mean_cosine": -1.0}]).to_csv(d / "prediction_metrics_summary.csv", index=False)
        (d / "summary.json").write_text(json.dumps({"method": "test"}) + "\n")

        canonical = tmp_path / "canonical.csv"
        canon_ids = ["c_pair", "c_B", "c_A", "c_unused"]
        canon = np.vstack([truth_raw[2], truth_raw[1], truth_raw[0], np.full(3, 99.0)])
        pd.DataFrame(canon[:, ::-1], index=canon_ids, columns=self.PROGRAMS[::-1]).to_csv(canonical)  # column order differs
        pd.DataFrame({"condition_id": canon_ids, "prediction_role": ["pair", "single", "single", "single"],
                      "combo_key": ["A|C", "B", "A", "Z"]}).to_csv(str(canonical) + ".conditions.csv", index=False)
        return d, canonical, truth_raw, pred

    @staticmethod
    def _run(main, monkeypatch, capsys, *argv: str) -> str:
        monkeypatch.setattr(sys, "argv", ["rescore_against_canonical.py", *argv])
        main()
        return capsys.readouterr().out

    def test_matches_rows_by_key(self, tmp_path, rescore_main, monkeypatch, capsys):
        d, canonical, truth_raw, pred = self._result_dir(tmp_path)
        self._run(rescore_main, monkeypatch, capsys, "--result-dir", str(d), "--canonical-observed", str(canonical))

        ids = ["holdout:A__single", "holdout:B__single", "holdout:A__pair:s9"]
        observed = pd.read_csv(d / "observed_response.csv", index_col=0)
        assert list(observed.index) == ids and list(observed.columns) == self.PROGRAMS
        np.testing.assert_allclose(observed.to_numpy(), truth_raw)  # matched by (role, combo_key), not by id or order
        np.testing.assert_allclose(pd.read_csv(d / "predicted_response.csv", index_col=0).to_numpy(), pred)
        residual = pd.read_csv(d / "prediction_residual_response.csv", index_col=0).to_numpy()
        np.testing.assert_allclose(residual, truth_raw - pred)

        summary = json.loads((d / "summary.json").read_text())
        assert summary["method"] == "test"  # prior keys are kept
        assert summary["canonical_observed"] == str(canonical)
        table = pd.read_csv(d / "prediction_metrics_summary.csv")
        assert list(table["model"]) == ["ping"] and table.loc[0, "mean_cosine"] > 0.9
        by_condition = pd.read_csv(d / "prediction_metrics_by_condition.csv")
        assert list(by_condition["condition_id"]) == ids

    def test_unmatched_row_raises(self, tmp_path, rescore_main, monkeypatch, capsys):
        d, canonical, _, _ = self._result_dir(tmp_path)
        keys = pd.read_csv(str(canonical) + ".conditions.csv")
        keys[keys["combo_key"] != "B"].to_csv(str(canonical) + ".conditions.csv", index=False)
        with pytest.raises(ValueError, match="no canonical row"):
            self._run(rescore_main, monkeypatch, capsys, "--result-dir", str(d), "--canonical-observed", str(canonical))

    def test_grouped_summary_keeps_its_groups(self, tmp_path, rescore_main, monkeypatch, capsys):
        d, canonical, _, _ = self._result_dir(tmp_path)
        conditions = pd.read_csv(d / "prediction_conditions.csv")
        conditions["drug_seen_count"] = [np.nan, np.nan, 1]
        conditions.to_csv(d / "prediction_conditions.csv", index=False)
        pd.DataFrame({"group": ["overall", "single", "pair_seen1", "pair_seen0"]}).to_csv(
            d / "prediction_metrics_summary.csv", index=False)
        self._run(rescore_main, monkeypatch, capsys, "--result-dir", str(d), "--canonical-observed", str(canonical))
        table = pd.read_csv(d / "prediction_metrics_summary.csv")
        assert list(table["group"]) == ["overall", "single", "pair_seen1"]  # no pair_seen0 condition: row dropped
        assert "model" not in table.columns
        assert list(table["n_conditions"]) == [3, 2, 1]
