"""The shared benchmark helpers: scenario summaries and GEARS-style expression metrics."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ping.predict import metrics_frame, summarize_metric_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "helpers"))
import gears_style_metrics as gsm  # noqa: E402
import scenario_summaries as ss  # noqa: E402


@pytest.fixture()
def scored():
    rng = np.random.default_rng(0)
    observed = rng.normal(size=(8, 5))
    predicted = observed + 0.3 * rng.normal(size=(8, 5))
    meta = pd.DataFrame(dict(
        condition_id=[f"c{i}" for i in range(8)],
        prediction_role=["single"] * 3 + ["pair"] * 5,
        drug_seen_count=[np.nan] * 3 + [1, 1, 1, 0, 0]))
    metrics = metrics_frame(list(meta["condition_id"]), observed, predicted, meta)
    return metrics, observed, predicted, meta


def test_summary_rows_match_direct_calls(scored):
    metrics, observed, predicted, meta = scored
    rows = ss.summary_rows("m", metrics, observed, predicted, ss.role_groups(meta))
    assert [r["group"] for r in rows] == ["overall", "pair", "single"]
    assert all(r["model"] == "m" for r in rows)
    idx = np.arange(3, 8)
    direct = summarize_metric_table(metrics.iloc[idx], observed[idx], predicted[idx])
    pair = {k: v for k, v in rows[1].items() if k not in ("model", "group")}
    assert pair == pytest.approx(direct, nan_ok=True)
    assert rows[0]["n_conditions"] == 8


def test_summary_rows_options(scored):
    metrics, observed, predicted, meta = scored
    rows = ss.summary_rows(None, metrics, observed, predicted, {"empty": np.array([], dtype=int)}, overall=False)
    assert rows == []
    rows = ss.summary_rows(None, metrics, observed, predicted)
    assert "model" not in rows[0] and rows[0]["group"] == "overall"


def test_scenario_and_seen_count_groups(scored):
    *_, meta = scored
    groups = ss.new_drug_scenario_groups(meta)
    assert {k: v.tolist() for k, v in groups.items()} == {
        "single": [0, 1, 2], "pair_seen1": [3, 4, 5], "pair_seen0": [6, 7]}
    seen = ss.seen_count_groups(meta)
    assert seen["drug_seen1"].tolist() == [3, 4, 5] and seen["drug_seen0"].tolist() == [6, 7]


def test_gears_condition_metrics_and_summary():
    rng = np.random.default_rng(1)
    control = rng.normal(size=30)
    observed = control + rng.normal(size=30)
    predicted = observed + 0.1 * rng.normal(size=30)
    rows = []
    for name, split, sub, n in (("A+ctrl", "test", "unseen_single", 1), ("A+B", "test", "combo_seen2", 2),
                                ("C+ctrl", "val", "val_single", 1)):
        rows.append(gsm.gears_condition_metrics(
            model="m", target="raw", condition=name, split=split, subgroup=sub, n_perturbed_genes=n,
            predicted_mean=predicted, observed_mean=observed, control_mean=control, de_indices={"de": [0, 1, 2, 3]}))
    row = rows[0]
    assert row["mse"] == pytest.approx(np.mean((predicted - observed) ** 2))
    assert row["pearson"] == pytest.approx(np.corrcoef(predicted, observed)[0, 1])
    assert row["pearson_delta_top20_de"] == pytest.approx(
        np.corrcoef((predicted - control)[:4], (observed - control)[:4])[0, 1])
    summary = gsm.summarize_gears_metrics(pd.DataFrame(rows))
    assert set(summary["stratum"]) == {"all_eval", "test", "val", "test_single", "test_pair", "unseen_single",
                                       "combo_seen2"}
    assert summary.set_index("stratum").loc["test", "n_conditions"] == 2


def test_constant_vector_pearson_is_zero():
    row = gsm.gears_condition_metrics(
        model="m", target="raw", condition="A+ctrl", split="test", subgroup="", n_perturbed_genes=1,
        predicted_mean=np.ones(5), observed_mean=np.arange(5.0), control_mean=np.zeros(5), de_indices={})
    assert row["pearson"] == 0.0


def test_de_indices_by_condition():
    obs = pd.DataFrame(dict(condition=["ctrl", "A+ctrl", "A+B"], condition_name=["K_ctrl", "K_A+ctrl", "K_A+B"]))
    var = pd.DataFrame(index=[f"g{i}" for i in range(30)])
    ranked = [f"g{i}" for i in range(29, -1, -1)]
    adata = SimpleNamespace(obs=obs, var=var, uns={
        "rank_genes_groups_cov_all": {"K_A+ctrl": ranked, "K_A+B": ranked},
        "top_non_zero_de_20": {"K_A+ctrl": ["g1", "g2", "missing"]}})
    out = gsm.de_indices_by_condition(adata, ["ctrl", "A+ctrl", "A+B", "unknown"])
    assert set(out) == {"A+ctrl", "A+B"}
    assert out["A+ctrl"]["de"] == list(range(29, 9, -1))
    assert out["A+ctrl"]["de_non_zero"] == [1, 2]
    assert "de_non_zero" not in out["A+B"]


# benchmarks/interpretation/response_covariation.py
def _response_covariation():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "interpretation"))
    import response_covariation
    return response_covariation


def test_matrix_similarity_detects_shared_structure_and_not_unrelated_structure():
    rc = _response_covariation()
    rng = np.random.default_rng(0)
    loadings = rng.normal(size=(12, 3))
    shared = rc.unit_diagonal(loadings @ loadings.T + np.eye(12))
    noisy = rc.unit_diagonal(loadings @ loadings.T + 0.3 * np.cov(rng.normal(size=(12, 40))) + np.eye(12))
    other = rng.normal(size=(12, 3))
    unrelated = rc.unit_diagonal(other @ other.T + np.eye(12))
    similarity, p_value = rc.matrix_similarity(shared, noisy, np.random.default_rng(1), n_permutations=500)
    assert similarity > 0.9 and p_value < 0.01
    _, p_unrelated = rc.matrix_similarity(shared, unrelated, np.random.default_rng(1), n_permutations=500)
    assert p_unrelated > 0.05


def test_without_leading_removes_the_largest_eigen_directions():
    rc = _response_covariation()
    rng = np.random.default_rng(2)
    x = rng.normal(size=(30, 6))
    matrix = x.T @ x
    values, vectors = rc.eigen(matrix)
    reduced = rc.without_leading(matrix, 2)
    assert np.allclose(reduced @ vectors[:, :2], 0, atol=1e-8)
    assert np.allclose(np.sort(np.linalg.eigvalsh(reduced))[::-1][:4], values[2:], atol=1e-8)
