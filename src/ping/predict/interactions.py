"""Drug-pair response tables shared by the interaction and new-drug prediction modes."""

from __future__ import annotations


import numpy as np
import pandas as pd

from .conditions import aggregate_single_drug_responses


def build_pair_interaction_dataset(
    responses: pd.DataFrame,
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    single_responses, single_details = aggregate_single_drug_responses(responses, metadata)
    pairs = metadata.loc[metadata["panel_role"] == "pair"].copy()
    rows = []
    observed_rows = []
    additive_rows = []
    for sample_id, row in pairs.iterrows():
        drug_a = str(row["drug_a"])
        drug_b = str(row["drug_b"])
        if sample_id not in responses.index or drug_a not in single_responses.index or drug_b not in single_responses.index:
            continue
        observed = responses.loc[sample_id].to_numpy(dtype=float)
        additive = (
            single_responses.loc[drug_a].to_numpy(dtype=float)
            + single_responses.loc[drug_b].to_numpy(dtype=float)
        )
        observed_rows.append(observed)
        additive_rows.append(additive)
        rows.append(
            {
                "condition_id": str(sample_id),
                "drug_a": drug_a,
                "drug_b": drug_b,
                "category_a": str(row["drug_category_a"]),
                "category_b": str(row["drug_category_b"]),
                "category_pair": "|".join(sorted([str(row["drug_category_a"]), str(row["drug_category_b"])])),
                "combo_key": "|".join(sorted([drug_a, drug_b])),
            }
        )

    if not rows:
        raise ValueError("No pair samples with matching single-drug responses were found")
    pair_table = pd.DataFrame(rows)
    observed = np.vstack(observed_rows)
    additive = np.vstack(additive_rows)
    interaction = observed - additive
    return pair_table, single_details, observed, additive, interaction


def pair_design_matrix(pair_table: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    drugs = sorted(set(pair_table["drug_a"].astype(str)) | set(pair_table["drug_b"].astype(str)))
    drug_to_idx = {drug: idx for idx, drug in enumerate(drugs)}
    design = np.zeros((len(pair_table), len(drugs)), dtype=float)
    for row_idx, row in pair_table.iterrows():
        design[row_idx, drug_to_idx[str(row["drug_a"])]] += 1.0
        design[row_idx, drug_to_idx[str(row["drug_b"])]] += 1.0
    return design, drugs


def build_observed_pair_responses(
    responses: pd.DataFrame,
    metadata: pd.DataFrame,
    single_responses: pd.DataFrame,
    descriptors: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    pairs = metadata.loc[metadata["panel_role"] == "pair"].copy()
    rows = []
    observed_rows = []
    additive_rows = []
    for sample_id, row in pairs.iterrows():
        drug_a = str(row["drug_a"])
        drug_b = str(row["drug_b"])
        if (
            sample_id not in responses.index
            or drug_a not in single_responses.index
            or drug_b not in single_responses.index
            or drug_a not in descriptors.index
            or drug_b not in descriptors.index
        ):
            continue
        observed = responses.loc[sample_id].to_numpy(dtype=float)
        additive = (
            single_responses.loc[drug_a].to_numpy(dtype=float)
            + single_responses.loc[drug_b].to_numpy(dtype=float)
        )
        rows.append(
            {
                "source_condition_id": str(sample_id),
                "drug_a": drug_a,
                "drug_b": drug_b,
                "category_a": str(row["drug_category_a"]),
                "category_b": str(row["drug_category_b"]),
                "category_pair": "|".join(sorted([str(row["drug_category_a"]), str(row["drug_category_b"])])),
                "combo_key": "|".join(sorted([drug_a, drug_b])),
            }
        )
        observed_rows.append(observed)
        additive_rows.append(additive)

    pair_table = pd.DataFrame(rows)
    n_programs = responses.shape[1]
    if pair_table.empty:
        empty = np.empty((0, n_programs), dtype=float)
        return pair_table, empty, empty, empty
    observed = np.vstack(observed_rows)
    additive = np.vstack(additive_rows)
    return pair_table, observed, additive, observed - additive


def nearest_training_name(query_names: list[str], train_names: list[str], kernel_test: np.ndarray) -> pd.DataFrame:
    rows = []
    for row_idx, query_name in enumerate(query_names):
        if kernel_test.shape[1] == 0:
            rows.append(
                {
                    "query": query_name,
                    "nearest_training_item": "",
                    "nearest_training_similarity": float("nan"),
                }
            )
            continue
        best_idx = int(np.argmax(kernel_test[row_idx]))
        rows.append(
            {
                "query": query_name,
                "nearest_training_item": train_names[best_idx],
                "nearest_training_similarity": float(kernel_test[row_idx, best_idx]),
            }
        )
    return pd.DataFrame(rows)
