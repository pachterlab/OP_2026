import numpy as np
import pandas as pd
import pytest

from ping.interpretability import (
    bh_fdr,
    hypergeometric_enrichment,
    interaction_coefficients,
    on_target_alignment,
    partner_profile,
    read_gmt,
    target_loading_profile,
)


def test_read_gmt(tmp_path):
    path = tmp_path / "sets.gmt"
    path.write_text("SET_A\turl\tG1\tG2\nSET_B\turl\tG3\n")
    assert read_gmt(path) == {"SET_A": {"G1", "G2"}, "SET_B": {"G3"}}


def test_bh_fdr_matches_hand_computation():
    q = bh_fdr(np.array([0.01, 0.04, 0.03, 0.2]))
    # sorted p = 0.01, 0.03, 0.04, 0.2 -> p*n/rank = 0.04, 0.06, 0.0533, 0.2 -> running min from the right
    np.testing.assert_allclose(q, [0.04, 0.16 / 3, 0.16 / 3, 0.2])


class TestHypergeometricEnrichment:
    def setup_method(self):
        rng = np.random.default_rng(0)
        self.background = [f"G{i}" for i in range(2000)]
        self.planted = set(self.background[:40])
        self.gene_sets = {"PLANTED": self.planted}
        for k in range(50):
            self.gene_sets[f"RANDOM_{k}"] = set(rng.choice(self.background, size=40, replace=False))

    def test_recovers_planted_set(self):
        query = set(list(self.planted)[:25]) | set(self.background[1000:1075])
        table = hypergeometric_enrichment(query, self.gene_sets, self.background)
        assert table.iloc[0]["term"] == "PLANTED"
        assert table.iloc[0]["qvalue"] < 1e-10
        assert (table.loc[table["term"] != "PLANTED", "qvalue"] > 0.01).all()

    def test_size_filter_and_background_restriction(self):
        gene_sets = {"TINY": {"G1", "G2"}, "OUTSIDE": {f"X{i}" for i in range(50)}}
        table = hypergeometric_enrichment({"G1"}, gene_sets, self.background, min_size=10)
        assert table.empty


class TestOnTargetAlignment:
    def setup_method(self):
        rng = np.random.default_rng(1)
        genes = [f"G{i}" for i in range(300)]
        self.loadings = pd.DataFrame(rng.gamma(0.3, 1.0, size=(12, 300)), columns=genes)
        self.scale = pd.Series(rng.uniform(0.5, 2.0, size=300), index=genes)
        self.targets = genes[:30]
        self.profiles = {g: target_loading_profile(self.loadings, self.scale, g) for g in self.targets}

    def test_profile_matches_projection_of_unit_change(self):
        g = "G7"
        delta = np.zeros(self.loadings.shape[1])
        delta[self.loadings.columns.get_loc(g)] = 1.0
        comps = self.loadings.to_numpy()
        expected = (delta / self.scale.to_numpy()) @ comps.T / np.sum(comps**2, axis=1)
        np.testing.assert_allclose(self.profiles[g], expected)

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_planted_signal_scores_high(self, sign):
        rng = np.random.default_rng(2)
        responses = np.vstack([sign * self.profiles[t] + 0.05 * rng.normal(size=12) * np.abs(self.profiles[t]).mean() for t in self.targets])
        table = on_target_alignment(responses, self.targets, self.profiles, sign=sign)
        assert table["percentile"].mean() > 0.9

    def test_shuffled_signal_is_near_chance(self):
        rng = np.random.default_rng(3)
        shuffled = rng.permutation(self.targets)
        responses = np.vstack([self.profiles[t] for t in shuffled])
        table = on_target_alignment(responses, self.targets, self.profiles)
        assert abs(table["percentile"].mean() - 0.5) < 0.15


class TestInteractionCoefficients:
    def setup_method(self):
        rng = np.random.default_rng(4)
        self.a = rng.normal(size=500)
        self.b = rng.normal(size=500)

    def test_additive_pair(self):
        out = interaction_coefficients(self.a, self.b, self.a + self.b)
        assert out["c1"] == pytest.approx(1.0, abs=1e-6)
        assert out["c2"] == pytest.approx(1.0, abs=1e-6)
        assert out["magnitude"] == pytest.approx(np.sqrt(2), abs=1e-6)
        assert out["dominance"] == pytest.approx(0.0, abs=1e-6)
        assert out["fit_corr"] == pytest.approx(1.0)

    def test_synergy_and_dominance(self):
        out = interaction_coefficients(self.a, self.b, 3.0 * self.a + 0.3 * self.b)
        assert out["magnitude"] == pytest.approx(np.hypot(3.0, 0.3), rel=1e-6)
        assert out["dominance"] == pytest.approx(1.0, abs=1e-6)

    def test_robust_to_outlier_genes(self):
        double = self.a + self.b
        double[:10] += 50.0
        out = interaction_coefficients(self.a, self.b, double)
        assert out["c1"] == pytest.approx(1.0, abs=0.05)
        assert out["c2"] == pytest.approx(1.0, abs=0.05)


class TestPartnerProfile:
    def test_program_concentrated_on_partners_scores_highest(self):
        genes = [f"G{i}" for i in range(40)]
        loadings = pd.DataFrame(0.01, index=["P1", "P2", "P3"], columns=genes)
        loadings.loc["P2", ["G1", "G2", "G3", "G4"]] = 1.0  # P2 is the partners' program
        profile = partner_profile(loadings, "TARGET_NOT_IN_BASIS", ["G1", "G2", "G3", "G4", "OUTSIDE"])
        assert np.argmax(profile) == 1
        assert profile[0] < 0.05 and profile[2] < 0.05

    def test_target_own_transcript_is_excluded(self):
        genes = ["T", "G1", "G2"]
        loadings = pd.DataFrame([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]], index=["P1", "P2"], columns=genes)
        profile = partner_profile(loadings, "T", ["T", "G1"])
        assert profile[0] < profile[1]


def test_alignment_magnitude_spearman_recovers_planted_partner_programs():
    rng = np.random.default_rng(5)
    targets = [f"T{i}" for i in range(25)]
    profiles = {t: rng.normal(size=30) for t in targets}
    # Each target moves its partner programs strongly, in a random direction per program.
    responses = np.vstack([np.sign(rng.normal(size=30)) * (profiles[t] - profiles[t].min()) + 0.1 * rng.normal(size=30)
                           for t in targets])
    planted = on_target_alignment(responses, targets, profiles, magnitude=True, statistic="spearman")
    assert planted["percentile"].mean() > 0.9
    shuffled = on_target_alignment(responses[rng.permutation(25)], targets, profiles, magnitude=True, statistic="spearman")
    assert abs(shuffled["percentile"].mean() - 0.5) < 0.15


class TestProgramAnnotation:
    """rank_program_genes / annotate_programs / ping-annotate: a program whose top genes are a planted gene set is
    labelled with it; programs without one get no label."""

    @staticmethod
    def _basis():
        rng = np.random.default_rng(0)
        genes = [f"G{i}" for i in range(600)]
        loadings = pd.DataFrame(rng.uniform(0, 0.1, size=(8, 600)), index=[f"P{k}" for k in range(1, 9)], columns=genes)
        loadings.loc["P1", genes[:30]] += 5.0  # P1 is the planted set's program
        loadings.loc["P2", genes[300:330]] += 5.0  # P2 is specific too, but to genes in no set
        sets = {"PLANTED": set(genes[:40]), **{f"RANDOM_{k}": set(rng.choice(genes, 40, replace=False)) for k in range(20)}}
        return loadings, sets

    def test_rankings(self):
        from ping.interpretability import rank_program_genes

        loadings, _ = self._basis()
        for ranking in ("loading", "specificity"):
            ranks = rank_program_genes(loadings, ranking)
            assert set(ranks["P1"][:30]) == set(loadings.columns[:30])
        with pytest.raises(ValueError):
            rank_program_genes(loadings, "nope")

    def test_specificity_demotes_genes_high_in_every_program(self):
        from ping.interpretability import rank_program_genes

        loadings, _ = self._basis()
        loadings.loc[:, "G599"] = 50.0  # highly expressed everywhere: tops every raw-loading ranking
        assert rank_program_genes(loadings, "loading")["P1"][0] == "G599"
        assert "G599" not in rank_program_genes(loadings, "specificity")["P1"][:30]

    def test_annotate_programs_labels_planted_program_only(self):
        from ping.interpretability import annotate_programs

        loadings, sets = self._basis()
        enrichment, annotations = annotate_programs(loadings, {"hallmark": sets}, n_top=30)
        labels = dict(zip(annotations["program"], annotations["label"]))
        assert labels["P1"] == "PLANTED"
        assert labels["P2"] == ""
        assert "P1" in set(enrichment["program"]) and "P2" not in set(enrichment["program"])

    def test_cli_writes_outputs(self, tmp_path):
        from ping.annotate import main

        loadings, sets = self._basis()
        loadings.to_csv(tmp_path / "gene_program_loadings.csv")
        (tmp_path / "sets.gmt").write_text("".join(f"{k}\turl\t" + "\t".join(sorted(v)) + "\n" for k, v in sets.items()))
        out = tmp_path / "annotation"
        main(["--loadings", str(tmp_path / "gene_program_loadings.csv"), "--gmt", f"hallmark={tmp_path / 'sets.gmt'}",
              "--n-top", "30", "--output-dir", str(out)])
        annotations = pd.read_csv(out / "program_annotations_specificity.csv", keep_default_na=False)
        assert annotations.set_index("program").loc["P1", "label"] == "PLANTED"
        assert (out / "program_enrichment_specificity.csv").exists() and (out / "summary_specificity.json").exists()


def test_precision_metric_helpers():
    from ping.metrics import precision_cosine, precision_norm

    omega = np.array([[2.0, 0.5], [0.5, 1.0]])
    x, y = np.array([1.0, 2.0]), np.array([-0.5, 1.0])
    assert precision_norm(x, omega) == pytest.approx(np.sqrt(x @ omega @ x))
    assert precision_cosine(x, y, omega) == pytest.approx(x @ omega @ y / np.sqrt((x @ omega @ x) * (y @ omega @ y)))
    assert precision_cosine(x, y, np.eye(2)) == pytest.approx(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
    assert np.isnan(precision_cosine(x, np.zeros(2), omega))


def test_pair_model_entity_changes_sum_to_departures():
    """t_A + t_B is every pair's predicted departure from additivity."""
    from ping.predict import fit_pair_model

    rng = np.random.default_rng(0)
    ents = [f"e{i}" for i in range(6)]
    d = {e: rng.normal(size=4) for e in ents}
    obs = [(a, b, 0.7 * (d[a] + d[b]) + 0.1 * rng.normal(size=4)) for i, a in enumerate(ents) for b in ents[i + 1:]]
    fit = fit_pair_model(d, obs, single_variance={e: np.full(4, 0.01) for e in ents},
                         pair_variance=[np.full(4, 0.01)] * len(obs), precision=np.eye(4))
    t = fit.entity_changes()
    pairs = [(a, b) for a, b, _ in obs]
    np.testing.assert_allclose(fit.predict(pairs) - np.vstack([d[a] + d[b] for a, b in pairs]),
                               np.vstack([t[a] + t[b] for a, b in pairs]), atol=1e-12)
