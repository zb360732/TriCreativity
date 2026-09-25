"""Synthetic fixtures only: no paper scores or API requests."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_paper as analysis

try:
    import numpy as np
except ImportError:
    np = None

CONFIG = analysis.read_json(analysis.CONFIG)


def fixture():
    records = []
    for task, spec in CONFIG["tasks"].items():
        for mi, method in enumerate(CONFIG["methods"]):
            for i in range(4):
                cluster = f"source-{i // 2}" if task in {"creative_math", "neocoder", "cs4", "transformation"} else f"source-{i}"
                records.append({"task": task, "method": method, "key": str(i), "cluster": cluster, "metrics": {field: (i + mi + 1) / 20 for field in analysis.fields(spec)}})
    return {"aut_rounds": "first", "records": records}


class CompositeTest(unittest.TestCase):
    @staticmethod
    def aggregates(comparison="models", value=.5):
        rounds = "cumulative" if comparison == "models" else "first"
        specs = analysis.comparison_specs(CONFIG, comparison, rounds)
        tasks = {task: {field: divisor * value for group in spec["dimensions"].values()
                        for field, divisor in group.items()} for task, spec in specs.items()}
        key = "models" if comparison == "models" else "methods"
        return {"comparison": comparison, "aut_rounds": rounds, key: {"example": tasks}}

    def test_overall_equally_weights_tasks_not_fields(self):
        payload = self.aggregates(value=0)
        payload["models"]["example"]["rat"]["accuracy"] = 1
        result = analysis.composites(payload, CONFIG)
        self.assertEqual(result["score_summary"][0]["overall"], 1 / 8)
        payload = self.aggregates(value=0)
        payload["models"]["example"]["transformation"] = dict.fromkeys(payload["models"]["example"]["transformation"], 5)
        self.assertEqual(analysis.composites(payload, CONFIG)["score_summary"][0]["overall"], 1 / 8)

    def test_comparison_specific_aut_references(self):
        before = copy.deepcopy(CONFIG)
        for comparison in ("models", "methods", "budget_controls"):
            with self.subTest(comparison=comparison):
                result = analysis.composites(self.aggregates(comparison), CONFIG)
                self.assertEqual(result["score_summary"][0]["overall"], .5)
                self.assertEqual(result["score_summary"][0]["task_scores"]["aut"], .5)
        self.assertEqual(CONFIG, before)
        method = analysis.comparison_specs(CONFIG, "methods", "first")
        budget = analysis.comparison_specs(CONFIG, "budget_controls", "first")
        self.assertEqual(method, budget)
        self.assertAlmostEqual(method["aut"]["dimensions"]["fluency"]["fluency"], 39.54794520547945)

    def test_unknown_comparison_and_wrong_rounds_rejected(self):
        for comparison, rounds in [("models", "first"), ("methods", "cumulative"), ("budget_controls", "cumulative"), ("unknown", "first")]:
            with self.subTest(comparison=comparison), self.assertRaises(ValueError):
                analysis.comparison_specs(CONFIG, comparison, rounds)

    def test_overall_uses_unrounded_values_and_average_tie_ranks(self):
        result = {"a": {"x": {"composite": .12344}, "y": {"composite": .23444}},
                  "b": {"x": {"composite": .12344}, "y": {"composite": .23444}},
                  "c": {"x": {"composite": 0}, "y": {"composite": 0}}}
        rows = analysis.score_summary(result)
        self.assertAlmostEqual(rows[0]["overall"], .17894)
        self.assertEqual([r["overall_rank"] for r in rows], [1.5, 1.5, 3])

    def test_incomplete_tasks_rejected_for_overall(self):
        payload = self.aggregates()
        payload["models"]["example"].pop("aut")
        with self.assertRaisesRegex(ValueError, "configured tasks"):
            analysis.composites(payload, CONFIG)

    def test_math_dimension_weights(self):
        result = analysis.composite({"correctness": .8, "coarse_novelty": .4, "fine_novelty": .2}, CONFIG["tasks"]["creative_math"])
        self.assertAlmostEqual(result["composite"], .55)

    def test_empirical_divisors_keep_zero_and_do_not_clip(self):
        spec = CONFIG["tasks"]["aut"]
        values = {field: divisor * 2 for group in spec["dimensions"].values() for field, divisor in group.items()}
        values["applicability"] = 1
        self.assertEqual(analysis.composite(values, spec)["composite"], 1.75)
        self.assertEqual(analysis.composite(dict.fromkeys(values, 0), spec)["composite"], 0)

    def test_invalid_or_derived_fields_rejected(self):
        spec = CONFIG["tasks"]["creative_math"]
        base = {"correctness": .8, "coarse_novelty": .4, "fine_novelty": .2}
        for bad in [{**base, "originality": .3}, {**base, "fine_novelty": None}, {**base, "fine_novelty": float("nan")}, {**base, "fine_novelty": True}, {**base, "fine_novelty": 2}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analysis.composite(bad, spec)

    def test_coverage_duplicate_and_cluster_checks(self):
        valid = fixture()
        analysis.validate_records(valid, CONFIG)
        invalid = copy.deepcopy(valid)
        invalid["records"].pop()
        with self.assertRaisesRegex(ValueError, "coverage differs"):
            analysis.validate_records(invalid, CONFIG)
        invalid = copy.deepcopy(valid)
        invalid["records"].append(invalid["records"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            analysis.validate_records(invalid, CONFIG)
        invalid = copy.deepcopy(valid)
        invalid["records"][4]["cluster"] = "wrong-source"
        with self.assertRaisesRegex(ValueError, "inconsistent cluster"):
            analysis.validate_records(invalid, CONFIG)

    def test_math_clustering_uses_problem_not_local_number(self):
        self.assertNotEqual(analysis.cluster_id("creative_math", "1", {"problem_id": 1, "problem": "A question"}), analysis.cluster_id("creative_math", "2", {"problem_id": 1, "problem": "Another question"}))
        with self.assertRaises(ValueError):
            analysis.cluster_id("creative_math", "1", {"problem_id": 1})

    def test_review_export_round_trip(self):
        config = copy.deepcopy(CONFIG)
        config["tasks"] = {"rat": config["tasks"]["rat"]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scores.jsonl").write_text(json.dumps({"index": 0, "sample_score": {"score": {"value": {"rat_accuracy": 1}}}}) + "\n", encoding="utf-8")
            manifest = {"aut_rounds": "first", "reviews": [{"task": "rat", "method": method, "subset": "rat_default", "path": "scores.jsonl"} for method in config["methods"]]}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            payload = analysis.import_reviews(root / "manifest.json", config)
            self.assertEqual(len(payload["records"]), 7)
            self.assertEqual(payload["records"][0]["metrics"], {"accuracy": 1.0})

    def test_aut_string_item_metadata_and_explicit_single_round(self):
        config = copy.deepcopy(CONFIG)
        config["tasks"] = {"aut": config["tasks"]["aut"]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {"aut_rounds": "first", "reviews": [{"task": "aut", "method": method, "subset": "aut_default", "path": "aut.jsonl"} for method in config["methods"]]}
            for single_round in (False, True):
                with self.subTest(single_round=single_round):
                    suffix = "" if single_round else "_r1"
                    values = {"aut_" + field + suffix: 2 for field in ("fluency", "flexibility", "originality")}
                    values["aut_applicability"] = .8
                    row = {"index": 0, "sample_score": {"sample_metadata": {"item": "box", "aut_round_count": 1}, "score": {"value": values}}}
                    (root / "aut.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
                    for entry in manifest["reviews"]:
                        if single_round:
                            entry["aut_score_scope"] = "single_round"
                    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                    payload = analysis.import_reviews(root / "manifest.json", config)
                    self.assertEqual(payload["records"][0]["metrics"]["originality"], 2)
                    self.assertEqual(len(payload["records"]), 7)
            row["sample_score"]["sample_metadata"]["aut_round_count"] = 2
            (root / "aut.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "conflicts"):
                analysis.import_reviews(root / "manifest.json", config)


@unittest.skipIf(np is None, "NumPy required for statistical tests; install requirements-analysis.txt")
class StatisticsTest(unittest.TestCase):
    def test_method_summary_matches_hierarchical_composites(self):
        result = analysis.methods_analysis(fixture(), CONFIG, 20, 7)
        specs = analysis.comparison_specs(CONFIG, "methods", "first")
        for row in result["score_summary"]:
            tasks = {}
            for task in specs:
                native = {p["metric"]: p["scores"][row["method"]] for p in result["point_matrix"] if p["task"] == task}
                tasks[task] = analysis.composite(native, specs[task])["composite"]
            self.assertEqual(row["task_scores"], tasks)
            self.assertAlmostEqual(row["overall"], sum(tasks.values()) / 8)
        self.assertEqual(result["fdr_family"], 21)
        self.assertEqual(len(result["rank_summary"]), 7)

    def test_average_tie_ranks(self):
        np.testing.assert_equal(analysis.rankdata(-np.array([2, 2, 1])), [1.5, 1.5, 3])

    def test_aut_top_decile(self):
        a = np.arange(11, dtype=float)[:, None, None]
        np.testing.assert_equal(analysis.aggregate(a, "aut", ["originality"]), [[9.5]])

    def test_cs4_story_weighting(self):
        loaded = {"direct": {"a": {"values": [0], "cluster": "story1"}, "b": {"values": [0], "cluster": "story1"}, "c": {"values": [1], "cluster": "story2"}}}
        result = analysis.prepare("cs4", ["direct"], loaded, ["fluency"])
        self.assertEqual(result["point"][0, 0], .5)
        self.assertEqual(result["clusters"], 2)

    def test_bh_family(self):
        np.testing.assert_allclose(analysis.bh_adjust([.04, .001, .02]), [.04, .003, .03])

    def test_paired_null_and_determinism(self):
        payload = fixture()
        for row in payload["records"]:
            row["metrics"] = dict.fromkeys(row["metrics"], .5)
        first = analysis.methods_analysis(payload, CONFIG, 50, 7)
        self.assertEqual(first, analysis.methods_analysis(payload, CONFIG, 50, 7))
        self.assertEqual(first["fdr_family"], 21)
        for effect in first["paired_effects"]:
            self.assertEqual(effect["delta_tce_minus_direct"], 0)
            self.assertEqual(effect["p_bh"], 1)
        for rank in first["rank_summary"]:
            self.assertEqual(rank["mean_rank"], 4)
            self.assertEqual(rank["bootstrap_lowest_including_ties"], 1)
            self.assertEqual(rank["bootstrap_unique_lowest"], 0)


if __name__ == "__main__":
    unittest.main()
