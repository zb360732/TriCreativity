"""Offline regression tests for max_tokens=4096 defaults and random subset sampling."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "enhance"))

import run_adaptive_eval as adaptive
import run_combination_validation as rcv
from check_judge_prompt_alignment import BENCHMARKS, TRANSFORMATION, load_source_nodes
from test_launch import parse_direct_arguments
from triskill.dataset import (
    enhance_records,
    resolve_limit_count as enhance_resolve_limit,
    sample_subset_indices as enhance_sample_indices,
    select_random_subset as enhance_select_subset,
)
from triskill.executor import WorkflowExecutor
from triskill.profiles import TASK_PROFILE_CONFIGS, profile_task
from triskill.runner import run_dataset, run_direct


def _load_evalscope_subset_sampling():
    path = ROOT / "evalscope/evalscope/utils/subset_sampling.py"
    spec = importlib.util.spec_from_file_location("evalscope_subset_sampling_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


EVALSCOPE_SAMPLING = _load_evalscope_subset_sampling()


class MaxTokensDefaultTests(unittest.TestCase):
    def test_all_triskill_profiles_default_to_4096_tokens(self):
        for task in TASK_PROFILE_CONFIGS:
            with self.subTest(task=task):
                budgets = profile_task(task).budgets
                self.assertEqual(budgets["default_max_json_tokens"], 4096)
                self.assertEqual(budgets["max_final_tokens"], 4096)
                self.assertEqual(budgets["direct_seed_max_tokens"], 4096)

    def test_runner_parsers_default_to_4096_tokens_and_seed_42(self):
        direct_args = parse_direct_arguments([])
        self.assertEqual(direct_args.max_tokens, 4096)
        self.assertEqual(direct_args.seed, 42)
        with patch.object(sys, "argv", ["run_combination_validation.py"]):
            tce_args = rcv.parse_args()
        self.assertEqual(tce_args.max_tokens, 4096)
        self.assertEqual(tce_args.seed, 42)

    def test_executor_uses_4096_by_default_and_honors_override(self):
        seen_max_tokens: list[int] = []

        class RecordingLLM:
            def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 4096) -> str:
                seen_max_tokens.append(max_tokens)
                return '{"word":"cheese","best_candidate":"cheese"}'

        profile = profile_task("rat")
        WorkflowExecutor(profile).execute({"query": "cottage/swiss/cake"}, RecordingLLM())
        self.assertTrue(seen_max_tokens)
        self.assertTrue(all(mt == 4096 for mt in seen_max_tokens), seen_max_tokens)

        seen_max_tokens.clear()
        WorkflowExecutor(profile).execute({"query": "cottage/swiss/cake"}, RecordingLLM(), max_tokens=3072)
        self.assertTrue(seen_max_tokens)
        self.assertTrue(all(mt == 3072 for mt in seen_max_tokens), seen_max_tokens)

    def test_run_direct_defaults_to_4096_tokens(self):
        seen: list[int] = []

        class RecordingLLM:
            def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 4096) -> str:
                seen.append(max_tokens)
                return "answer"

        run_direct("rat", {"query": "cottage/swiss/cake"}, RecordingLLM())
        self.assertEqual(seen, [4096])

    def test_adaptive_eval_forwards_max_tokens_override(self):
        seen: list[int] = []

        class RecordingLLM:
            def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 4096) -> str:
                seen.append(max_tokens)
                return '{"word":"cheese","best_candidate":"cheese"}'

        def fake_classify(task, llm):
            return {"tier": "combinational"}

        def fake_route(task, llm, **kwargs):
            return {
                "selected": ["unit_extraction"],
                "ordered_full": ["unit_extraction", "output_normalization"],
            }

        with (
            patch.dict(adaptive._TIER_CACHE, {}, clear=True),
            patch.object(adaptive, "classify_tier", fake_classify),
            patch.object(adaptive, "route", fake_route),
            patch.object(adaptive, "_ROUTE_LOG", []),
        ):
            adaptive._adaptive_run_triskill("rat", {"query": "cottage/swiss/cake"}, RecordingLLM(), max_tokens=4096)
        self.assertTrue(seen)
        self.assertTrue(all(mt == 4096 for mt in seen), seen)


class RandomSubsetSamplingTests(unittest.TestCase):
    def test_evalscope_and_enhance_sampling_helpers_are_identical(self):
        items = [f"item-{i}" for i in range(200)]
        for limit in (None, 1, 5, 25, 0.1, 0.25, 200, 500):
            for seed in (42, 7, 2026):
                with self.subTest(limit=limit, seed=seed):
                    self.assertEqual(
                        EVALSCOPE_SAMPLING.resolve_limit_count(len(items), limit),
                        enhance_resolve_limit(len(items), limit),
                    )
                    self.assertEqual(
                        EVALSCOPE_SAMPLING.sample_subset_indices(len(items), limit, seed=seed),
                        enhance_sample_indices(len(items), limit, seed=seed),
                    )
                    self.assertEqual(
                        EVALSCOPE_SAMPLING.select_random_subset(items, limit, seed=seed),
                        enhance_select_subset(items, limit, seed=seed),
                    )

    def test_random_sampling_differs_from_head_slice_and_is_prefix_consistent(self):
        items = list(range(100))
        subset_10 = EVALSCOPE_SAMPLING.select_random_subset(items, 10, seed=42)
        subset_25 = EVALSCOPE_SAMPLING.select_random_subset(items, 25, seed=42)
        subset_10_other_seed = EVALSCOPE_SAMPLING.select_random_subset(items, 10, seed=99)

        self.assertEqual(len(subset_10), 10)
        self.assertEqual(len(set(subset_10)), 10)
        self.assertNotEqual(subset_10, items[:10])
        self.assertEqual(subset_25[:10], subset_10)
        self.assertNotEqual(subset_10, subset_10_other_seed)
        self.assertEqual(EVALSCOPE_SAMPLING.select_random_subset(items, None, seed=42), items)
        self.assertEqual(EVALSCOPE_SAMPLING.select_random_subset(items, 100, seed=42), items)

    def test_transformation_enhance_and_adapter_select_exact_same_random_subset(self):
        class DummySample:
            def __init__(self, input, target, id, metadata):
                self.input = input
                self.target = target
                self.id = id
                self.metadata = metadata

        class DummyLogger:
            def info(self, *args, **kwargs):
                pass

        env = load_source_nodes(
            TRANSFORMATION,
            ["_load_json", "_load_records", "load_from_disk"],
            {
                "Path": Path,
                "List": list,
                "Sample": DummySample,
                "ChatMessageUser": lambda content: {"role": "user", "content": content},
                "select_random_subset": EVALSCOPE_SAMPLING.select_random_subset,
                "logger": DummyLogger(),
            },
        )
        data_path = ROOT / "evalscope/dataprocess/transformation/generated/final_runs/transformation_eval_1235_all.json"

        for limit, seed in ((12, 42), (0.02, 42), (12, 123)):
            with self.subTest(limit=limit, seed=seed):
                adapter = SimpleNamespace(
                    dataset_path=data_path,
                    _answer_user_template="{item_json}",
                    limit=limit,
                    seed=seed,
                )
                dataset_dict, _ = env["load_from_disk"](adapter)
                adapter_samples = dataset_dict["default"]

                splits = rcv._load_task_splits("transformation", limit=limit, seed=seed)
                self.assertEqual(len(splits), 1)
                _, enhance_rows = splits[0]

                adapter_ids = [s.id for s in adapter_samples]
                enhance_ids = [r["_sample_id"] for r in enhance_rows]
                self.assertEqual(adapter_ids, enhance_ids)
                self.assertEqual(
                    [s.metadata["candidate_id"] for s in adapter_samples],
                    [r["candidate_id"] for r in enhance_rows],
                )
                self.assertNotEqual(adapter_ids, list(range(len(adapter_ids))))

    def test_json_list_adapter_preserves_original_sample_ids_matching_enhance(self):
        class DummySample:
            def __init__(self, input, target, metadata):
                self.input = input
                self.target = target
                self.metadata = metadata
                self.id = None

        class DummyLogger:
            def info(self, *args, **kwargs):
                pass

        class DummyDatasetsModule:
            Dataset = object

        env = load_source_nodes(
            BENCHMARKS / "rat/rat_adapter.py",
            ["load_from_disk", "record_to_sample"],
            {
                "Sample": DummySample,
                "sample_subset_indices": EVALSCOPE_SAMPLING.sample_subset_indices,
                "logger": DummyLogger(),
            },
        )
        records = [
            {"query": f"q{i}", "question": f"a{i}/b{i}/c{i}", "answer": f"ans{i}", "category": "RAT"}
            for i in range(40)
        ]
        with tempfile.TemporaryDirectory() as directory:
            rat_path = Path(directory) / "rat.json"
            rat_path.write_text(json.dumps(records), encoding="utf-8")

            adapter = SimpleNamespace(
                dataset_id=str(rat_path),
                limit=8,
                seed=42,
                record_to_sample=lambda rec: env["record_to_sample"](None, rec),
            )
            with patch.dict(sys.modules, {"datasets": DummyDatasetsModule}):
                dataset_dict, _ = env["load_from_disk"](adapter)
            adapter_samples = dataset_dict["default"]

            with patch.dict(rcv.DEFAULT_DATASETS, {"rat": rat_path}):
                _, enhance_rows = rcv._load_task_splits("rat", limit=8, seed=42)[0]

            adapter_ids = [s.id for s in adapter_samples]
            enhance_ids = [r["_sample_id"] for r in enhance_rows]
            self.assertEqual(adapter_ids, enhance_ids)
            self.assertEqual([s.input for s in adapter_samples], [r["query"] for r in enhance_rows])
            self.assertNotEqual(adapter_ids, list(range(8)))

    def test_triskill_dataset_and_runner_use_seeded_random_subset(self):
        records = [{"id": str(i), "query": f"Prompt {i}"} for i in range(30)]
        enhanced = enhance_records("rat", records, limit=6, seed=42)
        expected_ids = [str(i) for i in enhance_sample_indices(30, 6, seed=42)]
        self.assertEqual([row["item_id"] for row in enhanced], expected_ids)
        self.assertNotEqual([row["item_id"] for row in enhanced], [str(i) for i in range(6)])

        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "in.json"
            output_path = Path(directory) / "out.jsonl"
            input_path.write_text(json.dumps(records), encoding="utf-8")
            rows = run_dataset("rat", str(input_path), str(output_path), method="triskill_prompt_only", limit=6, seed=42)
            self.assertEqual([row["item_id"] for row in rows], expected_ids)


if __name__ == "__main__":
    unittest.main()
