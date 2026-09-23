"""Offline regression tests for paper-aligned judge prompts and cache behavior."""
from pathlib import Path
import json
import re
import statistics
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_judge_prompt_alignment import (
    BENCHMARKS, TRANSFORMATION, check_alignment, load_source_nodes,
    transformation_harness,
)

cache_key = load_source_nodes(
    BENCHMARKS / "judge_cache.py", ["prompt_cache_key"],
)["prompt_cache_key"]


class MemoryCache:
    def __init__(self):
        self.records = {}

    def get(self, sample, stage, judge):
        return self.records.get((sample, stage, judge))

    def put(self, sample, stage, judge, payload):
        self.records[(sample, stage, judge)] = dict(payload)
        return dict(payload)


class CountingJudge:
    model_id = "test-judge"

    def __init__(self):
        self.calls = 0

    def judge(self, *args, **kwargs):
        self.calls += 1
        return "fresh-judgment"


class JudgePromptTests(unittest.TestCase):
    def test_paper_snapshot_and_runtime_builders(self):
        self.assertEqual(check_alignment()["passed_checks"], 14)

    def test_cache_key_tracks_content_and_role(self):
        original = {"role": "user", "content": "answer"}
        key = cache_key("item", original)
        self.assertEqual(key, cache_key("item", dict(reversed(list(original.items())))))
        self.assertNotEqual(key, "item")
        self.assertNotEqual(key, cache_key("item", {**original, "content": "different answer"}))
        self.assertNotEqual(key, cache_key("item", {**original, "role": "system"}))
        self.assertNotEqual(key, cache_key("other-item", original))

    def test_cs4_ignores_legacy_cache_and_reuses_matching_prompt(self):
        method = load_source_nodes(
            BENCHMARKS / "cs4/cs4_adapter.py", ["_judge_all_cached"],
            {"prompt_cache_key": cache_key, "_is_judge_error_response": lambda response: False},
        )["_judge_all_cached"]
        cache, judge = MemoryCache(), CountingJudge()
        cache.put("item", "novelty", judge.model_id, {"status": "success", "raw_response": "legacy"})
        instance = SimpleNamespace(
            _get_llm_judge=lambda stage: [judge],
            _judge_key=lambda selected: selected.model_id,
            _judge_cache=cache,
            _validate_cached_judge_response=lambda *args: None,
            retry_failed_judge_cache=True, min_successful_judges=None,
        )
        first = method(instance, "item", "novelty", "paper prompt + answer")
        self.assertEqual(first["responses"], ["fresh-judgment"])
        self.assertEqual(judge.calls, 1)
        second = method(instance, "item", "novelty", "paper prompt + answer")
        self.assertTrue(second["judge_notes"][0]["cached"])
        self.assertEqual(judge.calls, 1)
        method(instance, "item", "novelty", "paper prompt + changed answer")
        self.assertEqual(judge.calls, 2)
        self.assertEqual(cache.get("item", "novelty", judge.model_id)["raw_response"], "legacy")

    def test_transformation_cache_tracks_system_rubrics_and_answer(self):
        method = load_source_nodes(TRANSFORMATION, ["_llm_judge_score_response"], {
            "prompt_cache_key": cache_key, "_truncate_for_log": lambda text: text,
        })["_llm_judge_score_response"]
        instance = transformation_harness()
        cache, judge = MemoryCache(), CountingJudge()
        cache.put("item", "default", judge.model_id, {
            "status": "success", "parsed_result": {"novelty": -1}, "raw_response": "legacy",
        })
        instance._get_judges = lambda: [judge]
        instance._sample_key = lambda item: "item"
        instance._judge_key = lambda selected: selected.model_id
        instance._judge_cache = cache
        instance._judge_cache_note = lambda record: {"cached": True}
        instance._parse_llm_judge_response = lambda response: {"novelty": 2.0, "appropriateness": 4.0}
        instance._aggregate_judge_results = lambda results, raw, judge_notes: results
        instance.allow_partial_judge_results = False
        instance.judge_max_retries = 0
        item = {"goals": [{"goal_id": "G1"}], "changeable_rules": [{"rule_id": "R1"}]}
        self.assertEqual(method(instance, item, "answer")[0]["novelty"], 2.0)
        self.assertEqual(judge.calls, 1)
        method(instance, item, "answer")
        self.assertEqual(judge.calls, 1)
        method(instance, item, "new answer")
        self.assertEqual(judge.calls, 2)
        instance._judge_system_prompt += "\nProtocol update."
        method(instance, item, "new answer")
        self.assertEqual(judge.calls, 3)
        instance._appropriateness_score_rubric[0] += " Updated anchor."
        method(instance, item, "new answer")
        self.assertEqual(judge.calls, 4)
        self.assertEqual(cache.get("item", "default", judge.model_id)["raw_response"], "legacy")

    def test_parser_and_aggregation_preserve_independent_dimensions(self):
        env = load_source_nodes(TRANSFORMATION, [
            "_parse_llm_judge_response", "_parse_required_score", "_is_half_step",
            "_all_true", "_aggregate_judge_results",
        ], {"re": re, "statistics": statistics, "_extract_json_object": json.loads})
        instance = SimpleNamespace(disable_completion_gate=True, use_judge_fluency_flexibility=True)
        response = {
            "task_completion": False, "goal_coverage": {"G1": False},
            "rule_compatibility": {"R1": True},
            "fluency_score": 2.5, "flexibility_score": 3,
            "novelty_score": 1, "appropriateness_score": 4,
        }
        first = env["_parse_llm_judge_response"](instance, json.dumps(response))
        self.assertEqual([first[k] for k in ("fluency", "flexibility", "novelty", "appropriateness")],
                         [2.5, 3.0, 1.0, 4.0])
        second = env["_parse_llm_judge_response"](
            instance, json.dumps({**response, "novelty_score": 2, "appropriateness_score": 5}),
        )
        aggregate = env["_aggregate_judge_results"](instance, [first, second], ["first", "second"])
        self.assertFalse(aggregate["task_completion"])
        self.assertEqual(aggregate["novelty"], 1.5)
        self.assertEqual(aggregate["appropriateness"], 4.5)
        for invalid in (True, -0.5, 5.5, 2.25, "unknown"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                env["_parse_required_score"](invalid, "novelty_score")


if __name__ == "__main__":
    unittest.main()
