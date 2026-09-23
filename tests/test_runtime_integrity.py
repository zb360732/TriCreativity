"""Offline regression tests for verdicts, caches and actual workflow call counts."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "enhance"))
from check_judge_prompt_alignment import load_source_nodes
from triskill.executor import WorkflowExecutor
from triskill.llm import OpenAICompatibleLLM, track_llm
from triskill.profiles import profile_task
from triskill.runtime_skills import _strict_relation_word
import run_adaptive_eval as adaptive


CACHE = ROOT / "evalscope/evalscope/benchmarks/judge_cache.py"
MATH = ROOT / "evalscope/evalscope/benchmarks/creative_math/creative_math_adapter.py"
CACHE_KEY = load_source_nodes(CACHE, ["prompt_cache_key"], {"hashlib": hashlib})["prompt_cache_key"]
MATH_FUNCTIONS = load_source_nodes(MATH, ["extract_yes_no", "_judge_stage", "_evaluate_correctness", "_batch_collect_stage_votes"], {
    "re": re,
    "prompt_cache_key": CACHE_KEY,
    "load_correctness_evaluation_prompt": lambda *args: "correctness prompt",
})


class MemoryCache:
    def __init__(self):
        self.rows = {}

    def get(self, *key):
        return self.rows.get(key)

    def put(self, *args):
        self.rows[args[:3]] = dict(args[3])


class Judge:
    def __init__(self, responses=None):
        self.responses = list(responses or ['{"verdict":"YES"}'])
        self.calls = 0

    def judge(self, prompt):
        self.calls += 1
        response = self.responses[min(self.calls - 1, len(self.responses) - 1)]
        if isinstance(response, Exception):
            raise response
        return response


def math_harness(judges=None):
    judges = judges or {name: Judge() for name in ("a", "b", "c")}
    instance = SimpleNamespace(
        evaluator_model_names=list(judges), _display_name=lambda name: name,
        _judge_cache=MemoryCache(), _get_llm_judge=judges.__getitem__,
        extra_params={"judge_max_retries": 2}, evaluation_mode="full",
    )
    for name in ("_judge_stage", "_evaluate_correctness", "_batch_collect_stage_votes"):
        setattr(instance, name, MethodType(MATH_FUNCTIONS[name], instance))
    return instance, judges


class VerdictAndCacheTests(unittest.TestCase):
    def test_only_explicit_structured_verdicts_are_valid(self):
        parse = MATH_FUNCTIONS["extract_yes_no"]
        for raw in ("", "YES", "The solution is correct.", "{}", "[]",
                    '{"verdict":"MAYBE"}', '{"verdict":', None):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse(raw)
        self.assertEqual(parse('```json\n{"verdict":"YES"}\n```'), "YES")
        self.assertEqual(parse('{"verdict":"no"}'), "NO")

    def test_invalid_response_retries_without_creating_no_vote(self):
        judges = {name: Judge() for name in ("a", "b", "c")}
        judges["a"] = Judge(["truncated", '{"verdict":"YES"}'])
        instance, _ = math_harness(judges)
        result = instance._judge_stage("sample", "correctness", "answer 1")
        self.assertEqual(result["votes"], {"a": "YES", "b": "YES", "c": "YES"})
        self.assertEqual(judges["a"].calls, 2)
        self.assertTrue(all(row["status"] == "success" for row in instance._judge_cache.rows.values()))

    def test_failed_third_judge_does_not_become_two_judge_consensus(self):
        judges = {name: Judge() for name in ("a", "b", "c")}
        judges["c"] = Judge(["invalid"])
        instance, _ = math_harness(judges)
        with self.assertRaises(RuntimeError):
            instance._evaluate_correctness("problem", [], "answer", "sample")
        self.assertEqual(judges["c"].calls, 3)
        failures = [row for row in instance._judge_cache.rows.values() if row["status"] == "failed"]
        self.assertEqual(len(failures), 1)
        self.assertNotIn("verdict", failures[0])

    def test_valid_no_remains_a_real_vote_without_retry(self):
        judges = {name: Judge() for name in ("a", "b", "c")}
        judges["c"] = Judge(['{"verdict":"NO","error":"wrong derivation"}'])
        instance, _ = math_harness(judges)
        result = instance._evaluate_correctness("problem", [], "answer", "sample")
        self.assertEqual(result["final_decision"], "NO")
        self.assertEqual(judges["c"].calls, 1)

    def test_cache_isolates_legacy_answers_templates_and_judges(self):
        instance, judges = math_harness()
        instance._judge_cache.put("sample", "correctness", "a", {
            "status": "success", "verdict": "NO", "raw_response": '{"verdict":"NO"}',
        })
        for prompt, expected in (("template A / answer 1", 1), ("template A / answer 1", 1),
                                 ("template A / answer 2", 2), ("template B / answer 2", 3)):
            result = instance._judge_stage("sample", "correctness", prompt)
            self.assertEqual(result["votes"], {"a": "YES", "b": "YES", "c": "YES"})
            self.assertEqual([judge.calls for judge in judges.values()], [expected] * 3)

    def test_malformed_success_cache_is_not_reused(self):
        instance, judges = math_harness()
        instance._judge_stage("sample", "correctness", "answer")
        key = next(key for key in instance._judge_cache.rows if key[2] == "a")
        instance._judge_cache.rows[key]["raw_response"] = "invalid"
        instance._judge_stage("sample", "correctness", "answer")
        self.assertEqual(judges["a"].calls, 2)
        self.assertEqual(judges["b"].calls, 1)

    def test_legacy_batch_helper_does_not_turn_parse_failure_into_no(self):
        instance, judges = math_harness()
        for judge in judges.values():
            judge.batch_judge = lambda **kwargs: ["invalid"]
        with self.assertRaises(RuntimeError):
            instance._batch_collect_stage_votes(["prompt"], [0], "correctness")


class WorkflowMock:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, temperature=0.0, max_tokens=1024):
        self.prompts.append(prompt)
        answer = "State-cycle reconstruction. " + "Contracts mechanisms and verification. " * 30
        if "final-answer renderer" in prompt:
            return answer
        return json.dumps({"selected_output": answer, "best_candidate": answer})


class CallAccountingTests(unittest.TestCase):
    def test_terminal_generation_is_counted_after_candidate_selection(self):
        backend = WorkflowMock()
        profile = replace(profile_task("transformation"), skills=("reconstruction_generation", "output_normalization"))
        result = WorkflowExecutor(profile).execute({"query": "Rebuild a clock-free market."}, backend)
        self.assertEqual(len(backend.prompts), 2)
        self.assertEqual(result["num_llm_calls"], 2)
        self.assertEqual(result["llm_call_accounting"]["logical_calls"], 2)
        self.assertIsNone(result["llm_call_accounting"]["api_attempts"])
        self.assertNotIn("provider_usage", result["llm_call_accounting"]["calls"][0])

    def test_multiple_calls_inside_one_terminal_step_are_counted(self):
        class MultiCallStep:
            def run(self, state, llm, config):
                for _ in range(3):
                    llm.generate("repair or finish", temperature=0.0, max_tokens=50)
                state.final_answer = "finished"
                return state
        backend = WorkflowMock()
        profile = replace(profile_task("transformation"), skills=("output_normalization",))
        with patch("triskill.executor.make_runtime_skill", return_value=MultiCallStep()):
            result = WorkflowExecutor(profile).execute({"query": "A task."}, backend)
        self.assertEqual(result["num_llm_calls"], 3)

    def test_seed_calls_are_counted(self):
        class WordMock:
            def generate(self, **kwargs):
                return '{"word":"cheese","best_candidate":"cheese"}'
        profile = profile_task("rat")
        profile = replace(profile, skills=("unit_extraction", "output_normalization"),
                          budgets={**profile.budgets, "seed_mode": "anchor", "direct_seed_samples": 3})
        result = WorkflowExecutor(profile).execute({"query": "cottage/swiss/cake"}, WordMock())
        self.assertEqual(result["num_llm_calls"], 4)

    def test_routing_calls_and_task_cache_hits_are_distinguished(self):
        def classify(task, llm):
            llm.generate("classification")
            return {"tier": "transformational"}
        def route(task, llm, **kwargs):
            llm.generate("selection")
            return {"selected": ["reconstruction_generation"],
                    "ordered_full": ["reconstruction_generation", "output_normalization"]}
        backend = WorkflowMock()
        with patch.dict(adaptive._TIER_CACHE, {}, clear=True), patch.object(adaptive, "classify_tier", classify), \
             patch.object(adaptive, "route", route), patch.object(adaptive, "_ROUTE_LOG", []):
            first = adaptive._adaptive_run_triskill("transformation", {"query": "Task 1"}, backend)
            second = adaptive._adaptive_run_triskill("transformation", {"query": "Task 2"}, backend)
        self.assertEqual(first["num_llm_calls"], 4)
        self.assertEqual(second["num_llm_calls"], 3)
        self.assertFalse(first["adaptive_routing"]["task_profile_cache_hit"])
        self.assertTrue(second["adaptive_routing"]["task_profile_cache_hit"])
        self.assertEqual(len(backend.prompts), 7)

    def test_http_retry_count_and_provider_usage_are_separate(self):
        class Response(io.BytesIO):
            pass
        response = Response(json.dumps({"choices": [{"message": {"content": "done"}}],
                                       "usage": {"prompt_tokens": 4, "completion_tokens": 1}}).encode())
        backend = OpenAICompatibleLLM("http://localhost:1/v1", "mock", retries=1, retry_interval=0)
        tracked = track_llm(backend)
        with patch("triskill.llm.urllib.request.urlopen", side_effect=[urllib.error.URLError("mock retry"), response]):
            self.assertEqual(tracked.generate("test"), "done")
        result = tracked.accounting()
        self.assertEqual(result["logical_calls"], 1)
        self.assertEqual(result["api_attempts"], 2)
        self.assertEqual(result["calls"][0]["provider_usage"], {"prompt_tokens": 4, "completion_tokens": 1})

    def test_failed_generate_is_recorded_and_exception_preserved(self):
        class Failing:
            def generate(self, **kwargs):
                raise RuntimeError("mock failure")
        tracked = track_llm(Failing())
        with self.assertRaisesRegex(RuntimeError, "mock failure"):
            tracked.generate("test")
        self.assertEqual(tracked.accounting()["failed_calls"], 1)

    def test_rationale_prose_is_not_a_word_candidate(self):
        self.assertEqual(_strict_relation_word("I am thinking step by step and not returning JSON yet."), "")
        self.assertEqual(_strict_relation_word("The final answer is cheese."), "cheese")
        self.assertEqual(_strict_relation_word({"word": "cheese"}), "cheese")

    def test_unresolved_normalizer_rationale_does_not_become_am(self):
        class RationaleOnly:
            def generate(self, **kwargs):
                return "I am thinking step by step and not returning JSON yet."
        profile = replace(profile_task("rat"), skills=("unit_extraction", "output_normalization"))
        result = WorkflowExecutor(profile).execute({"query": "cottage/swiss/cake"}, RationaleOnly())
        self.assertIn('{"word": ""}', result["final_answer"])
        self.assertNotIn('"word": "am"', result["final_answer"])


if __name__ == "__main__":
    unittest.main()
