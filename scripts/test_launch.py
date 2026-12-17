"""Check launch arguments against original parsers without backend imports/API calls."""
import argparse
import ast
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "enhance"))
import run_combination_validation as original_tce
from run_benchmark import METHODS, TASKS


def parse_direct_arguments(arguments):
    path = ROOT / "evalscope/run/run_parallel_eval.py"
    source = ast.parse(path.read_text(encoding="utf-8-sig"))
    main = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    # Execute only the parser declaration/argument-registration/parse block.
    # This avoids importing optional backends and cannot run an evaluation.
    block = []
    for node in main.body:
        block.append(node)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "args" for t in node.targets):
            break
    env = {"argparse": argparse, "Path": Path, "__file__": str(path), "argv": arguments}
    exec(compile(ast.Module(body=block, type_ignores=[]), str(path), "exec"), env)
    return env["args"]


class LaunchTest(unittest.TestCase):
    def test_all_method_task_commands_match_original_parsers(self):
        for task in TASKS:
            for method in METHODS:
                with self.subTest(task=task, method=method):
                    result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/run_benchmark.py"), "--task", task, "--method", method, "--command-json"], cwd=ROOT, capture_output=True, text=True, check=True)
                    command = json.loads(result.stdout)
                    if method == "direct":
                        args = parse_direct_arguments(command[2:])
                        self.assertEqual(args.datasets, task)
                    else:
                        with patch.object(sys, "argv", [command[1], *command[2:]]), contextlib.redirect_stdout(io.StringIO()):
                            args = original_tce.parse_args()
                        self.assertEqual(args.tasks, task)
                        self.assertTrue(args.skip_direct)
                        if method == "tce":
                            self.assertEqual(args.triskill_method, "triskill_full")
                            self.assertIsNone(args.baseline_method)
                        else:
                            self.assertEqual(args.baseline_method, method)
                    self.assertEqual(args.temperature, 0.7)
                    self.assertEqual(args.max_tokens, 4096)
                    self.assertEqual(args.seed, 42)


if __name__ == "__main__":
    unittest.main(verbosity=2)
