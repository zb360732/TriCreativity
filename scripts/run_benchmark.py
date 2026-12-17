"""Print or explicitly execute the original benchmark/TCE runner commands."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("rat", "bats", "metaphor", "aut", "creative_math", "cs4", "neocoder", "transformation")
METHODS = ("direct", "tce", "generic_creativity", "structured_cot", "self_consistency", "self_refine", "tree_of_thought")


def validate_live_config(config, *, judges=False):
    entries = config.get("models") if isinstance(config, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("Configuration requires a nonempty models list")
    identifiers = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each model configuration must be an object")
        ident = str(entry.get("model_id") or entry.get("model") or "").strip()
        endpoint = str(entry.get("api_url") or "").strip()
        if not ident or "YOUR_" in ident or not endpoint.startswith(("http://", "https://")):
            raise ValueError("Configure an actual model ID and HTTP(S) endpoint before live evaluation")
        identifiers.append(ident)
    if judges and (len(identifiers) != 3 or len(set(identifiers)) != 3):
        raise ValueError("The paper protocol requires exactly three distinct judge model IDs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="transformation")
    parser.add_argument("--method", choices=METHODS, default="direct")
    parser.add_argument("--models", type=Path, default=ROOT / "configs/models.local.json")
    parser.add_argument("--judges", type=Path, default=ROOT / "configs/judges.local.json")
    parser.add_argument("--limit", default="2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--command-json", action="store_true", help="Print the planned command as JSON for offline validation")
    parser.add_argument("--execute", action="store_true", help="Actually run the command; may incur API charges")
    args = parser.parse_args()
    models, judges = args.models.resolve(), args.judges.resolve()
    extra = {}
    if args.task in {"creative_math", "cs4", "transformation"}:
        extra = {"evaluation_mode": "llm_judge" if args.task == "transformation" else "full", "judge_temperature": 0.2, "judge_max_tokens": 4096, "judge_config_path": str(judges)}
    if args.task == "transformation":
        extra["prompt_catalog_path"] = str(ROOT / "evalscope/run/transformation_judge_prompt_experiments/prompt_catalog_strict_v10_psych_hard_no_completion_gate.json")
    dataset_args = json.dumps({args.task: {"extra_params": extra}})
    common = ["--models-json", str(models), "--limit", args.limit, "--seed", str(args.seed), "--max-tokens", str(args.max_tokens), "--temperature", str(args.temperature), "--work-dir", str(ROOT / "outputs"), "--run-name", args.run_name or f"{args.task}_{args.method}", "--max-parallel", "1", "--eval-batch-size", "1", "--judge-worker-num", "1", "--dataset-args", dataset_args]
    if args.method == "direct":
        command = [sys.executable, str(ROOT / "evalscope/run/run_parallel_eval.py"), "--datasets", args.task, *common]
    else:
        driver = "run_adaptive_eval.py" if args.method == "tce" else "run_combination_validation.py"
        method_args = ["--triskill-method", "triskill_full"] if args.method == "tce" else ["--baseline-method", args.method]
        command = [sys.executable, str(ROOT / "enhance" / driver), "--tasks", args.task, "--skip-direct", *method_args, "--judge-config", str(judges), *common]
    if args.command_json:
        print(json.dumps(command))
    else:
        print("Command (display only unless --execute is supplied):")
        print(subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command))
    if not args.execute:
        return 0
    if not models.is_file() or not judges.is_file():
        parser.error("Create local configs with scripts/make_local_config.py, then configure endpoints and environment credentials.")
    for config_path in (models, judges):
        try:
            config = json.loads(config_path.read_text(encoding="utf-8-sig"))
            validate_live_config(config, judges=config_path == judges)
        except (ValueError, TypeError) as exc:
            parser.error(str(exc))
    env = dict(os.environ)
    env["EVALSCOPE_JUDGE_CONFIG"] = str(judges)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "enhance"), str(ROOT / "evalscope"), env.get("PYTHONPATH", "")])
    return subprocess.call(command, cwd=ROOT / "evalscope", env=env)


if __name__ == "__main__":
    raise SystemExit(main())
