#!/usr/bin/env python3
"""Run evalscope's parallel evaluator with an explicit judge config path.

This wrapper keeps evalscope source untouched.  It loads the original
``evalscope/run/run_parallel_eval.py`` module, then redirects the judge-config
lookups used by the runner and benchmark adapters to a user-provided JSON file.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EVALSCOPE_DIR = ROOT / "evalscope"
RUN_PARALLEL_PATH = EVALSCOPE_DIR / "run/run_parallel_eval.py"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--judge-config", required=True)
    parser.add_argument(
        "--judge-models",
        default="",
        help="Optional comma-separated judge model/name filter applied to the config, preserving config order.",
    )
    known, remaining = parser.parse_known_args(argv)
    judge_config = Path(known.judge_config).expanduser().resolve()
    if not judge_config.exists():
        raise FileNotFoundError(f"Judge config not found: {judge_config}")
    # Export the chosen judge config via env so it survives into multiprocessing-spawn
    # worker processes (which re-import the benchmark adapters fresh and would otherwise
    # fall back to the hardcoded default run/llm_judge.json). The adapters read this.
    os.environ["EVALSCOPE_JUDGE_CONFIG"] = str(judge_config)
    judge_model_filter = _parse_csv(known.judge_models)

    sys.path.insert(0, str(EVALSCOPE_DIR))
    _patch_judge_timeout()
    module = _load_run_parallel_eval()
    _patch_runner_judge_loader(module, judge_config, judge_model_filter)
    _patch_adapter_judge_paths(judge_config, judge_model_filter)
    return int(module.main(remaining))


def _patch_judge_timeout(default_timeout: float = 600.0) -> None:
    """Inject a default request timeout into every LLMJudge.

    Some adapters (notably cs4) construct ``LLMJudge`` with a generation_config
    of only ``{temperature, max_tokens}``, leaving ``GenerateConfig.timeout`` at
    its ``None`` default. A stalled judge HTTP connection (stale socket) then
    hangs the judge worker thread forever instead of timing out + retrying.
    This wrapper-side patch fills a finite timeout when one is absent, so a hung
    connection raises and is retried rather than blocking the whole review.
    Enhance-side only; evalscope source is untouched (CLAUDE.md rule #1).
    """
    try:
        env_to = os.environ.get("EVALSCOPE_JUDGE_TIMEOUT")
        to = float(env_to) if env_to else default_timeout
    except Exception:
        to = default_timeout
    try:
        from evalscope.metrics import llm_judge as _lj
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[judge-timeout-patch] skipped (import failed): {exc}")
        return
    Judge = getattr(_lj, "LLMJudge", None)
    if Judge is None or getattr(Judge, "_timeout_patched", False):
        return
    _orig_init = Judge.__init__

    def _init(self, *args, **kwargs):
        gc = kwargs.get("generation_config")
        if isinstance(gc, dict):
            if "timeout" not in gc or gc.get("timeout") is None:
                gc = dict(gc)
                gc["timeout"] = to
                kwargs["generation_config"] = gc
        elif gc is None:
            kwargs["generation_config"] = {"temperature": 0.0, "max_tokens": 4096, "timeout": to}
        return _orig_init(self, *args, **kwargs)

    Judge.__init__ = _init
    Judge._timeout_patched = True
    print(f"[judge-timeout-patch] LLMJudge default timeout = {to}s")


def _load_run_parallel_eval() -> Any:
    # Use the runner's real module name so multiprocessing-spawn workers
    # (Windows) can re-import it during pickling. Loading it via a synthetic
    # name (e.g. "enhance_evalscope_run_parallel_eval") makes worker pickles
    # unimportable in spawn children.
    run_dir = RUN_PARALLEL_PATH.parent
    if str(run_dir) not in sys.path:
        sys.path.insert(0, str(run_dir))
    real_name = "run_parallel_eval"
    if real_name in sys.modules:
        return sys.modules[real_name]
    spec = importlib.util.spec_from_file_location(real_name, RUN_PARALLEL_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load evalscope runner: {RUN_PARALLEL_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[real_name] = module
    spec.loader.exec_module(module)
    return module


def _parse_csv(value: str) -> set[str]:
    return {item.strip() for item in str(value or "").split(",") if item.strip()}


def _filter_judge_entries(models: list[dict[str, Any]], wanted: set[str]) -> list[dict[str, Any]]:
    if not wanted:
        return models
    selected = [
        entry
        for entry in models
        if str(entry.get("name") or "").strip() in wanted or str(entry.get("model") or "").strip() in wanted
    ]
    found = {
        str(entry.get("name") or "").strip()
        for entry in selected
    } | {
        str(entry.get("model") or "").strip()
        for entry in selected
    }
    missing = sorted(wanted - found)
    if missing:
        raise ValueError(f"Judge model filter did not match config entries: {missing}")
    return selected


def _load_judge_entries(judge_config: Path, judge_model_filter: set[str]) -> list[dict[str, Any]]:
    data = json.loads(judge_config.read_text(encoding="utf-8"))
    models = data.get("models", [])
    if not models:
        raise ValueError(f"No judge models found in {judge_config}")
    return _filter_judge_entries(models, judge_model_filter)


def _patch_runner_judge_loader(module: Any, judge_config: Path, judge_model_filter: set[str]) -> None:
    def _load_default_judge_model_args_list(max_tokens: int) -> list[dict[str, Any]]:
        models = _load_judge_entries(judge_config, judge_model_filter)
        return [_judge_model_args(entry, max_tokens=max_tokens) for entry in models]

    def _load_default_judge_model_args(max_tokens: int) -> dict[str, Any]:
        return _load_default_judge_model_args_list(max_tokens=max_tokens)[0]

    module._load_default_judge_model_args_list = _load_default_judge_model_args_list
    module._load_default_judge_model_args = _load_default_judge_model_args


def _judge_model_args(entry: dict[str, Any], max_tokens: int) -> dict[str, Any]:
    api_key = str(_resolve_env(entry.get("api_key", "EMPTY")))
    api_key_env = entry.get("api_key_env")
    if api_key_env:
        api_key = os.getenv(str(api_key_env), api_key)
    if api_key in {"", "YOUR_API_KEY"}:
        api_key = os.getenv("EVALSCOPE_API_KEY", api_key)
    if api_key in {"", "YOUR_API_KEY"}:
        api_key = os.getenv("OPENAI_API_KEY", api_key)
    return {
        "api_url": str(_resolve_env(entry.get("api_url"))),
        "api_key": api_key,
        "model_id": str(_resolve_env(entry.get("model"))),
        "generation_config": {"temperature": 0.0, "max_tokens": max_tokens},
    }


def _resolve_env(value: Any) -> Any:
    return os.path.expandvars(value) if isinstance(value, str) else value


def _patch_adapter_judge_paths(judge_config: Path, judge_model_filter: set[str]) -> None:
    if judge_model_filter:
        filtered_config = _write_filtered_judge_config(judge_config, judge_model_filter)
    else:
        filtered_config = judge_config
    module_names = [
        "evalscope.benchmarks.aut.aut_adapter",
        "evalscope.benchmarks.creative_math.creative_math_adapter",
        "evalscope.benchmarks.cs4.cs4_adapter",
        "evalscope.benchmarks.transformation.transformation_adapter",
    ]
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        if hasattr(module, "_DEFAULT_JUDGE_CONFIG_PATH"):
            setattr(module, "_DEFAULT_JUDGE_CONFIG_PATH", filtered_config)


def _write_filtered_judge_config(judge_config: Path, judge_model_filter: set[str]) -> Path:
    data = json.loads(judge_config.read_text(encoding="utf-8"))
    data["models"] = _load_judge_entries(judge_config, judge_model_filter)
    out_dir = Path(tempfile.gettempdir()) / "benchmark_runtime_judge_configs"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "_".join(sorted(item.replace("/", "_").replace(":", "_") for item in judge_model_filter))
    out_path = out_dir / f"{judge_config.stem}_{slug}.json"
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
