"""Check runtime judge builders against the paper snapshot, with no model API calls."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "tests/fixtures/paper_judge_prompts_v7.json"
CATALOG = ROOT / "evalscope/run/transformation_judge_prompt_experiments/prompt_catalog_strict_v10_psych_hard_no_completion_gate.json"
BENCHMARKS = ROOT / "evalscope/evalscope/benchmarks"
TRANSFORMATION = BENCHMARKS / "transformation/transformation_adapter.py"
TEMPLATE_KEYS = (
    "creative_math.correctness", "creative_math.coarse_novelty", "creative_math.fine_novelty",
    "cs4.constraint_satisfaction", "cs4.quality", "cs4.novelty",
    "transformation.system", "transformation.user",
)
RUBRIC_KEYS = {
    "fluency": "fluency_score_rubric_psych_hard_v10",
    "flexibility": "flexibility_score_rubric_psych_hard_v10",
    "novelty": "novelty_score_rubric_strict_v10",
    "appropriateness": "appropriateness_score_rubric_strict_v10",
}


def normalized(text):
    """Ignore typesetting whitespace, retaining every word and punctuation mark."""
    return " ".join(text.split())


def extract_paper(path, include_rubrics=True):
    """Extract the scoring-prompt blocks and Transformation half-point anchors."""
    source = Path(path).read_text(encoding="utf-8")
    section = source.split(r"\label{sec:app-judge-prompts}", 1)[1].split(r"\label{sec:app-routing-prompts}", 1)[0]
    blocks = re.findall(r"\\begin\{verbatim\}\s*\n(.*?)\\end\{verbatim\}", section, re.S)
    if len(blocks) != len(TEMPLATE_KEYS):
        raise ValueError(f"Expected eight judge templates; found {len(blocks)}")
    templates = dict(zip(TEMPLATE_KEYS, (text.strip() for text in blocks)))
    rubrics = {}
    if include_rubrics:
        for dimension in RUBRIC_KEYS:
            heading = rf"\paragraph{{{dimension.title()} Anchors.}}"
            body = source.split(heading, 1)[1].split(r"\end{description}", 1)[0]
            anchors = re.findall(r"\\item\[\$([0-9.]+)\$\]\s*(.*?)(?=\\item\[|\Z)", body, re.S)
            if [float(score) for score, _ in anchors] != [i / 2 for i in range(11)]:
                raise ValueError(f"Incomplete half-point anchors for {dimension}")
            # TeX's -- is an en dash in prose; use a plain hyphen in the executable catalog.
            rubrics[dimension] = [f"{score} = {normalized(text).replace('--', '-')}" for score, text in anchors]
    return {"templates": templates, "rubrics": rubrics}


def load_source_nodes(path, names, namespace=None):
    """Execute selected actual builders without importing the heavyweight backend.

    Only explicitly named local source definitions are compiled. No networking,
    registration decorators, framework initialization, or model clients are loaded.
    """
    path = Path(path)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in tree.body:
        candidates = node.body if isinstance(node, ast.ClassDef) else [node]
        for candidate in candidates:
            if isinstance(candidate, (ast.FunctionDef, ast.AsyncFunctionDef)) and candidate.name in names:
                found.append(candidate)
    if {node.name for node in found} != set(names):
        raise ValueError(f"Missing requested builders: {set(names) - {n.name for n in found}}")
    env = {"__file__": str(path), "json": json, "hashlib": hashlib}
    env.update(namespace or {})
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *found], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), env)
    return env


def source_constant(path, name):
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing source constant: {name}")


def transformation_harness():
    entries = {entry["key"]: entry["content"] for entry in json.loads(CATALOG.read_text(encoding="utf-8"))["prompts"]}
    env = load_source_nodes(TRANSFORMATION, ["_build_judge_messages"], {
        "ChatMessageSystem": lambda **kwargs: SimpleNamespace(role="system", **kwargs),
        "ChatMessageUser": lambda **kwargs: SimpleNamespace(role="user", **kwargs),
    })
    instance = SimpleNamespace(
        use_judge_fluency_flexibility=True,
        _judge_system_prompt=entries["evaluation_llm_judge_system_v1"],
        _judge_user_template=entries["evaluation_llm_judge_user_template_v1"],
    )
    for dimension, key in RUBRIC_KEYS.items():
        setattr(instance, f"_{dimension}_score_rubric", entries[key].splitlines())
    instance._build_judge_messages = lambda item, answer: env["_build_judge_messages"](instance, item, answer)
    return instance


def expected_render(template, substitutions):
    # Replace slots once, preserving literal JSON braces and user-supplied braces.
    pattern = r"\{(" + "|".join(map(re.escape, substitutions)) + r")\}"
    return re.sub(pattern, lambda match: str(substitutions[match.group(1)]), template)


def check_alignment(paper=None, paper_zh=None):
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    expected = snapshot["templates"]
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    entries = {entry["key"]: entry["content"] for entry in catalog["prompts"]}
    assert catalog["version"] == snapshot["protocol_id"], "Catalog protocol version differs"
    checks = []
    if paper:
        current = extract_paper(paper)
        for key in TEMPLATE_KEYS:
            assert normalized(current["templates"][key]) == normalized(expected[key]), key
        assert current["rubrics"] == snapshot["rubrics"], "Paper anchor drift"
        checks.append("English paper: eight templates and 44 half-point anchors")
    if paper_zh:
        current = extract_paper(paper_zh, include_rubrics=False)
        for key in TEMPLATE_KEYS:
            assert normalized(current["templates"][key]) == normalized(expected[key]), ("Chinese paper", key)
        checks.append("Chinese paper: eight executable English templates")

    names = ["load_correctness_evaluation_prompt", "load_coarse_grained_novelty_evaluation_prompt", "load_fine_grained_novelty_evaluation_prompt"]
    math = load_source_nodes(BENCHMARKS / "creative_math/creative_math_adapter.py", names)
    solutions = ["VISIBLE_A {literal}", "VISIBLE_B", "HELD_OUT_C"]
    visible = "Solution 1:\n" + solutions[0] + "\n\nSolution 2:\n" + solutions[1]
    for key, function, args, references in [
        ("creative_math.correctness", names[0], ("PROBLEM {x}", solutions, "ANSWER {y}"), visible),
        ("creative_math.coarse_novelty", names[1], ("PROBLEM {x}", solutions, 2, "ANSWER {y}"), visible),
        ("creative_math.fine_novelty", names[2], ("PROBLEM {x}", solutions, 2, "ANSWER {y}"), "Solution 1:\n" + solutions[2]),
    ]:
        rendered = expected_render(expected[key], {"problem": "PROBLEM {x}", "reference_solutions": references, "new_solution": "ANSWER {y}"})
        assert normalized(math[function](*args)) == normalized(rendered), key
        checks.append(key)

    names = ["_build_constraint_satisfaction_prompt", "_build_quality_evaluation_prompt", "_build_novelty_evaluation_prompt"]
    cs4 = load_source_nodes(BENCHMARKS / "cs4/cs4_adapter.py", names)
    slots = {"story": "STORY {literal}", "instruction": "INSTRUCTION", "constraints": "1. A\n2. B", "num_constraints": 2}
    for key, function, args in [
        ("cs4.constraint_satisfaction", names[0], (None, slots["story"], slots["constraints"], 2)),
        ("cs4.quality", names[1], (None, slots["story"], slots["instruction"], slots["constraints"])),
        ("cs4.novelty", names[2], (None, slots["story"], slots["instruction"], slots["constraints"])),
    ]:
        assert normalized(cs4[function](*args)) == normalized(expected_render(expected[key], slots)), key
        checks.append(key)

    for key, catalog_key in [("transformation.system", "evaluation_llm_judge_system_v1"), ("transformation.user", "evaluation_llm_judge_user_template_v1")]:
        assert normalized(entries[catalog_key]) == normalized(expected[key]), key
        checks.append(key)
    for dimension, key in RUBRIC_KEYS.items():
        anchors = entries[key].splitlines()
        assert anchors == snapshot["rubrics"][dimension], (dimension, "catalog")
        assert source_constant(TRANSFORMATION, f"{dimension.upper()}_SCORE_RUBRIC") == anchors, (dimension, "fallback")
        checks.append(f"{dimension}: 11 catalog and fallback anchors")

    instance = transformation_harness()
    item = {"candidate_id": "SMOKE", "goals": [{"goal_id": "G1"}, {"goal_id": "G2"}], "changeable_rules": [{"rule_id": "R1"}, {"rule_id": "R2"}], "scenario_text": "A rule-world {literal}."}
    messages = instance._build_judge_messages(item, "MODEL ANSWER {literal}")
    assert [msg.role for msg in messages] == ["system", "user"]
    assert messages[0].content == entries["evaluation_llm_judge_system_v1"]
    user = messages[1].content
    for placeholder in re.findall(r"\{([a-z_]+)\}", expected["transformation.user"]):
        assert "{" + placeholder + "}" not in user, placeholder
    assert "MODEL ANSWER {literal}" in user
    for dimension in RUBRIC_KEYS:
        assert "\n".join("- " + line for line in snapshot["rubrics"][dimension]) in user
    json_shape, rest = user.split("Return exactly this JSON shape:\n", 1)[1].split("\n\nJSON Schema:\n", 1)
    shape = json.loads(json_shape)
    schema = json.loads(rest.split("\n\nOutput constraints:", 1)[0])
    assert set(shape) == set(schema["required"]) == set(schema["properties"])
    assert schema["additionalProperties"] is False
    assert schema["properties"]["goal_coverage"]["required"] == ["G1", "G2"]
    assert schema["properties"]["rule_compatibility"]["required"] == ["R1", "R2"]
    for dimension in RUBRIC_KEYS:
        assert schema["properties"][f"{dimension}_score"]["enum"] == [i / 2 for i in range(11)]
    checks.append("Actual Transformation builder: messages, expanded rubrics, slots, JSON shape/schema")

    transform_source = TRANSFORMATION.read_text(encoding="utf-8")
    assert CATALOG.name in transform_source
    assert CATALOG.name in (ROOT / "scripts/run_benchmark.py").read_text(encoding="utf-8")
    assert "params.get('disable_completion_gate', True)" in transform_source
    assert "params.get('use_judge_fluency_flexibility', True)" in transform_source
    for dimension, key in RUBRIC_KEYS.items():
        assert source_constant(TRANSFORMATION, f"_DEFAULT_{dimension.upper()}_RUBRIC_KEY") == key
    checks.append("Adapter and launcher defaults use the aligned catalog and independent scoring")
    return {"protocol_id": snapshot["protocol_id"], "passed_checks": len(checks), "checks": checks, "live_api_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, help="Optional English main TeX for a fresh source comparison")
    parser.add_argument("--paper-zh", type=Path, help="Optional Chinese main TeX; checks its executable English templates")
    args = parser.parse_args()
    try:
        print(json.dumps(check_alignment(args.paper, args.paper_zh), ensure_ascii=False, indent=2))
    except (AssertionError, ValueError, KeyError, IndexError) as exc:
        print(f"Judge prompt alignment failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
