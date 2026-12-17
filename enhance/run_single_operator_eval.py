"""Single-operator (leave-one-in) TriSkill eval driver.

Forces the workflow chain to ``direct_seed -> <operator> -> output_normalization``
for one named operator, to measure that operator's STANDALONE contribution
(the leave-one-in complement of the leave-one-out ablations in ablations.py).
output_normalization is always kept (format contract); the per-task direct_seed
runs automatically inside WorkflowExecutor.execute.

Usage (all run_combination_validation flags forwarded verbatim; plus --operator NAME):
  python enhance/run_single_operator_eval.py --operator novelty_transformation \
      --models-json outputs/qwen35_9b_only_models.json --tasks creative_math \
      --limit 5 --work-dir ... --run-name ... --triskill-method triskill_full \
      --skip-direct --judge-config ... [other flags]
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace

_ENHANCE = os.path.dirname(os.path.abspath(__file__))
if _ENHANCE not in sys.path:
    sys.path.insert(0, _ENHANCE)

import run_combination_validation as rcv  # noqa: E402
from triskill.executor import WorkflowExecutor  # noqa: E402
from triskill.profiles import profile_task  # noqa: E402
from triskill.skills import SKILLS  # noqa: E402

_MANDATORY_LAST = "output_normalization"
_OP: str | None = None


def _parse_operator_arg(argv: list[str]) -> tuple[str | None, list[str]]:
    op: str | None = None
    out: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--operator":
            if i + 1 < len(argv):
                op = argv[i + 1]
                i += 2
                continue
            i += 1
            continue
        if a.startswith("--operator="):
            op = a.split("=", 1)[1]
            i += 1
            continue
        out.append(a)
        i += 1
    return op, out


def _single_op_run_triskill(task_name, item, llm, method="triskill_full", generation_temperature=None, max_tokens=None):
    chain = [_MANDATORY_LAST] if _OP == _MANDATORY_LAST else [_OP, _MANDATORY_LAST]
    prof = replace(profile_task(task_name), skills=tuple(chain))
    executor = WorkflowExecutor(prof)
    # Bypass select_skills() augmentation (it auto-injects portfolio_selection for
    # novelty/appropriateness tasks and always appends output_normalization), which
    # would contaminate a leave-one-in measurement. Force the EXACT chain.
    executor.enhancer.skills = [SKILLS[name] for name in chain if name in SKILLS]
    artifact = executor.execute(
        item,
        llm=llm,
        method="triskill_full",
        generation_temperature=generation_temperature,
        max_tokens=max_tokens,
    )
    artifact["single_operator"] = {"operator": _OP, "chain": chain}
    return artifact


def main() -> int:
    global _OP
    _OP, remaining = _parse_operator_arg(sys.argv)
    if not _OP:
        print("ERROR: --operator <name> is required for single-operator (leave-one-in) eval")
        return 2
    sys.argv = remaining
    print(f"[SINGLE-OP] forcing chain = direct_seed -> {_OP} -> {_MANDATORY_LAST}")
    rcv.run_triskill = _single_op_run_triskill  # rebind module global used by the generation path
    return rcv.main()


if __name__ == "__main__":
    raise SystemExit(main())
