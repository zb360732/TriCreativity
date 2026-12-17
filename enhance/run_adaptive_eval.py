"""Non-invasive adaptive-routing evaluation driver.

Runs the EXISTING run_combination_validation pipeline (identical generation cache +
review/scoring) but monkeypatches the TriSkill execution step so that, per sample, the
operator chain is chosen by the two-level adaptive router (tier per task, operators per
sample) instead of the static profile chain.

ZERO edits to any existing source file: this driver only rebinds the module global
``run_combination_validation.run_triskill`` at runtime in its own process.

Usage (same flags as run_combination_validation, forwarded verbatim):
  python enhance/run_adaptive_eval.py --models-json ... --tasks dat,bats,rat,metaphor \
      --limit 5 --work-dir ... --run-name adaptive_test --judge-config ... [other flags]
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace

_ENHANCE = os.path.dirname(os.path.abspath(__file__))
if _ENHANCE not in sys.path:
    sys.path.insert(0, _ENHANCE)

import run_combination_validation as rcv  # noqa: E402
from triskill.adaptive_router import classify_tier, route  # noqa: E402
from triskill.executor import WorkflowExecutor  # noqa: E402
from triskill.llm import track_llm, tracking_phase  # noqa: E402
from triskill.profiles import profile_task  # noqa: E402
from triskill.state import prompt_from_item  # noqa: E402

_orig_run_triskill = rcv.run_triskill
_TIER_CACHE: dict[str, str] = {}
_ROUTE_LOG: list[dict] = []


def _adaptive_run_triskill(task_name, item, llm, method="triskill_full", generation_temperature=None, max_tokens=None):
    llm = track_llm(llm)
    call_start = len(llm.records)
    # tier: classified once per task (per-task routing), cached across samples
    tier = _TIER_CACHE.get(task_name)
    tier_cache_hit = tier is not None
    if tier is None:
        with tracking_phase(llm, "task_routing"):
            cls = classify_tier(task_name, llm)
        tier = cls["tier"] or profile_task(task_name).creativity_level
        _TIER_CACHE[task_name] = tier
        print(f"[ADAPTIVE] {task_name} tier(per-task) = {tier}")

    # operators: routed per sample using this instance's actual prompt
    sample_text = ""
    try:
        sample_text = item.get("query") or prompt_from_item(item)
    except Exception:
        sample_text = str(item)[:1600]

    with tracking_phase(llm, "item_routing"):
        r = route(task_name, llm, sample_text=sample_text, tier=tier)
    routed_skills = tuple(r["ordered_full"])  # includes output_normalization (router fallback guarantees non-empty)

    prof = replace(profile_task(task_name), skills=routed_skills)
    artifact = WorkflowExecutor(prof).execute(
        item,
        llm=llm,
        method="triskill_full",
        generation_temperature=generation_temperature,
        max_tokens=max_tokens,
    )
    # stamp routing decision into the artifact metadata (saved with the prediction)
    artifact["adaptive_routing"] = {
        "tier": tier,
        "selected": r["selected"],
        "ordered_full": list(routed_skills),
        "used_fallback": r.get("used_fallback", False),
        "task_profile_cache_hit": tier_cache_hit,
    }
    artifact["execution_num_llm_calls"] = artifact["num_llm_calls"]
    artifact["llm_call_accounting"] = llm.accounting(call_start)
    artifact["num_llm_calls"] = artifact["llm_call_accounting"]["logical_calls"]
    _ROUTE_LOG.append({"task": task_name, "tier": tier, "selected": r["selected"], "fallback": r.get("used_fallback")})
    print(f"[ADAPTIVE] {task_name} sample skills({len(r['selected'])}) = {r['selected']}"
          + ("  [FALLBACK->static]" if r.get("used_fallback") else ""))
    return artifact


def main() -> int:
    rcv.run_triskill = _adaptive_run_triskill  # rebind module global; _run_full_workflow uses this name
    try:
        rc = rcv.main()
    finally:
        # summary of routing decisions this run
        if _ROUTE_LOG:
            from collections import Counter
            print("\n[ADAPTIVE] routing summary:")
            by_task: dict[str, list] = {}
            for e in _ROUTE_LOG:
                by_task.setdefault(e["task"], []).append(tuple(e["selected"]))
            for t, sels in by_task.items():
                uniq = Counter(sels)
                print(f"  {t}: {len(sels)} samples, {len(uniq)} distinct chains; tier={_TIER_CACHE.get(t)}")
                for chain, n in uniq.most_common():
                    print(f"      x{n}: {list(chain)}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
