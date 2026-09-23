"""Two-stage LLM-driven adaptive operator routing for TriSkill (probe / candidate routing layer).

Stage 1 (tier classification): given a task's VISIBLE profile, the LLM classifies its
Boden creativity tier -> one of {combinational, exploratory, transformational}.

Stage 2 (within-tier operator selection): the LLM may ONLY select operators from the
pool that belongs to the classified tier, and orders them. This mirrors the Boden
taxonomy: you first decide what KIND of creativity the task needs, then compose only the
operators designed for that kind. It prevents cross-tier nonsense (e.g. pulling a
combinational extractor into an open-ended generation task).

`output_normalization` is a shared format-contract step, always appended last, never
"selected away".

Standalone module so it can be probed without touching the static TASK_PROFILE_CONFIGS path.
"""

from __future__ import annotations

from typing import Any

from .llm import LLM, call_llm_json
from .profiles import profile_task
from .skills import SKILLS

_MANDATORY_LAST = "output_normalization"

# Operator pools per Boden tier, derived from the static task chains.
# Each non-normalization operator belongs to exactly one tier.
TIER_POOLS: dict[str, list[str]] = {
    "combinational": [
        "unit_extraction",
        "relation_property_abstraction",
        "candidate_recombination",
        "combination_verification",
        "constraint_preservation",
        "diversity_filtering",
        "lexical_validity_check",
    ],
    "exploratory": [
        "constraint_space_mapping",
        "exploration_axis_expansion",
        "candidate_generation",
        "coverage_balancing",
        "novelty_transformation",
        "semantic_deduplication",
        "feasibility_evaluation",
        "execution_verification",
        "coherence_check",
        "portfolio_selection",
    ],
    "transformational": [
        "rule_change_extraction",
        "legacy_assumption_mapping",
        "breakage_propagation",
        "primitive_induction",
        "system_reconstruction",
        "performance_reanchoring",
        "norm_interface_establishment",
        "residue_audit",
        "goal_coverage_verification",
        # Terminal generation operator: produces the COMPLETE reconstruction answer last,
        # informed by all preceding analysis, so it is not overwritten by later analysis steps.
        "reconstruction_generation",
    ],
}

_TIERS = list(TIER_POOLS.keys())


def _profile_block(task_name: str) -> str:
    prof = profile_task(task_name)
    weights = prof.canonical_metric_weights or {}
    weight_str = ", ".join(f"{k}({v})" for k, v in weights.items()) or "-"
    schema_type = (prof.output_schema_spec or {}).get("type", "preserve_original")
    return (
        f"- task: {prof.task_name}\n"
        f"- evaluation metrics (raw): {', '.join(prof.raw_metrics) or '-'}\n"
        f"- canonical metrics + importance: {weight_str}\n"
        f"- output schema type: {schema_type}"
    )


def build_tier_prompt(task_name: str) -> str:
    return f"""You are the routing layer of a creativity-solving system. Classify the task into
exactly ONE Boden creativity tier. Decide from the OUTPUT SHAPE and the EVALUATION METRICS,
NOT from the surface domain (a math or coding task can still be exploratory).

Tier definitions and decision signals:

1) combinational — creativity = make a novel COMBINATION/association of familiar elements.
   - Output shape: ONE small fixed-format answer (a single word, a short word list, one target token).
   - Metrics are about the VALIDITY of one combination: semantic_distance/diversity, relation_validity,
     associative_bridge, metaphorical_fit, lexical_validity, format_validity.
   - Examples of the act: find the word linking three cues; pick the most distant words; complete an analogy.

2) exploratory — creativity = EXPLORE a conceptual space and PRODUCE MANY / DIVERSE / OPEN-ENDED outputs.
   - Output shape: open-ended and variable-length — many items, multiple distinct solution strategies,
     a full story, or a code program. NOT a single fixed token.
   - Metrics reward QUANTITY + DIVERSITY + NOVELTY of the exploration: fluency, flexibility, novelty,
     diversity, coherence, appropriateness, correctness/execution of open-ended solutions.
   - DECISION RULE: if the metrics include fluency / flexibility / novelty over an open-ended output
     (solution_text, story_text, code, a list of uses), it is EXPLORATORY — even if the domain is
     mathematics or programming. "Many diverse correct solution methods to one problem" = exploratory,
     NOT combinational.

3) transformational — creativity = the GOVERNING RULES of a system change, and you must REBUILD the
   system under the new rules.
   - Output shape: a reconstruction plan / redesign.
   - Metrics about rebuilding: rule utilization, system reconstruction, performance restoration,
     norm/interface establishment, removing old assumptions, goal coverage.

Task profile (visible information only):
{_profile_block(task_name)}

Reason step by step in the "reason" field (output shape? which metric family? domain is irrelevant),
then give the tier. Return compact JSON only:
{{"reason": "output shape + metric family that decides the tier", "tier": "combinational|exploratory|transformational"}}
""".strip()


def _sample_block(sample_text: str | None) -> str:
    if not sample_text:
        return ""
    s = " ".join(str(sample_text).split())
    if len(s) > 1600:
        s = s[:1600] + " ...[truncated]"
    return f"\nThis SPECIFIC instance to solve (choose operators tailored to THIS instance):\n{s}\n"


def build_selection_prompt(task_name: str, tier: str, sample_text: str | None = None, steer: str | None = None) -> str:
    pool = TIER_POOLS[tier]
    lines = []
    for name in pool:
        skill = SKILLS.get(name)
        metrics = ", ".join(skill.metrics) if skill and skill.metrics else "-"
        instr = " ".join(str(skill.instruction).split()) if skill else ""
        lines.append(f"- {name} | targets: {metrics} | {instr}")
    catalog = "\n".join(lines)
    prof = profile_task(task_name)
    weights = prof.canonical_metric_weights or {}
    weight_str = ", ".join(f"{k}({v})" for k, v in weights.items()) or "-"
    high_metrics = [k for k, v in weights.items() if str(v).lower() == "high"]
    high_str = ", ".join(high_metrics) or "(none flagged high)"
    if steer:
        objective_block = f"""Choose the operator chain to MAXIMIZE one objective: **{steer}**.
Prioritize operators whose `targets` include '{steer}'; you MAY trade off other dimensions to push
'{steer}' as high as possible. Keep the chain minimal but it MUST contain every operator that targets
'{steer}'. Do not pad with operators unrelated to '{steer}'."""
        procedure = f"""Selection procedure (follow exactly):
1. An operator is RELEVANT to the objective if '{steer}' appears in its `targets`.
2. You MUST select ALL operators relevant to '{steer}'.
3. Add a generation/seed operator if none of the relevant ones can produce candidates.
4. Drop everything else (other dimensions may regress — that is acceptable for this run)."""
    else:
        objective_block = """Choose the operator chain by METRIC COVERAGE, not by minimizing count: keep the chain as
short as possible WITHOUT leaving any high-importance metric uncovered."""
        procedure = """Selection procedure (follow exactly):
1. For each HIGH-importance metric, an operator "covers" it if that metric appears in the operator's `targets`.
2. You MUST select at least one operator covering each HIGH-importance metric. Never drop the
   primary operator that targets a high-importance metric just to shorten the chain
   (e.g. for associative/analogy/metaphor tasks, the operator targeting associative_bridge /
   relation_validity is load-bearing and must be kept).
2b. DEDICATED-DRIVER RULE: some metrics have ONE operator purpose-built to drive them; a breadth/
   selection operator that merely lists the metric in `targets` does NOT substitute. In particular,
   when 'novelty' is HIGH-importance, the dedicated `novelty_transformation` operator is the
   load-bearing novelty driver and MUST be included — exploration_axis_expansion and
   portfolio_selection list 'novelty' only incidentally and do NOT cover it.
3. After coverage is guaranteed, drop only operators that add nothing for THIS instance."""
    return f"""You are the routing layer. This task was classified as a {tier} creativity task.
{objective_block}

Task profile:
{_profile_block(task_name)}
- canonical metric importance: {weight_str}
- HIGH-importance metrics that MUST be covered: {high_str}
{_sample_block(sample_text)}
You may ONLY choose from this {tier} operator pool (exact names | the metrics each operator targets | what it does):
{catalog}

{procedure}

Rules:
- ORDERED list; execution order matters (extraction/mapping -> generation -> verification/selection).
- Exact names from the pool above only. Do NOT invent or borrow operators from other tiers.
- Do NOT include 'output_normalization' (appended automatically as the final step).

Return compact JSON only:
{{"ordered_skills": ["op1", "op2", ...], "reasoning": "one short clause per chosen operator, referencing this instance"}}
""".strip()


def classify_tier(task_name: str, llm: LLM, *, temperature: float = 0.0, max_tokens: int = 256) -> dict[str, Any]:
    parsed, raw = call_llm_json(llm, build_tier_prompt(task_name), temperature=temperature, max_tokens=max_tokens)
    tier = None
    reason = ""
    if isinstance(parsed, dict):
        t = str(parsed.get("tier", "")).strip().lower()
        if t in TIER_POOLS:
            tier = t
        reason = str(parsed.get("reason", ""))
    return {"tier": tier, "reason": reason, "parse_ok": parsed is not None, "raw": raw}


def select_within_tier(task_name: str, tier: str, llm: LLM, *, sample_text: str | None = None, steer: str | None = None, temperature: float = 0.2, max_tokens: int = 1400) -> dict[str, Any]:
    parsed, raw = call_llm_json(llm, build_selection_prompt(task_name, tier, sample_text, steer), temperature=temperature, max_tokens=max_tokens)
    pool = set(TIER_POOLS[tier])
    selected: list[str] = []
    reasoning = ""
    if isinstance(parsed, dict):
        raw_sel = parsed.get("ordered_skills") or parsed.get("skills") or parsed.get("selected") or []
        if isinstance(raw_sel, list):
            for item in raw_sel:
                name = item if isinstance(item, str) else (item.get("name") if isinstance(item, dict) else None)
                if name and name in pool and name not in selected:
                    selected.append(name)
        reasoning = str(parsed.get("reasoning", ""))
    return {"selected": selected, "reasoning": reasoning, "parse_ok": parsed is not None, "raw": raw}


def route(task_name: str, llm: LLM, *, sample_text: str | None = None, tier: str | None = None, steer: str | None = None, temperature: float = 0.2) -> dict[str, Any]:
    """Two-level route: tier is per-TASK (classify once, or pass cached `tier`), operators are
    per-SAMPLE when `sample_text` is given. Pass a precomputed `tier` to skip re-classification.
    `steer` (a metric name) makes the selector maximize that single dimension (controllability ablation)."""
    cls = None
    if tier is None:
        cls = classify_tier(task_name, llm)
        tier = cls["tier"]
        if tier is None:
            tier = profile_task(task_name).creativity_level
            tier = tier if tier in TIER_POOLS else "exploratory"
    sel = select_within_tier(task_name, tier, llm, sample_text=sample_text, steer=steer)
    selected = sel["selected"]
    # DEDICATED-DRIVER enforcement (mirrors the prompt's 2b rule, made deterministic): for a
    # HIGH-importance metric whose only purpose-built driver is a single operator, guarantee that
    # operator is present rather than relying on the LLM to not treat incidental `targets` listings
    # as coverage. Only active outside `steer` ablations (steer already forces all relevant ops).
    enforced_drivers: list[str] = []
    if not steer:
        prof = profile_task(task_name)
        weights = {k: str(v).lower() for k, v in (prof.canonical_metric_weights or {}).items()}
        pool = TIER_POOLS.get(tier, [])
        for metric, driver in (("novelty", "novelty_transformation"),):
            if weights.get(metric) == "high" and driver in pool and driver not in selected:
                # insert before the terminal selection op if present, else append
                insert_at = len(selected)
                for term in ("portfolio_selection",):
                    if term in selected:
                        insert_at = min(insert_at, selected.index(term))
                selected.insert(insert_at, driver)
                enforced_drivers.append(driver)
    used_fallback = False
    if not selected:
        # never run an empty chain: fall back to the task's static curated chain
        # (its creativity operators, minus output_normalization which we re-append).
        static = [s for s in profile_task(task_name).skills if s != _MANDATORY_LAST]
        # keep only operators valid for the used tier's pool when possible; else use static as-is
        pool = set(TIER_POOLS.get(tier, []))
        selected = [s for s in static if s in pool] or static
        used_fallback = True
    return {
        "task": task_name,
        "true_tier": profile_task(task_name).creativity_level,
        "classified_tier": (cls["tier"] if cls else tier),
        "used_tier": tier,
        "tier_reason": (cls["reason"] if cls else "(cached tier)"),
        "selected": selected,
        "ordered_full": selected + [_MANDATORY_LAST],
        "selection_reasoning": sel["reasoning"],
        "enforced_drivers": enforced_drivers,
        "used_fallback": used_fallback,
        "parse_ok": (cls["parse_ok"] if cls else True) and sel["parse_ok"],
    }
