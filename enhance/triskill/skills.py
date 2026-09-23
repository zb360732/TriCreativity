"""Skill registry for TriSkill prompt composition."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Skill:
    name: str
    metrics: tuple[str, ...]
    instruction: str


OUTPUT_NORMALIZATION_INSTRUCTION = (
    "Normalize the selected answer to the benchmark adapter's exact final format. "
    "Do not include explanations, hidden artifacts, candidate pools, or validation notes in the final answer."
)


SKILLS: dict[str, Skill] = {
    "unit_extraction": Skill(
        name="unit_extraction",
        metrics=("semantic_diversity", "relation_validity", "associative_bridge", "metaphorical_fit", "constraint_satisfaction"),
        instruction=(
            "Extract the visible units that can be recombined: words, concepts, entities, properties, relations, "
            "contexts, constraints, and required output fields. This is an ANALYSIS step only. "
            "Your JSON MUST contain an `affordances` object mapping EACH given unit to a SHORT list of its strongest "
            "common compounds/phrases/affixes/associations. Keep it COMPACT: AT MOST 6 items per unit, each a single "
            "word or 2-word phrase (never a sentence). Compactness is mandatory — an over-long list overflows the "
            "response budget and corrupts the JSON. "
            "Do NOT output a final answer field (no bare {\"word\": ...} / {\"target\": ...}) — that is invalid for "
            "this step; only enumerate the units and their affordances for downstream recombination."
        ),
    ),
    "relation_property_abstraction": Skill(
        name="relation_property_abstraction",
        metrics=("relation_validity", "associative_bridge", "metaphorical_fit", "semantic_diversity"),
        instruction=(
            "Abstract the relation, property, role, or semantic axis connecting the extracted units before generating "
            "new combinations."
        ),
    ),
    "candidate_recombination": Skill(
        name="candidate_recombination",
        metrics=("semantic_diversity", "relation_validity", "associative_bridge", "metaphorical_fit", "fluency"),
        instruction=(
            "Generate a candidate pool by explicit, COMPACT step-by-step reasoning — do NOT snap to a single guess "
            "(the grader audits whether the reasoning was shown), but keep every list SHORT so the JSON does not "
            "overflow the response budget and get cut off (truncated JSON is the #1 cause of wrong answers here). "
            "When the answer is one item that must jointly satisfy several given units (one word linking all clues, "
            "completing an analogy, etc.), run exactly this procedure under a `reasoning` field:\n"
            "  Step 1: for EACH given unit/clue SEPARATELY, list AT MOST 6 real, common words that form a well-known "
            "compound/phrase/idiom WITH it — TRY BOTH ORDERS (word+unit AND unit+word), e.g. for 'mobile': snowmobile, "
            "automobile, mobile home; for 'note': banknote, notebook, keynote. Always include the single MOST OBVIOUS "
            "bridge for that unit.\n"
            "  Step 2: collect the words appearing in TWO OR MORE of the per-unit lists.\n"
            "  Step 3: for each, verify it forms a REAL, common expression with EVERY unit (both orders). Be honest: do "
            "NOT accept a pairing you are unsure is a real word/phrase (fabricated pairings like 'river book' are the "
            "main error source).\n"
            "  Step 4: keep the words that survive for ALL units.\n"
            "The bridge answer is ALWAYS a NEW word — NEVER one of the given units/clues themselves. "
            "Your JSON MUST contain `reasoning` (the compact Step 1-4 working) and a `candidates` list (5-8 items, each "
            "annotated with its real compound for every unit). A bare {\"word\": ...} / {\"target\": ...} with no "
            "`reasoning` and no multi-item `candidates` is INVALID — fill the reasoning, never echo the previous step."
        ),
    ),
    "constraint_preservation": Skill(
        name="constraint_preservation",
        metrics=("lexical_validity", "format_validity", "appropriateness", "constraint_satisfaction", "execution_validity"),
        instruction=(
            "Preserve hard constraints after recombination: relation direction, entity type, part of speech, context, "
            "grammar, feasibility, execution requirements, and output schema. "
            "KEEP the answer that the verification step already selected — only fix its surface form (spelling, part of "
            "speech, schema). Do NOT substitute a different word or re-solve the task from scratch; only override the "
            "verified selection if it plainly violates a hard constraint, and then pick the best remaining VERIFIED "
            "candidate, not a fresh guess."
        ),
    ),
    "combination_verification": Skill(
        name="combination_verification",
        metrics=("relation_validity", "appropriateness"),
        instruction=(
            "Verify EXPLICITLY but COMPACTLY (keep the JSON short so it is not truncated). For EACH candidate in the "
            "pool, check it against EVERY required unit, TRYING BOTH ORDERS (candidate+unit AND unit+candidate), and "
            "record the real compound + pass/fail per unit (e.g. \"snow: snowflake pass, snowmobile pass, snow cone "
            "pass\"). Recognise reversed compounds (banknote = note+bank, snowmobile = mobile+snow). "
            "Be honest: a pairing only passes if it is a REAL common word/phrase — do NOT accept fabricated pairings. "
            "Reject any candidate that fails even one unit. Then set `selected_output` to the single candidate that "
            "passes ALL units (most common everyday one if several pass). "
            "CRITICAL: if NO candidate in the pool passes every unit, do NOT settle for a failing candidate — "
            "brainstorm 3-5 more obvious bridge words right here, verify those the same way, and select the first that "
            "passes all units. The answer is ALWAYS a NEW word, NEVER one of the given units/clues. Never put a "
            "candidate you marked as failing into selected_output."
        ),
    ),
    "lexical_validity_check": Skill(
        name="lexical_validity_check",
        metrics=("lexical_validity", "format_validity"),
        instruction=(
            "Check that final word answers are common, valid, non-proper words with the requested part of speech "
            "and exact output field."
        ),
    ),
    "diversity_filtering": Skill(
        name="diversity_filtering",
        metrics=("semantic_diversity", "flexibility"),
        instruction=(
            "Remove duplicates, near-synonyms, and same-category clusters; preserve candidates that cover distinct domains."
        ),
    ),
    "constraint_space_mapping": Skill(
        name="constraint_space_mapping",
        metrics=("appropriateness", "constraint_satisfaction"),
        instruction=(
            "Map the exploration space by separating hard constraints, soft preferences, forbidden outputs, output format, "
            "and degrees of creative freedom."
        ),
    ),
    "exploration_axis_expansion": Skill(
        name="exploration_axis_expansion",
        metrics=("flexibility", "novelty"),
        instruction=(
            "Explore different strategy axes such as conventional, minimal, cross-domain, reverse-assumption, "
            "mechanism-based, edge-case, aesthetic, algorithmic, social, physical, and symbolic."
        ),
    ),
    "candidate_generation": Skill(
        name="candidate_generation",
        metrics=("fluency", "flexibility"),
        instruction=(
            "Generate multiple distinct candidates from different strategies before selecting a final answer."
        ),
    ),
    "semantic_deduplication": Skill(
        name="semantic_deduplication",
        metrics=("fluency", "flexibility"),
        instruction=(
            "Drop candidates that share the same mechanism or differ only in wording; keep structurally distinct ideas."
        ),
    ),
    "coverage_balancing": Skill(
        name="coverage_balancing",
        metrics=("flexibility",),
        instruction="Ensure final candidates cover different categories, mechanisms, or solution structures.",
    ),
    "novelty_transformation": Skill(
        name="novelty_transformation",
        metrics=("novelty",),
        instruction=(
            "Increase novelty by using uncommon but valid mechanisms, distant-domain combinations, or non-obvious perspectives; "
            "do not make the answer infeasible."
        ),
    ),
    "feasibility_evaluation": Skill(
        name="feasibility_evaluation",
        metrics=("appropriateness", "constraint_satisfaction"),
        instruction=(
            "Reject candidates that violate hard constraints, are irrelevant, infeasible, incoherent, or sacrifice correctness for novelty."
        ),
    ),
    "coherence_check": Skill(
        name="coherence_check",
        metrics=("coherence",),
        instruction="Check causal flow, consistency, completeness, and absence of contradictions before finalizing.",
    ),
    "execution_verification": Skill(
        name="execution_verification",
        metrics=("execution_validity",),
        instruction=(
            "For code or math, reason through executable or symbolic checks. Do not claim tests passed unless actual execution is available."
        ),
    ),
    "portfolio_selection": Skill(
        name="portfolio_selection",
        metrics=("novelty", "flexibility", "appropriateness", "correctness"),
        instruction=(
            "Select the final answer by prioritizing hard constraints and correctness, then novelty, flexibility, clarity, and format compliance."
        ),
    ),
    "rule_change_extraction": Skill(
        name="rule_change_extraction",
        metrics=("rule_utilization", "goal_coverage"),
        instruction="Parse changed rules and goals, and explicitly use them to guide reconstruction.",
    ),
    "legacy_assumption_mapping": Skill(
        name="legacy_assumption_mapping",
        metrics=("rule_utilization", "old_assumption_removal"),
        instruction="Identify old assumptions, mechanisms, interfaces, measurements, and language that the legacy system relied on.",
    ),
    "breakage_propagation": Skill(
        name="breakage_propagation",
        metrics=("system_reconstruction", "old_assumption_removal"),
        instruction="Trace how changed rules break legacy modules, interfaces, incentives, measurements, and coordination routines.",
    ),
    "primitive_induction": Skill(
        name="primitive_induction",
        metrics=("system_reconstruction", "novelty"),
        instruction="Introduce new primitives, variables, roles, interfaces, or validity conditions required by the new rule world.",
    ),
    "system_reconstruction": Skill(
        name="system_reconstruction",
        metrics=("system_reconstruction", "interface_coordination"),
        instruction="Rebuild the core architecture around the new primitives instead of patching the old system superficially.",
    ),
    "reconstruction_generation": Skill(
        name="reconstruction_generation",
        metrics=("novelty", "system_reconstruction", "appropriateness"),
        instruction=(
            "Produce ONE COMPLETE reconstruction answer (the full plan text, not analysis). Using the prior "
            "rule/assumption/breakage analysis, first commit to a single bold governing reframe of what the system "
            "fundamentally is, then write the complete reconstruction as a direct consequence of that reframe. Put "
            "the full answer text in selected_output."
        ),
    ),
    "performance_reanchoring": Skill(
        name="performance_reanchoring",
        metrics=("performance_restoration",),
        instruction="Explain how the rebuilt system restores key performance, reliability, throughput, safety, or interpretability goals.",
    ),
    "norm_interface_establishment": Skill(
        name="norm_interface_establishment",
        metrics=("norm_establishment", "cognitive_execution"),
        instruction="Define new standards, records, training language, validation procedures, and escalation norms.",
    ),
    "residue_audit": Skill(
        name="residue_audit",
        metrics=("old_assumption_removal",),
        instruction="Audit the answer for hidden reliance on old-world assumptions and revise those parts.",
    ),
    "goal_coverage_verification": Skill(
        name="goal_coverage_verification",
        metrics=("goal_coverage",),
        instruction="Verify that every stated goal is addressed by concrete mechanisms, not just mentioned.",
    ),
    "output_normalization": Skill(
        name="output_normalization",
        metrics=("format_validity",),
        instruction=OUTPUT_NORMALIZATION_INSTRUCTION,
    ),
}


WORKFLOW_SKILLS: dict[str, tuple[str, ...]] = {
    "combinational": (
        "unit_extraction",
        "relation_property_abstraction",
        "candidate_recombination",
        "constraint_preservation",
        "combination_verification",
        "lexical_validity_check",
        "diversity_filtering",
        "output_normalization",
        "portfolio_selection",
    ),
    "exploratory": (
        "constraint_space_mapping",
        "exploration_axis_expansion",
        "candidate_generation",
        "semantic_deduplication",
        "coverage_balancing",
        "novelty_transformation",
        "feasibility_evaluation",
        "coherence_check",
        "execution_verification",
        "portfolio_selection",
        "output_normalization",
    ),
    "transformational": (
        "rule_change_extraction",
        "legacy_assumption_mapping",
        "breakage_propagation",
        "primitive_induction",
        "system_reconstruction",
        "performance_reanchoring",
        "norm_interface_establishment",
        "residue_audit",
        "goal_coverage_verification",
        "portfolio_selection",
        "output_normalization",
    ),
}


TASK_SKILL_HINTS: dict[str, tuple[str, ...]] = {
    "dat": ("unit_extraction", "candidate_recombination", "diversity_filtering", "constraint_preservation"),
    "bats": ("unit_extraction", "relation_property_abstraction", "candidate_recombination", "combination_verification", "constraint_preservation"),
    "rat": ("unit_extraction", "relation_property_abstraction", "candidate_recombination", "combination_verification", "constraint_preservation"),
    "metaphor": ("unit_extraction", "relation_property_abstraction", "candidate_recombination", "combination_verification", "constraint_preservation"),
    "aut": (
        "constraint_space_mapping",
        "exploration_axis_expansion",
        "candidate_generation",
        "semantic_deduplication",
        "coverage_balancing",
        "novelty_transformation",
        "feasibility_evaluation",
    ),
    "creative_math": (
        "constraint_space_mapping",
        "exploration_axis_expansion",
        "novelty_transformation",
        "execution_verification",
        "feasibility_evaluation",
        "portfolio_selection",
    ),
    "cs4": (
        "constraint_space_mapping",
        "exploration_axis_expansion",
        "coverage_balancing",
        "novelty_transformation",
        "coherence_check",
        "feasibility_evaluation",
    ),
    "neocoder": (
        "constraint_space_mapping",
        "exploration_axis_expansion",
        "execution_verification",
        "feasibility_evaluation",
        "portfolio_selection",
    ),
    "transformation": (
        "rule_change_extraction",
        "legacy_assumption_mapping",
        "breakage_propagation",
        "primitive_induction",
        "system_reconstruction",
        "performance_reanchoring",
        "norm_interface_establishment",
        "residue_audit",
        "goal_coverage_verification",
    ),
}


def select_skills(
    task_name: str,
    level: str,
    canonical_metrics: tuple[str, ...],
    preferred_skill_names: tuple[str, ...] | list[str] = (),
) -> list[Skill]:
    """Select ordered skills from the task hints and canonical metrics."""

    metric_set = set(canonical_metrics)
    task_hints = tuple(preferred_skill_names) or TASK_SKILL_HINTS.get(task_name, ())
    candidate_names = list(task_hints)

    # For known benchmarks, keep the task-specific skill set tight.  Generic
    # metric overlap like relation_validity should not pull metaphor skills into
    # RAT or analogy skills into Metaphor.
    if task_hints:
        if "portfolio_selection" not in candidate_names and metric_set.intersection({"novelty", "appropriateness"}):
            candidate_names.append("portfolio_selection")
    else:
        for name in WORKFLOW_SKILLS.get(level, ()):
            skill = SKILLS[name]
            if metric_set.intersection(skill.metrics):
                candidate_names.append(name)

    candidate_names = [name for name in candidate_names if name != "output_normalization"]
    selected: list[Skill] = []
    seen: set[str] = set()
    for name in candidate_names:
        if name in SKILLS and name not in seen:
            selected.append(SKILLS[name])
            seen.add(name)
    selected.append(SKILLS["output_normalization"])
    return selected
