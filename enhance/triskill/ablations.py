"""Ablation prompt variants for TriSkill experiments."""

from __future__ import annotations


ABLATIONS: dict[str, str] = {
    "direct": "Use the original benchmark prompt without TriSkill instructions.",
    "generic_creativity_prompt": "Add a generic instruction to be creative and think outside the box.",
    "cot_structured": "Use generic structured reasoning without level-specific creativity workflows.",
    "high_temperature": "Use the original prompt with a higher generation temperature.",
    "multi_sample": "Sample multiple direct answers and select one without TriSkill skills.",
    "self_refine": "Draft, critique, and revise without definition-guided skill routing.",
    "triskill_full": "Use the full TriSkill workflow and metric-conditioned skills.",
    "triskill_level_only": "Use only the creativity-level workflow, without metric-conditioned skills.",
    "triskill_metric_only": "Use metric-conditioned skills without enforcing workflow order.",
    "triskill_without_verifier": "Remove verification, appropriateness, and residue-audit skills.",
    "triskill_wrong_skill_assignment": "Use deliberately mismatched skills for diagnostic experiments.",
    "triskill_length_matched": "Control final answer length to match TriSkill output.",
    "direct_long": "Use direct prompting but request a length comparable to TriSkill.",
    "budget_matched": "Match call or token budget without using TriSkill workflows.",
}


VERIFIER_SKILLS = {
    "combination_verification",
    "lexical_validity_check",
    "constraint_preservation",
    "feasibility_evaluation",
    "coherence_check",
    "execution_verification",
    "residue_audit",
    "goal_coverage_verification",
}


# ---------------------------------------------------------------------------
# Leave-One-Out (LOO) operator-ablation families.
#
# Each entry maps a LOO method name to the set of atomic skills that variant
# removes from the task's TriSkill chain; all other skills stay in place. The
# executor is robust to arbitrary skill subsets (see triskill_wrong_skill_assignment,
# which keeps only 3 skills), so removing a family degrades rather than crashes.
#
# output_normalization is intentionally NEVER ablated: it is the format-contract
# / final-answer extractor, not a creativity operator, so it stays in every
# variant (paper Method note). Families are grouped by Boden tier:
#   - shared (combinational + exploratory) operators: 8 families
#   - transformational-tier operators: 3 families (T1/T2/T3)
# A family is a no-op on a task whose chain does not contain its skills.
# ---------------------------------------------------------------------------
LOO_SKILL_GROUPS: dict[str, set[str]] = {
    # --- shared / combinational + exploratory operators ---
    "triskill_loo_constraint": {"constraint_space_mapping", "constraint_preservation"},
    "triskill_loo_unit_extraction": {"unit_extraction"},
    "triskill_loo_candidate_gen": {"candidate_recombination", "candidate_generation"},
    "triskill_loo_exploration": {"exploration_axis_expansion", "coverage_balancing"},
    "triskill_loo_verifier": set(VERIFIER_SKILLS),
    "triskill_loo_novelty": {"novelty_transformation"},
    "triskill_loo_selection": {"portfolio_selection", "diversity_filtering", "semantic_deduplication"},
    "triskill_loo_relation_abstraction": {"relation_property_abstraction"},
    # --- transformational-tier operators ---
    "triskill_loo_rule_extraction": {"rule_change_extraction", "legacy_assumption_mapping"},
    "triskill_loo_breakage_analysis": {"breakage_propagation", "primitive_induction"},
    "triskill_loo_reconstruction": {
        "system_reconstruction",
        "performance_reanchoring",
        "norm_interface_establishment",
    },
}


def loo_method_names() -> list[str]:
    """Stable list of all Leave-One-Out ablation method names."""
    return list(LOO_SKILL_GROUPS.keys())


def apply_ablation_to_skill_names(skill_names: list[str], method: str) -> list[str]:
    if method == "triskill_without_verifier":
        return [name for name in skill_names if name not in VERIFIER_SKILLS]
    if method == "triskill_wrong_skill_assignment":
        return ["unit_extraction", "novelty_transformation", "output_normalization"]
    if method in LOO_SKILL_GROUPS:
        removed = LOO_SKILL_GROUPS[method]
        return [name for name in skill_names if name not in removed]
    return skill_names
