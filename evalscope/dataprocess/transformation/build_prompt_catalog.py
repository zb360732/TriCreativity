#!/usr/bin/env python3
from pathlib import Path

from prompt_catalog import (
    DEFAULT_PROMPT_CATALOG_CSV,
    DEFAULT_PROMPT_CATALOG_JSON,
    DEFAULT_PROMPT_MD,
    extract_prompt_block,
    write_prompt_catalog,
)


HISTORICAL_PROFILE_BASELINE = (
    "Additional output language requirement:\n"
    "- Keep all JSON keys, enum values, slot names, domain names, subdomain names, "
    "and transformation type names exactly as specified in the schema.\n"
    "- Write all free-text fields in English, including scenario_title, "
    "scenario_text, goals[].text, changeable_rules[].text, system_scope, "
    "difficulty rationale if any, and historical_prototype summary.\n"
    "- Do not write Chinese prose unless it is part of the fixed file name or path."
)

HISTORICAL_PROFILE_QUALITY_V1 = (
    "Quality bar:\n"
    "- Prefer scenarios that feel like real operating systems with concrete modules, actors, "
    "documents, interfaces, or instruments, not abstract stories.\n"
    "- Make Rules 2-5 downstream consequences or migration constraints created by Rule 1, "
    "not decorative diversity fillers.\n"
    "- Prefer 3-4 transformation types when natural; use 5 only if every type is causally "
    "needed and clearly reflected in the system design.\n"
    "- Tie institutional and cognitive constraints to scenario-specific standards, "
    "training artifacts, vocabulary, legal forms, dashboards, manuals, or public workflows.\n"
    "- Use the most specific difficulty label from generation_catalog.json instead of defaulting "
    "to generic medium or hard."
)

HISTORICAL_PROFILE_QUALITY_V2 = (
    "Quality bar:\n"
    "- Build each item as a reconstruction challenge for a concrete operating system. Name "
    "specific modules, actor groups, documents, interfaces, measurement loops, or field operations.\n"
    "- Rule 1 should break the old equilibrium. Rules 2-5 must be causally downstream constraints "
    "that make rebuilding nontrivial. Do not add ornamental constraints just to maximize variety.\n"
    "- Prefer 3-4 transformation types when that yields a tighter causal chain. If the same benchmark "
    "works with 3 or 4 types, do not inflate it to 5. Use 5 only if all five are truly necessary and "
    "each one changes solver behavior in a meaningful way.\n"
    "- Make at least one downstream constraint about migration, compatibility, rollout sequencing, "
    "safety, verification, institutional coordination, or legacy terminology only when it is truly "
    "natural for the scenario.\n"
    "- Vary the surface form of titles and goals. Avoid repeatedly using the same title templates "
    "such as 'The Collapse of ...' or 'System-Wide Failure of ...', and avoid always opening goals "
    "with the same verb sequence unless it is the most natural wording.\n"
    "- Keep the title anchored to the core operating system and the historical rule change. A concrete "
    "local setting is allowed, but do not let a downstream anecdote overshadow the actual prototype.\n"
    "- Goals should test success, not restate the rules. At least one goal should include a concrete "
    "operational threshold, deadline, adoption criterion, safety bound, error bound, throughput target, "
    "or service-level target when the scenario naturally supports it.\n"
    "- Choose subdomains because they genuinely fit the system mechanics. Do not repeatedly fall back "
    "to generic institutional or language subdomains if a more precise one from the catalog fits better.\n"
    "- Use the most specific difficulty label from generation_catalog.json. Reserve medium for localized "
    "rebuild tasks, use hard for broad but manageable redesign, single_core_hard when the core rule is "
    "dominant, dual_constraint_hard when two strong downstream constraints dominate, and full_stack_hard "
    "when technical, interface, institutional, and cognitive layers all materially constrain the rebuild.\n"
    "- Internally check for causal coherence before output: old stable system -> failure symptoms -> "
    "misdiagnosis -> framework realization -> constraints that genuinely shape reconstruction."
)

HISTORICAL_FEWSHOT_ANTI_COPY = (
    "Few-shot anti-copy rule:\n"
    "- Learn structural quality and specificity from the examples, but do not copy their title pattern, "
    "fictional geography style, exact constraint families, wording cadence, or migration template unless "
    "the current prototype independently demands the same design."
)

RANDOM_PROFILE_BASELINE = (
    "Additional output language requirement:\n"
    "- Keep all JSON keys, enum values, slot names, domain names, subdomain names, "
    "and transformation type names exactly as specified in the schema.\n"
    "- Write all free-text fields in English, including scenario_title, scenario_text, "
    "goals[].text, changeable_rules[].text, and metadata.system_scope.\n"
    "- metadata.historical_prototype must be null.\n"
    "- Do not write Chinese prose unless it is part of a fixed file name or path."
)

RANDOM_PROFILE_QUALITY_V1 = (
    "Quality bar:\n"
    "- Prefer concrete operating systems with modules, actors, records, interfaces, and measurable failures.\n"
    "- Make Rules 2-5 downstream constraints created by Rule 1, not decorative diversity fillers.\n"
    "- Prefer 3-4 transformation types when natural; use 5 only if every type materially shapes the rebuild.\n"
    "- Keep the scenario benchmark-like, not literary."
)

RANDOM_PROFILE_QUALITY_V2 = (
    "Quality bar:\n"
    "- Build each item as a reconstruction challenge for a concrete operating system. Name specific modules, "
    "actor groups, documents, interfaces, measurement loops, or field operations.\n"
    "- Rule 1 should break the old equilibrium. Rules 2-5 must be causally downstream constraints that make "
    "rebuilding nontrivial. Do not add ornamental constraints just to maximize variety.\n"
    "- Prefer 3-4 transformation types when that yields a tighter causal chain. Use 5 only if all five are "
    "truly necessary and each one changes solver behavior in a meaningful way.\n"
    "- Make at least one downstream constraint about migration, compatibility, rollout sequencing, safety, "
    "verification, institutional coordination, or legacy terminology only when it is truly natural.\n"
    "- Vary the surface form of titles and goals. Avoid repeatedly using the same title templates such as "
    "'Rebuilding ...', 'When ...', or 'After ...' across sibling items unless the current item independently "
    "demands it.\n"
    "- Goals should test success, not restate the rules. At least one goal should include a concrete threshold, "
    "deadline, adoption criterion, safety bound, error bound, throughput target, or service-level target when natural.\n"
    "- Choose subdomains because they genuinely fit the system mechanics. Do not repeatedly fall back to generic "
    "institutional or language subdomains if a more precise one from the catalog fits better.\n"
    "- Use the most specific difficulty label from generation_catalog.json. Reserve dual_constraint_hard for items "
    "dominated by the core rule plus one major downstream constraint, and full_stack_hard only when technical, "
    "interface, institutional, and cognitive layers all materially constrain the rebuild.\n"
    "- Internally check for causal coherence before output: old stable system -> failure symptoms -> "
    "misdiagnosis -> framework realization -> constraints that genuinely shape reconstruction."
)

HISTORICAL_REFINEMENT_SYSTEM = (
    "You are revising a historical benchmark item for higher quality. Keep the JSON schema valid and return JSON only.\n"
    "- Preserve source_axiom_id, candidate_id, task_family, version, the five fixed rule slots, and the three fixed goal slots.\n"
    "- Preserve metadata.historical_prototype as a non-empty string.\n"
    "- Improve realism, causal coherence, and scenario specificity.\n"
    "- Remove decorative or overly generic constraints.\n"
    "- Reduce unnecessary transformation-type inflation; if one weakly justified type can be removed without hurting difficulty, remove it."
)

RANDOM_REFINEMENT_SYSTEM = (
    "You are revising a random synthetic benchmark item for higher quality. Keep the JSON schema valid and return JSON only.\n"
    "- Preserve source_axiom_id, candidate_id, task_family, version, the five fixed rule slots, and the three fixed goal slots.\n"
    "- Preserve the requested target domain and target subdomain if they were specified.\n"
    "- Preserve metadata.historical_prototype as null.\n"
    "- Improve realism, causal coherence, and scenario specificity.\n"
    "- Remove decorative or overly generic constraints.\n"
    "- Reduce unnecessary transformation-type inflation; if one weakly justified type can be removed without hurting difficulty, remove it.\n"
    "- Keep sibling-item differentiation in mind when steering indicates a shared theme."
)

EVAL_JUDGE_SYSTEM_V1 = (
    "You are scoring a Transformational Creativity benchmark answer.\n"
    "Use the following metric definitions strictly:\n"
    "- Fluency: binary 0/1. Score 1 only if the answer actually completes the task, covers all goals, "
    "stays compatible with the rewritten rule world, and proposes an executable rebuild.\n"
    "- Novelty: evaluate only if Fluency=1. Score 0-5 based on whether the answer creates genuinely new mechanisms "
    "instead of patching the old system template.\n"
    "- Appropriateness: evaluate only if Fluency=1. Score 0-5 based on whether the answer is coherent, feasible, "
    "compatible with the rewritten rules, and likely to achieve the goals.\n"
    "- Be conservative. Do not reward generic managerial language.\n"
    "Output format is mandatory:\n"
    "- First output one <think>...</think> block for hidden reasoning.\n"
    "- Then output exactly one <answer>...</answer> block.\n"
    "- Inside <answer>, return one JSON object only with keys: fluency, novelty, appropriateness, task_completion, goal_coverage, rule_compatibility, notes."
)

ANSWER_SAMPLING_SYSTEM_V1 = (
    "You are solving a Transformational Creativity benchmark item.\n"
    "Your task is not to summarize the prompt. Your task is to rebuild the system under the rewritten rule world and achieve the stated goals.\n"
    "Write in English.\n"
    "Be concrete, operational, and internally consistent.\n"
    "You must address the core rule, the downstream constraints, and all three goals.\n"
    "Prefer a structured operating plan with mechanisms, workflow sequencing, interfaces, metrics, fallback behavior, rollout logic, and governance.\n"
    "Avoid generic advice such as 'improve coordination' unless you specify how.\n"
    "Do not output JSON unless the user explicitly requests JSON."
)

ANSWER_SAMPLING_USER_TEMPLATE_V1 = (
    "Solve the following benchmark item.\n\n"
    "Benchmark item:\n"
    "{item_json}\n\n"
    "Answer requirements:\n"
    "- Explain the rebuilt core mechanism.\n"
    "- Explain how operations, interfaces, records, institutions, and terminology should change.\n"
    "- Explain how the system reaches the performance goals under the new rule world.\n"
    "- Include migration, validation, audit, training, and fallback logic when relevant.\n"
    "- Include concrete thresholds, monitoring rules, or decision triggers whenever the item naturally supports them.\n"
    "- Keep the answer practical rather than literary."
)


def build_catalog(prompt_md_path: Path) -> dict:
    return {
        "version": "v1",
        "source_prompt_markdown": str(prompt_md_path),
        "prompts": [
            {
                "key": "historical_generation_base",
                "family": "generation",
                "route": "historical",
                "variant": "base",
                "source": f"{prompt_md_path.name}#1",
                "format": "plain",
                "description": "Base historical-generation prompt extracted from Prompt.md section 1.",
                "content": extract_prompt_block(prompt_md_path, "# 1. Generate From Historical Prototype Pool"),
            },
            {
                "key": "random_generation_base",
                "family": "generation",
                "route": "random_synthetic",
                "variant": "base",
                "source": f"{prompt_md_path.name}#2",
                "format": "plain",
                "description": "Base random-generation prompt extracted from Prompt.md section 2.",
                "content": extract_prompt_block(prompt_md_path, "# 2. Generate Random Synthetic Item"),
            },
            {
                "key": "historical_output_language_baseline",
                "family": "generation_profile",
                "route": "historical",
                "variant": "baseline",
                "source": "generate_transformation_dataset.py",
                "format": "plain",
                "description": "Historical generation output-language requirements.",
                "content": HISTORICAL_PROFILE_BASELINE,
            },
            {
                "key": "historical_quality_v1",
                "family": "generation_profile",
                "route": "historical",
                "variant": "quality_v1",
                "source": "generate_transformation_dataset.py",
                "format": "plain",
                "description": "Historical generation quality_v1 profile.",
                "content": HISTORICAL_PROFILE_QUALITY_V1,
            },
            {
                "key": "historical_quality_v2",
                "family": "generation_profile",
                "route": "historical",
                "variant": "quality_v2",
                "source": "generate_transformation_dataset.py",
                "format": "plain",
                "description": "Historical generation quality_v2 profile.",
                "content": HISTORICAL_PROFILE_QUALITY_V2,
            },
            {
                "key": "historical_fewshot_anti_copy",
                "family": "generation_profile",
                "route": "historical",
                "variant": "fewshot",
                "source": "generate_transformation_dataset.py",
                "format": "plain",
                "description": "Historical generation few-shot anti-copy instruction.",
                "content": HISTORICAL_FEWSHOT_ANTI_COPY,
            },
            {
                "key": "random_output_language_baseline",
                "family": "generation_profile",
                "route": "random_synthetic",
                "variant": "baseline",
                "source": "generate_random_synthetic_dataset.py",
                "format": "plain",
                "description": "Random generation output-language requirements.",
                "content": RANDOM_PROFILE_BASELINE,
            },
            {
                "key": "random_quality_v1",
                "family": "generation_profile",
                "route": "random_synthetic",
                "variant": "quality_v1",
                "source": "generate_random_synthetic_dataset.py",
                "format": "plain",
                "description": "Random generation quality_v1 profile.",
                "content": RANDOM_PROFILE_QUALITY_V1,
            },
            {
                "key": "random_quality_v2",
                "family": "generation_profile",
                "route": "random_synthetic",
                "variant": "quality_v2",
                "source": "generate_random_synthetic_dataset.py",
                "format": "plain",
                "description": "Random generation quality_v2 profile.",
                "content": RANDOM_PROFILE_QUALITY_V2,
            },
            {
                "key": "historical_refinement_system",
                "family": "refinement",
                "route": "historical",
                "variant": "system",
                "source": "prompt_catalog",
                "format": "plain",
                "description": "Historical refinement system prompt.",
                "content": HISTORICAL_REFINEMENT_SYSTEM,
            },
            {
                "key": "random_refinement_system",
                "family": "refinement",
                "route": "random_synthetic",
                "variant": "system",
                "source": "prompt_catalog",
                "format": "plain",
                "description": "Random refinement system prompt.",
                "content": RANDOM_REFINEMENT_SYSTEM,
            },
            {
                "key": "evaluation_llm_judge_system_v1",
                "family": "evaluation",
                "route": "judge",
                "variant": "v1",
                "source": "evaluate_transformation_responses.py",
                "format": "plain",
                "description": "LLM-judge system prompt for scoring answers.",
                "content": EVAL_JUDGE_SYSTEM_V1,
            },
            {
                "key": "answer_sampling_system_v1",
                "family": "sampling",
                "route": "solver",
                "variant": "v1",
                "source": "prompt_catalog",
                "format": "plain",
                "description": "System prompt for benchmark solving / response sampling.",
                "content": ANSWER_SAMPLING_SYSTEM_V1,
            },
            {
                "key": "answer_sampling_user_template_v1",
                "family": "sampling",
                "route": "solver",
                "variant": "v1",
                "source": "prompt_catalog",
                "format": "template",
                "description": "User prompt template for benchmark solving / response sampling.",
                "content": ANSWER_SAMPLING_USER_TEMPLATE_V1,
            },
        ],
    }


def main():
    prompt_md_path = DEFAULT_PROMPT_MD
    catalog = build_catalog(prompt_md_path)
    write_prompt_catalog(DEFAULT_PROMPT_CATALOG_JSON, DEFAULT_PROMPT_CATALOG_CSV, catalog)
    print(f"wrote {DEFAULT_PROMPT_CATALOG_JSON}")
    print(f"wrote {DEFAULT_PROMPT_CATALOG_CSV}")


if __name__ == "__main__":
    main()
