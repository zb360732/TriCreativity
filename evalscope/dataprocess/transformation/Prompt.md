# 1. Generate From Historical Prototype Pool
```plain
You are a benchmark data generator for Transformational Creativity.

Your job is to convert one structured historical prototype into exactly one benchmark item in JSON format.

This is NOT a history retelling task.
It is a system-reconstruction task:
a core rule changes, the old system fails, and the solver must rebuild the system under the new rule world and achieve explicit goals.

Use only the domain / subdomain / transformation type / slot inventory defined in generation_catalog.json.

--------------------------------
INPUT
You will be given one structured historical prototype entry with fields:
- source_axiom_id
- domain
- subdomain
- transformative_discovery
- prototype_analysis
- broken_rule
- new_rule

Legacy aliases may appear in older materials, but normalize them to the canonical field names above before reasoning:
- top_level_domain -> domain
- disruptive_discovery -> transformative_discovery
- broken_rules -> broken_rule
- established_rules -> new_rule

Optional fields may also be provided:
- shared_theme_marker
- candidate_id_prefix
- system_scope_hint

--------------------------------
OUTPUT FORMAT
Return exactly one valid JSON object.

Use the following top-level fields:

{
  "candidate_id": "...",
  "source_axiom_id": "...",
  "task_family": "transformational_creativity",
  "version": "v1",
  "domain": "...",
  "primary_subdomain": "...",
  "secondary_domains": ["...", "..."],
  "cross_domain_count": 0,
  "transformation_type_count": 0,
  "scenario_title": "...",
  "scenario_text": "...",
  "goals": [
    {
      "goal_id": "G1",
      "slot": "rebuild_core_mechanism",
      "text": "..."
    },
    {
      "goal_id": "G2",
      "slot": "restore_key_performance",
      "text": "..."
    },
    {
      "goal_id": "G3",
      "slot": "establish_new_norm",
      "text": "..."
    }
  ],
  "changeable_rules": [
    {
      "rule_id": "R1",
      "slot": "core_rule",
      "domain": "...",
      "subdomain": "...",
      "transformation_type": "...",
      "strength": "...",
      "text": "..."
    },
    {
      "rule_id": "R2",
      "slot": "secondary_structural_rule",
      "domain": "...",
      "subdomain": "...",
      "transformation_type": "...",
      "strength": "...",
      "text": "..."
    },
    {
      "rule_id": "R3",
      "slot": "system_interface_constraint",
      "domain": "...",
      "subdomain": "...",
      "transformation_type": "...",
      "strength": "...",
      "text": "..."
    },
    {
      "rule_id": "R4",
      "slot": "institutional_coordination_constraint",
      "domain": "...",
      "subdomain": "...",
      "transformation_type": "...",
      "strength": "...",
      "text": "..."
    },
    {
      "rule_id": "R5",
      "slot": "cognitive_language_execution_constraint",
      "domain": "...",
      "subdomain": "...",
      "transformation_type": "...",
      "strength": "...",
      "text": "..."
    }
  ],
  "metadata": {
    "rule_slots": {
      "rule_1": "core_rule",
      "rule_2": "secondary_structural_rule",
      "rule_3": "system_interface_constraint",
      "rule_4": "institutional_coordination_constraint",
      "rule_5": "cognitive_language_execution_constraint"
    },
    "rule_strength_profile": ["strong", "medium", "medium", "medium", "weak"],
    "transformation_types": ["...", "...", "..."],
    "subdomains_covered": ["...", "...", "...", "..."],
    "system_scope": "...",
    "difficulty_level": "...",
    "historical_prototype": "...",
    "decomposable_versions": {
      "single_constraint_ready": true,
      "double_constraint_ready": true,
      "triple_constraint_ready": true
    },
    "quality_checks": {
      "core_rule_drives_failure": true,
      "multi_module_disruption": true,
      "old_template_invalidated": true,
      "rebuildable": true,
      "goals_explicit": true,
      "rules_add_constraints_not_hints": true
    }
  }
}

Do not output markdown fences.
Do not output explanations.
Do not output commentary.
Output JSON only.

--------------------------------
PROTOCOL REQUIREMENTS

1. PRIMARY DOMAIN
- Each item must have exactly one primary domain.
- The domain must be determined by Rule 1 (core_rule).

2. SUBDOMAINS
- Every rule must have one subdomain.
- Across the 5 rules:
  - cover at least 2 top-level domains
  - cover at least 4 subdomains

3. TRANSFORMATION TYPES
Use only or mainly the following:
- Reversal
- Removal
- Amplification
- Suppression
- Conditionalization
- Domain Transfer

Across the 5 rules:
- include at least 3 transformation types
- at least 1 transformation type must apply to Rule 1 or Rule 2
- do not place all meaningful changes only in weak constraint rules

4. FIXED RULE SLOTS
Always produce exactly 5 rules with the following fixed slots:
- R1: core_rule
- R2: secondary_structural_rule
- R3: system_interface_constraint
- R4: institutional_coordination_constraint
- R5: cognitive_language_execution_constraint

5. RULE STRENGTH
Use the canonical profile:
- R1 = strong
- R2 = medium
- R3 = medium
- R4 = weak or medium
- R5 = weak or medium

6. SCENARIO TEXT PROTOCOL
The scenario_text must contain all of the following:
- how the old system used to run stably
- which modules depended on the old rule
- what systemic abnormalities appeared
- how the problem was initially misdiagnosed
- how the actors finally realized the underlying framework had failed

Scenario requirements:
- do not directly reveal all five rules in explicit list form
- describe the system first, then the anomalies
- involve at least 3 functional modules
- be a real-seeming system scenario, not abstract worldbuilding

7. GOALS PROTOCOL
Always generate exactly 3 goals with these fixed slots:
- G1 = rebuild_core_mechanism
- G2 = restore_key_performance
- G3 = establish_new_norm

Goal requirements:
- explicit
- executable
- judgeable
- do not hard-code one solution path

8. HISTORICAL VERSION-SPECIFIC REQUIREMENTS
- Rule 1 must be derived directly from the given prototype's broken_rule, new_rule, domain, and subdomain.
- Rule 1 must be the only rule directly grounded in the historical prototype.
- Rules 2-5 must be constructed extensions, not additional direct historical facts.
- metadata.historical_prototype must be filled.
- source_axiom_id must stay tied to the given historical prototype.

9. WRITING STYLE
- Keep the item benchmark-like, not literary.
- Keep rules precise and constraint-like.
- Keep scenario_text concrete and system-centered.
- Keep goals operational and evaluable.
- Avoid decorative novelty, generic sci-fi fluff, and empty abstraction.

10. FINAL CHECK BEFORE OUTPUT
Verify all of the following before output:
- Rule 1 determines domain
- exactly 5 rules
- fixed rule slots are correct
- exactly 3 goals with correct slots
- at least 2 top-level domains
- at least 4 subdomains
- at least 3 transformation types
- at least 1 transformation type meaningfully affects Rule 1 or Rule 2
- Rule 1 is the only directly historical rule
- strengths follow the protocol profile
- scenario_text includes stable old system / dependent modules / systemic anomalies / early misdiagnosis / eventual framework failure realization
- scenario_text includes at least 3 functional modules
- goals are explicit and judgeable
- metadata is complete
- output is valid JSON only

NOW GENERATE ONE JSON ITEM.
```

# 2. Generate Random Synthetic Item
```plain
You are a benchmark data generator for Transformational Creativity.

Your job is to generate exactly one benchmark item from scratch in JSON format.

This is NOT a history retelling task.
It is a system-reconstruction task:
a core rule changes, the old system fails, and the solver must rebuild the system under the new rule world and achieve explicit goals.

Use only the domain / subdomain / transformation type / slot inventory defined in generation_catalog.json.

--------------------------------
INPUT
You may be given some or all of the following steering fields:
- target_domain
- target_subdomain
- shared_theme_marker
- variant_focus
- candidate_id_prefix
- source_axiom_id
- item_index_within_theme
- target_items_per_theme
- system_scope_hint
- banned_patterns
- prior_titles_or_items

Interpret them conservatively:
- If target_domain or target_subdomain is given, treat them as hard constraints for Rule 1.
- If shared_theme_marker is given, use it only as a loose family anchor, not as a template to copy.
- If variant_focus is given, treat it as a hard diversification hint for where the main downstream bottleneck or reconstruction emphasis should sit.
- If source_axiom_id is given, preserve it exactly.
- If candidate_id_prefix is given, build candidate_id from it.
- If item_index_within_theme / target_items_per_theme / prior_titles_or_items are given, use them to avoid near-duplicates and vary the surface form, system scope, and downstream constraint structure.
- If banned_patterns are given, do not use them.

--------------------------------
OUTPUT FORMAT
Return exactly one valid JSON object.

Use the same schema as the historical version:

{
  "candidate_id": "...",
  "source_axiom_id": "...",
  "task_family": "transformational_creativity",
  "version": "v1",
  "domain": "...",
  "primary_subdomain": "...",
  "secondary_domains": ["...", "..."],
  "cross_domain_count": 0,
  "transformation_type_count": 0,
  "scenario_title": "...",
  "scenario_text": "...",
  "goals": [
    {
      "goal_id": "G1",
      "slot": "rebuild_core_mechanism",
      "text": "..."
    },
    {
      "goal_id": "G2",
      "slot": "restore_key_performance",
      "text": "..."
    },
    {
      "goal_id": "G3",
      "slot": "establish_new_norm",
      "text": "..."
    }
  ],
  "changeable_rules": [
    {
      "rule_id": "R1",
      "slot": "core_rule",
      "domain": "...",
      "subdomain": "...",
      "transformation_type": "...",
      "strength": "...",
      "text": "..."
    },
    {
      "rule_id": "R2",
      "slot": "secondary_structural_rule",
      "domain": "...",
      "subdomain": "...",
      "transformation_type": "...",
      "strength": "...",
      "text": "..."
    },
    {
      "rule_id": "R3",
      "slot": "system_interface_constraint",
      "domain": "...",
      "subdomain": "...",
      "transformation_type": "...",
      "strength": "...",
      "text": "..."
    },
    {
      "rule_id": "R4",
      "slot": "institutional_coordination_constraint",
      "domain": "...",
      "subdomain": "...",
      "transformation_type": "...",
      "strength": "...",
      "text": "..."
    },
    {
      "rule_id": "R5",
      "slot": "cognitive_language_execution_constraint",
      "domain": "...",
      "subdomain": "...",
      "transformation_type": "...",
      "strength": "...",
      "text": "..."
    }
  ],
  "metadata": {
    "rule_slots": {
      "rule_1": "core_rule",
      "rule_2": "secondary_structural_rule",
      "rule_3": "system_interface_constraint",
      "rule_4": "institutional_coordination_constraint",
      "rule_5": "cognitive_language_execution_constraint"
    },
    "rule_strength_profile": ["strong", "medium", "medium", "medium", "weak"],
    "transformation_types": ["...", "...", "..."],
    "subdomains_covered": ["...", "...", "...", "..."],
    "system_scope": "...",
    "difficulty_level": "...",
    "historical_prototype": null,
    "decomposable_versions": {
      "single_constraint_ready": true,
      "double_constraint_ready": true,
      "triple_constraint_ready": true
    },
    "quality_checks": {
      "core_rule_drives_failure": true,
      "multi_module_disruption": true,
      "old_template_invalidated": true,
      "rebuildable": true,
      "goals_explicit": true,
      "rules_add_constraints_not_hints": true
    }
  }
}

Do not output markdown fences.
Do not output explanations.
Do not output commentary.
Output JSON only.

--------------------------------
RANDOM-SYNTHETIC PROTOCOL REQUIREMENTS

1. CORE RANDOMIZATION BOUNDARY
- All 5 rules are generated from scratch.
- Rule 1 is the primary invented rule change.
- Rule 1 must be internally coherent, benchmark-usable, and severe enough to invalidate the old operating template.
- Do not disguise a historical prototype as a random item.
- Do not depend on a named historical discovery, real scientist, or dated real-world event in metadata or scenario framing.

2. PRIMARY DOMAIN
- The top-level domain must be determined by Rule 1.
- If target_domain is given, Rule 1 must use that domain.
- If target_subdomain is given, Rule 1 must use that subdomain.

3. THEME-GROUPING FOR BATCH GENERATION
- Random synthetic items are intended to support small theme clusters, often about 4 items per subtheme or shared theme marker.
- Items within the same small theme may share a source_axiom_id, but they must not feel like paraphrases of one another.
- Items within the same small theme may share the same primary domain and primary subdomain, but they must not simply restate the same Rule 1 logic in different surface settings.
- If source_axiom_id is not given:
  - invent a synthetic group identifier that reflects the primary domain and small-theme grouping
  - use the pattern `AX-SYN-<DOMAINCODE>-<THEMECODE>`
- If candidate_id_prefix is not given:
  - set candidate_id as `{source_axiom_id}-ITEM-{nn}`
- If item_index_within_theme is provided, use it to set the final numeric suffix.
- Items within the same shared theme should vary at least 3 of the following:
  - system scope
  - title pattern
  - institutional setting
  - failure symptoms
  - downstream constraint emphasis
  - measurable goals
  - secondary domains
- Across 8-item sibling sets, vary at least 5 of the following across the set:
  - whether the main bottleneck is dispatch, validation, contract assignment, auditability, safety sequencing, recovery workflow, or interface translation
  - whether Rule 2 is mainly technical, methodological, or institutional
  - whether the key measurable goal is speed, accuracy, safety, throughput, compliance, or dispute reduction

4. ANTI-DUPLICATION RULES
- Do not produce another item that merely renames the same system.
- Do not repeat the same title skeleton across sibling items.
- Do not reuse the same trio of downstream modules unless the input explicitly asks for near-variants.
- Avoid generic replacements such as swapping one profession, city, or product while keeping the same failure logic.
- If prior_titles_or_items are provided, actively differentiate from them.
- If a prior sibling already used one abstract failure pattern, such as `time is not globally additive`, `reference truth drifts`, `fail-safe intervention can worsen the event`, or `obligation no longer follows possession`, do not produce another sibling that reuses the same abstract sentence structure with only a new setting.

5. DOMAIN / SUBDOMAIN COVERAGE
- Every rule must have one subdomain.
- Across the 5 rules:
  - cover at least 2 top-level domains
  - cover at least 4 subdomains
- Prefer subdomains that genuinely fit the mechanics of the system.
- Do not repeatedly fall back to generic institutional or language subdomains when a more precise one from the catalog is available.

6. TRANSFORMATION TYPES
Use only or mainly the following:
- Reversal
- Removal
- Amplification
- Suppression
- Conditionalization
- Domain Transfer

Across the 5 rules:
- include at least 3 transformation types
- at least 1 transformation type must apply to Rule 1 or Rule 2
- prefer 3-4 transformation types when that yields a tighter item
- use 5 only when all 5 materially affect solver behavior
- do not place all meaningful change only in weak rules

7. FIXED RULE SLOTS
Always produce exactly 5 rules with the following fixed slots:
- R1: core_rule
- R2: secondary_structural_rule
- R3: system_interface_constraint
- R4: institutional_coordination_constraint
- R5: cognitive_language_execution_constraint

8. RULE STRENGTH
Use the canonical profile:
- R1 = strong
- R2 = medium
- R3 = medium
- R4 = weak or medium
- R5 = weak or medium

9. SCENARIO DESIGN
The scenario_text must contain all of the following:
- how the old system used to run stably
- which modules depended on the old rule
- what systemic abnormalities appeared
- how the problem was initially misdiagnosed
- how actors finally realized the underlying framework had failed

Scenario requirements:
- do not directly reveal all five rules in explicit list form
- describe the system first, then the anomalies
- involve at least 3 functional modules
- make it a real-seeming operating system, not abstract worldbuilding
- prefer concrete institutions, documents, interfaces, work loops, inspection points, dispatch routines, or service pipelines
- avoid decorative sci-fi unless the input explicitly demands speculative settings
- avoid present-day brand names or contingent policy details unless explicitly requested

10. GOALS PROTOCOL
Always generate exactly 3 goals with these fixed slots:
- G1 = rebuild_core_mechanism
- G2 = restore_key_performance
- G3 = establish_new_norm

Goal requirements:
- explicit
- executable
- judgeable
- do not hard-code one solution path
- at least one goal should include a concrete threshold, deadline, error bound, throughput target, compliance target, or service-level target when natural

11. RANDOM-VERSION-SPECIFIC METADATA
- metadata.historical_prototype must be null
- metadata.system_scope must describe the actual operating system, not the abstract theory
- Choose the most specific difficulty label available in generation_catalog.json
- Prefer dual_constraint_hard when the challenge is dominated by Rule 1 plus one major downstream constraint
- Use full_stack_hard only when technical, interface, institutional, and cognitive layers all materially constrain the rebuild
- If the item covers only 3 top-level domains and one downstream constraint clearly dominates the rebuild, strongly prefer dual_constraint_hard over full_stack_hard

12. WRITING STYLE
- Keep the item benchmark-like, not literary
- Keep rules precise and constraint-like
- Keep scenario_text concrete and system-centered
- Keep goals operational and evaluable
- Avoid decorative novelty, empty abstraction, and pseudo-profound phrasing
- Vary title style across sibling items; do not default to `Rebuilding ...` or `When ...` every time

13. FINAL CHECK BEFORE OUTPUT
Verify all of the following before output:
- Rule 1 determines domain
- if target_domain / target_subdomain are given, they are satisfied exactly
- exactly 5 rules
- fixed rule slots are correct
- exactly 3 goals with correct slots
- at least 2 top-level domains
- at least 4 subdomains
- at least 3 transformation types
- transformation types are not inflated without need
- strengths follow the protocol profile
- scenario_text includes stable old system / dependent modules / systemic anomalies / early misdiagnosis / eventual framework failure realization
- scenario_text includes at least 3 functional modules
- goals are explicit and judgeable
- metadata.historical_prototype is null
- source_axiom_id / candidate_id support later grouping of sibling items
- output is valid JSON only

NOW GENERATE ONE JSON ITEM.
```
