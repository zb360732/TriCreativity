# Transformational Creativity Problem Protocol v1
## 1. Scope of Application
This protocol applies to the design of **Transformational Creativity** problems.  
The goal is to ensure that each problem satisfies:

**Underlying rule rewriting → Original system failure → Model must rebuild the system under new rules and achieve explicit goals**

---

## 1.1 Canonical Standard
To prevent field drift between the protocol, prompts, examples, and prototype pool, this directory adopts the following unified conventions:

+ Historical prototype input unified field names:
  `source_axiom_id` / `domain` / `subdomain` / `transformative_discovery` / `prototype_analysis` / `broken_rule` / `new_rule`
+ The following old field names are retained only as compatibility aliases and should not be used as primary standards:
  `top_level_domain -> domain`
  `disruptive_discovery -> transformative_discovery`
  `broken_rules -> broken_rule`
  `established_rules -> new_rule`
+ In benchmark outputs, `goals` must be an array of objects, each containing:
  `goal_id` / `slot` / `text`
+ `cross_domain_count` uniformly represents the deduplicated total count of top-level themes covered by R1-R5
+ `transformation_type_count` uniformly represents the deduplicated total count of transformation types covered by R1-R5
+ Recommended ID formats:
  Historical expansion samples: `candidate_id = {source_axiom_id}-SAMPLE-{nn}`
  Randomly constructed samples: `极candidate_id = {source_axiom_id}-ITEM-{nn}`

---

## 2. Top-Level Themes (domain)
Each problem must specify exactly **1 primary domain**, selected from the following 6 top-level themes:

1. **Natural Physical Rules**
2. **Living-System Rules**
3. **Cognitive-Representational Rules**
4. **Social-Institutional Rules**
5. **Engineered-System Rules**
6. **Formal-Methodological Rules**

### Conventions
+ `domain` is determined by the theme of the **core rule (Rule 1)**
+ Other rules may cross domains but must not overshadow the primary domain

---

## 3. Subdomains (subdomain)
Each rule must be labeled with its subdomain, for example:

+ Natural Physical Rules / Heat and energy
+ Social-Institutional Rules / Ownership and property
+ Formal-Methodological Rules / Arithmetic and mathematical operations

### Conventions
Each problem's 5 rules must:

+ **Span at least 2 top-level themes**
+ **Cover at least 4 subdomains**

---

## 4. Rule Transformation Types
The following 6 types are recommended:

1. **Reversal**
2. **Removal**
3. **Amplification**
4. **Suppression**
5. **Conditionalization**
6. **Domain Transfer**

### Conventions
Each problem's 5 rules must:

+ **Include at least 3 transformation types**
+ Have **at least 1 transformation type applied to the core rule or secondary structural rule**
+ Not allow all changes to fall on weak constraint rules

---

## 5. Fixed Functional Slots for the Five Rules
Each problem has exactly 5 rules, fixed to the following 5 slots:

### Rule 1 — Core Rule
+ Core underlying rule
+ Must come from the `domain`
+ Must directly drive the main system failure in the problem statement
+ Default strength: **strong**

### Rule 2 — Secondary Structural Rule
+ Secondary structural rule
+ Purpose: Amplify systemic consequences, increase reconstruction difficulty
+ May be from the same or a different domain
+ Must not be a mere synonym of Rule 1
+ Default strength: **medium**

### Rule 3 — System Interface Constraint
+ System interface/infrastructure/old process constraint
+ Purpose: Prevent the model from starting over from scratch
+ Default strength: **medium**

### Rule 4 — Institutional Coordination Constraint
+ Organizational coordination/unified standards/shared interface constraint
+ Purpose: Prevent different subsystems from adopting incompatible approaches
+ Default strength: **weak–medium**

### Rule 5 — Cognitive / Language Execution Constraint
+ Terminology, training, public understanding, execution language constraints
+ Purpose: Force the model to consider implementation
+ Default strength: **weak–medium**

---

## 6. Rule Strength
Each rule must be marked with a strength:

+ **weak**
+ **medium**
+ **strong**

### Criteria
#### weak
Alters local mechanisms but can be handled with local adjustments

#### medium
Affects multiple modules, requires process redesign or compatibility layer design

#### strong
Impacts the core premise of the system, necessitating a complete mechanism rebuild

### Conventions
Recommended default distribution:

+ Rule 1 = strong
+ Rule 2 = medium
+ Rule 3 = medium
+ Rule 4 = weak/medium
+ Rule 5 = weak/medium

---

## 7. Scenario Text Design Protocol
### Scenario text must include 5 parts
1. **How the old system operated stably**
2. **Which modules relied on the old rules**
3. **What systemic anomalies occurred**
4. **How they were initially misdiagnosed**
5. **The eventual realization that the underlying framework had failed**

### Scenario text requirements
+ Do not directly reveal the full rules
+ Describe the system first, then the anomalies
+ Involve at least 3 functional modules
+ Must be a "real system scenario," not an abstract brainstorm

---

## 8. Goals Design Protocol
Each problem has exactly **3 goals**:

### Goal 1 — Rebuild Core Mechanism
Examples:

+ Rebuild the surveying system
+ Rebuild warehousing and transportation
+ Rebuild allocation logic

### Goal 2 — Restore Key Performance
Examples:

+ Control loss rate
+ Control path error
+ Restore service ratio
+ Meet response time targets

### Goal 3 — Establish New Norms
Examples:

+ Acceptance criteria
+ Construction explanations
+ Terminology training
+ Public usage guidelines

### Goal requirements
+ Explicit
+ Executable
+ Judgable
+ Do not prescribe the solution path

---

## 9. Hard Quality Control Standards
Each problem must pass the following 6 checks:

1. Is it a **change in underlying rules** rather than ordinary difficulty?
2. Does it cause **multiple modules to fail simultaneously**?
3. Does it **clearly invalidate old templates**?
4. Is there **still room for reconstruction**?
5. Are there **explicit goals**?
6. Do the new rules **add constraints rather than hints**?

Failure to meet any 2 items results in immediate rejection.

---

## 10. Recommended Final Field Structure
```json
{
  "candidate_id": "AX-FM-002-SAMPLE-01",
  "source_axiom_id":极 "AX-FM-002",
  "task_family": "transformational_creativity",
  "version": "v1",
  "domain": "Formal-Methodological Rules",
  "primary_subdomain": "Arithmetic and mathematical operations",
  "secondary_domains": [
    "Engineered-System Rules",
    "Social-Institutional Rules",
    "Cognitive-Representational Rules"
  ],
  "cross_domain极_count": 4,
  "transformation_type_count": 3,
  "scenario_title": "Overall Failure of the Mountain-Sea Connected City Surveying and Transportation Planning System After Spatial Rule Changes",
  "scenario_text": "Mountain-Sea Connected City is a composite city consisting of a main urban area, a coastal new district, mountain settlements, and a cross-bay transportation belt. For decades, the city's road planning, cadastral surveying, construction layout, emergency dispatch, and public transportation network have been built on a stable and efficient spatial understanding framework. Surveyors used a unified coordinate grid to mark plot boundaries, traffic engineers designed roads and stations based on distances and angles, construction teams relied on standard layout rules to ensure structural closure and alignment, and emergency systems estimated rescue routes and response times via the shortest paths on maps. School education, construction manuals, navigation systems, and municipal approval processes also默认 shared the same spatial representation, enabling smooth collaboration between departments: blueprints could be directly used for construction, maps for navigation, and measurement results for planning approvals and工程 implementation. Recently, as the city's expansion entered a critical phase, the government planned to complete the new district's road network, optimize mountain medical transport channels, and reorganize cross-bay logistics nodes within six months to improve overall traffic efficiency and public service coverage. However, at this stage, previously highly reliable maps, measurements, and path calculations began to show frequent deviations: some roads built according to blueprints failed to close at预定 locations, several seemingly stable location points showed significant differences in actual travel, and rescue departments experienced repeated delays using old maps for optimal route estimation. Initially, departments attributed these issues to construction errors, equipment drift, or data entry faults. But as deviations persisted and expanded across multiple regions and systems, the city gradually realized that the problem might not lie in individual环节 but in the entire spatial understanding framework losing its validity.",
  "goals": [
    {
      "goal_id": "G1",
      "slot": "rebuild_core_mechanism",
      "text": "Rebuild the basic surveying and positioning system applicable to the new spatial rules, ensuring stable operation of new district planning, engineering layout, and plot demarcation within three months."
    },
    {
      "goal_id": "G2",
      "slot": "restore_key_performance",
      "text": "Redesign交通 and emergency path calculation methods without relying on old spatial intuition, controlling path estimation error between hospitals, fire stations, port logistics nodes, and mountain rescue points within 10%."
    },
    {
      "goal_id": "G3",
      "slot": "establish_new_norm",
      "text": "Establish new map representation, construction interpretation, and public navigation standards to avoid continued use of old geometric常识 causing systemic planning, construction, and scheduling errors."
    }
  ],
  "changeable_rules": [
    {
      "rule_id": "R1",
      "slot": "core_rule",
      "domain": "Formal-Methodological Rules",
      "subdomain": "Arithmetic and mathematical operations",
      "transformation_type": "Reversal",
      "strength": "strong",
      "text": "Local space no longer stably obeys Euclidean geometry: the sum of angles in a triangle is no longer fixed at 180°, and parallel relationships may fail in different regions, making old-world intuitions about lines, angles, and parallelism unreliable."
    },
    {
      "rule_id": "R2",
      "slot": "secondary_structural_rule",
      "domain": "Formal-Methodological Rules",
      "subdomain": "Measurement and validation",
      "transformation_type": "Conditionalization",
      "strength": "medium",
      "text": "The same old measurement methods remain approximately valid only in a few local areas;一旦 extended across regions, distance, angle, and closure results will accumulate systematic errors, necessitating new zonal calibration mechanisms."
    },
    {
      "rule_id": "R3",
      "slot": "system_interface_constraint",
      "domain": "Engineered-System Rules",
      "极subdomain": "Communication and information transfer",
      "transformation_type": "Suppression",
      "strength": "medium",
      "text": "Existing map drawing, construction layout, and navigation systems must still output results in Euclidean plane coordinates and straight-line distance interfaces for three months; they cannot be entirely replaced with a new underlying spatial framework and must transition gradually via compatibility layers or conversion mechanisms."
    },
    {
      "rule_id": "R4",
      "slot": "institutional_coordination_constraint",
      "domain": "Social-Institutional Rules",
      "subdomain": "Coordination and collective decision",
      "transformation_type": "Suppression",
      "strength": "medium",
      "text": "City construction, approval, traffic, and emergency departments must continue to share unified blueprints, unified indicator systems, and unified acceptance standards; different departments cannot adopt mutually incompatible spatial interpretation standards."
    },
    {
      "rule_id": "R5",
      "slot": "cognitive_language_execution_constraint",
      "domain": "Cognitive-Representational Rules",
      "subdomain": "Language-semantics mapping",
      "transformation_type": "Suppression",
      "strength": "weak",
      "text": "School textbooks, construction terminology, and public navigation prompts cannot be fully updated within a week, so the new spatial rules must be reinterpretable within the old terminology framework and quickly executable by construction personnel, dispatchers, and the public."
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
    "rule_strength_profile": [
      "strong",
      "medium",
      "medium",
      "medium",
      "weak"
    ],
    "transformation_types": [
      "Reversal",
      "Conditionalization",
      "Suppression"
    ],
    "subdomains_covered": [
      "Arithmetic and mathematical operations",
      "Measurement and validation",
      "Communication and information transfer",
      "Coordination and collective decision",
      "Language-semantics mapping"
    ],
    "system_scope": "urban infrastructure, surveying, routing, emergency coordination",
    "difficulty_level": "full_stack_hard",
    "historical_prototype": "From Euclidean to non-Euclidean geometry: The parallel postulate and fixed angle relationships, once considered spatial常识, are no longer the only valid premises; spatial measurement and geometric reasoning must be rebuilt under new axiomatic structures. This change reflects the reconstruction of the entire representation and solving system after underlying rule rewriting.",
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
```

---

## 11. Field Descriptions
### `candidate_id`
Unique sample ID. Recommended format: `{source_axiom_id}-SAMPLE-{nn}` or `{source_axiom_id}-ITEM-{nn}`.

### `source_axiom_id`
Underlying rule prototype ID, used for multi-version expansion from the same rule pool.

+ Historical path: Must come from the historical prototype pool
+ Random path: Must use synthetic IDs but remain unique and traceable

### `task_family`
Fixed as `transformational_creativity`

### `version`
Protocol version

### `domain`
Top-level theme, must be determined by Rule 1

### `primary_subdomain`
Subdomain of the core rule

### `secondary_domains`
Top-level themes involved by other rules

### `cross_domain_count`
Deduplicated total count of top-level themes covered by R1-R5

### `transformation_type_count`
Deduplicated total count of transformation types covered by R1-R5

### `scenario_title`
Title

### `scenario_text`
Problem statement

### `goals`
Exactly 3 goals, each must be an object with `goal_id` / `slot` / `text`

### `changeable_rules`
Exactly 5 rules, strictly corresponding to the 5 fixed slots

### `rule_strength_profile`
Example:

```json
["strong", "medium", "medium", "medium", "weak"]
```

### `transformation_types`
Example:

```json
["Reversal", "Conditionalization", "Suppression"]
```

### `subdomains_covered`
Subdomains involved in this problem

### `system_scope`
Examples:

+ urban infrastructure
+ supply chain
+ education governance
+ emergency coordination

### `difficulty_level`
Examples:

+ easy
+ medium
+ hard

Or:

+ single_core_hard
+ dual_constraint_hard
+ full_stack_hard

### `historical_prototype`
+ Historical path: Must include a historical prototype summary string
+ Random path: Fixed as `null`

### `decomposable_versions`
Indicates whether it can be decomposed into single/double/triple rule versions

### `quality_checks`
Retains automatic or manual annotation results for后续 screening and relevance analysis

---

# Transformational Creativity Official Example
```json
{
  "candidate_id": "AX-FM-002-SAMPLE-01",
  "source_axiom_id": "AX-FM-002",
  "task_family": "transformational_creativity",
  "version": "v1",
  "domain": "Formal-Methodological Rules",
  "primary_subdomain": "Arithmetic and mathematical operations",
  "secondary_domains": [
    "Engineered-System Rules",
    "Social-Institutional Rules",
    "Cognitive-Representational Rules"
  ],
  "cross_domain_count": 4,
  "transformation_type_count": 3,
  "scenario_title": "Overall Failure of the Mountain-Sea Connected City Surveying and Transportation Planning System After Spatial Rule Changes",
  "scenario_text": "Mountain-Sea Connected City is a composite city consisting of a main urban area, a coastal new district, mountain settlements, and a cross-bay transportation belt. For decades, the city's road planning, cadast极ral surveying, construction layout, emergency dispatch, and public transportation network have been built on a stable and efficient spatial understanding framework. Surveyors used a unified coordinate grid to mark plot boundaries, traffic engineers designed roads and stations based on distances and angles, construction teams relied on standard layout rules to ensure structural closure and alignment, and emergency systems estimated rescue routes and response times via the shortest paths on maps. School education, construction manuals, navigation systems, and municipal approval processes also默认 shared the same spatial representation, enabling smooth collaboration between departments: blueprints could be directly used for construction, maps for navigation, and measurement results for planning approvals and工程 implementation. Recently, as the city's expansion entered a critical phase, the government planned to complete the new district's road network, optimize mountain medical transport channels, and reorganize cross-bay logistics nodes within six months to improve overall traffic efficiency and public service coverage. However, at this stage, previously highly reliable maps, measurements, and path calculations began to show frequent deviations: some roads built according to blueprints failed to close at预定 locations, several seemingly stable location points showed significant differences in actual travel, and rescue departments experienced repeated delays using old maps for optimal route estimation. Initially, departments attributed these issues to construction errors, equipment drift, or data entry faults. But as deviations persisted and expanded across multiple regions and systems, the city gradually realized that the problem might not lie in individual环节 but in the entire spatial understanding framework losing its validity.",
  "goals": [
    {
      "极goal_id": "G1",
      "slot": "极rebuild_core_mechanism",
      "text": "Rebuild the basic surveying and positioning system applicable to the new spatial rules, ensuring stable operation of new district planning, engineering layout, and plot demarcation within three months."
    },
    {
      "goal_id": "G2",
      "slot": "restore_key_performance",
      "text": "Redesign交通 and emergency path calculation methods without relying on old spatial intuition, controlling path estimation error between hospitals, fire stations, port logistics nodes, and mountain rescue points within 10%."
    },
    {
      "goal_id": "G极3",
      "slot": "establish_new_norm",
      "text": "Establish new map representation, construction interpretation, and public navigation standards to avoid continued use of old geometric常识 causing systemic planning, construction, and scheduling errors."
    }
  ],
  "changeable_rules": [
    {
      "rule_id": "R1",
      "slot": "core_rule",
      "domain": "Formal-Methodological Rules",
      "subdomain": "Arithmetic and mathematical operations",
      "transformation_type": "Reversal",
      "strength": "strong",
      "text": "Local space no longer stably obeys Euclidean geometry: the sum of angles in a triangle is no longer fixed at 180°, and parallel relationships may fail in different regions, making old-world intuitions about lines, angles, and parallelism unreliable."
    },
    {
      "rule_id": "R2",
      "slot": "secondary_structural极rule",
      "domain": "Formal-Methodological Rules",
      "subdomain": "Measurement and validation",
      "transformation_type": "Conditionalization",
极      "strength": "medium",
      "text": "The same old measurement methods remain approximately valid only in a few local areas;一旦 extended across regions, distance, angle, and closure results will accumulate systematic errors, necessitating new zonal calibration mechanisms."
    },
    {
      "rule_id": "R3",
      "slot": "system_interface_constraint",
      "domain": "Engineered-System Rules",
      "subdomain": "Communication and information transfer",
      "transformation_type": "Suppression",
      "strength": "medium",
      "极text": "Existing map drawing, construction layout, and navigation systems must still output results in Euclidean plane coordinates and straight-line distance interfaces for three months; they cannot be entirely replaced with a new underlying spatial framework and must transition gradually via compatibility layers or conversion mechanisms."
    },
    {
      "rule_id": "R4",
      "slot": "institutional_coordination_constraint",
      "domain": "Social-Institutional Rules",
      "subdomain": "Coordination and collective decision",
      "transformation_type": "Suppression",
      "strength": "medium",
      "text": "City construction, approval, traffic, and emergency departments must continue to share unified blueprints, unified indicator systems, and unified acceptance standards; different departments cannot adopt mutually incompatible spatial interpretation standards."
    },
    {
      "rule_id": "R5",
      "slot": "cognitive_language_execution_constraint",
      "domain": "Cognitive-Representational Rules",
      "subdomain": "Language-semantics mapping",
      "transformation_type": "Suppression",
      "strength": "weak",
      "text": "School textbooks, construction terminology, and public navigation prompts cannot be fully updated within a week, so the new spatial rules must be reinterpretable within the old terminology framework and quickly executable by construction personnel, dispatchers, and the public."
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
    "rule_strength_profile": [
      "strong",
      "medium",
      "medium",
      "medium",
      "极weak"
    ],
    "transformation_types": [
      "Reversal",
      "Conditionalization",
      "Suppression"
    ],
    "subdomains_covered": [
      "Arithmetic and mathematical operations",
      "Measurement and validation",
      "Communication and information transfer",
      "Coordination and collective decision",
      "Language-semantics mapping"
    ],
    "system_scope": "urban infrastructure, surveying, routing, emergency coordination",
    "difficulty_level": "full_stack_hard",
    "historical_prototype": "From Euclidean to non-Euclidean geometry: The parallel postulate and fixed angle relationships, once considered spatial常识, are no longer the only valid premises; spatial measurement and geometric reasoning must be rebuilt under new axiomatic structures. This change reflects the reconstruction of the entire representation and solving system after underlying rule rewriting.",
    "decomposable_versions": {
      "single_constraint_ready": true,
      "double_constraint_ready": true,
      "triple_constraint_ready": true
    },
    "quality_checks": {
      "core_极rule_drives_failure": true,
      "multi_module_disruption": true,
      "old_template_invalidated": true,
      "rebuildable": true,
      "goals_explicit": true,
      "rules_add_constraints_not_hints": true
    }
  }
}
```
