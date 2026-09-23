#!/usr/bin/env python3
import argparse
import json
import re
import sys
from pathlib import Path


VALID_DOMAINS = {
    "Natural Physical Rules",
    "Living-System Rules",
    "Cognitive-Representational Rules",
    "Social-Institutional Rules",
    "Engineered-System Rules",
    "Formal-Methodological Rules",
}

VALID_TRANSFORMATION_TYPES = {
    "Reversal",
    "Removal",
    "Amplification",
    "Suppression",
    "Conditionalization",
    "Domain Transfer",
}

RULE_SLOT_ORDER = [
    "core_rule",
    "secondary_structural_rule",
    "system_interface_constraint",
    "institutional_coordination_constraint",
    "cognitive_language_execution_constraint",
]

GOAL_SLOT_ORDER = [
    "rebuild_core_mechanism",
    "restore_key_performance",
    "establish_new_norm",
]

RULE_SLOTS_METADATA = {
    "rule_1": "core_rule",
    "rule_2": "secondary_structural_rule",
    "rule_3": "system_interface_constraint",
    "rule_4": "institutional_coordination_constraint",
    "rule_5": "cognitive_language_execution_constraint",
}

QUALITY_CHECK_KEYS = {
    "core_rule_drives_failure",
    "multi_module_disruption",
    "old_template_invalidated",
    "rebuildable",
    "goals_explicit",
    "rules_add_constraints_not_hints",
}

PROTOTYPE_ALIASES = {
    "top_level_domain": "domain",
    "disruptive_discovery": "transformative_discovery",
    "broken_rules": "broken_rule",
    "established_rules": "new_rule",
}

PROTOTYPE_REQUIRED_KEYS = [
    "source_axiom_id",
    "domain",
    "subdomain",
    "transformative_discovery",
    "prototype_analysis",
    "broken_rule",
    "new_rule",
]

GENERATION_CATALOG_REQUIRED_KEYS = {
    "version",
    "domains",
    "transformation_types",
    "rule_slots",
    "goal_slots",
    "difficulty_levels",
    "id_conventions",
    "generation_constraints",
    "historical_prototype_required_fields",
}

JSON_FENCE_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def ordered_unique(values):
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_prototype_entry(entry):
    normalized = dict(entry)
    for old_key, new_key in PROTOTYPE_ALIASES.items():
        if old_key in normalized and new_key not in normalized:
            normalized[new_key] = normalized[old_key]
    return normalized


def require_non_empty_string(errors, label, value):
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{label}: expected non-empty string")


def validate_prototype_pool(path: Path):
    errors = []
    warnings = []

    try:
        data = load_json(path)
    except Exception as exc:
        return [f"{path}: failed to parse JSON: {exc}"], warnings

    if not isinstance(data, list):
        return [f"{path}: expected a JSON list of prototype entries"], warnings

    seen_ids = set()
    for idx, raw_entry in enumerate(data, start=1):
        label = f"{path}[{idx}]"
        if not isinstance(raw_entry, dict):
            errors.append(f"{label}: expected object entry")
            continue

        for old_key, new_key in PROTOTYPE_ALIASES.items():
            if old_key in raw_entry:
                warnings.append(
                    f"{label}: legacy field `{old_key}` detected; canonical field is `{new_key}`"
                )

        entry = normalize_prototype_entry(raw_entry)
        for key in PROTOTYPE_REQUIRED_KEYS:
            if key not in entry:
                errors.append(f"{label}: missing required field `{key}`")

        if errors and any(f"{label}:" in e for e in errors):
            continue

        require_non_empty_string(errors, f"{label}.source_axiom_id", entry["source_axiom_id"])
        require_non_empty_string(errors, f"{label}.subdomain", entry["subdomain"])
        require_non_empty_string(
            errors, f"{label}.transformative_discovery", entry["transformative_discovery"]
        )
        require_non_empty_string(errors, f"{label}.prototype_analysis", entry["prototype_analysis"])
        require_non_empty_string(errors, f"{label}.broken_rule", entry["broken_rule"])
        require_non_empty_string(errors, f"{label}.new_rule", entry["new_rule"])

        domain = entry["domain"]
        if domain not in VALID_DOMAINS:
            errors.append(f"{label}.domain: invalid domain `{domain}`")

        source_axiom_id = entry["source_axiom_id"]
        if isinstance(source_axiom_id, str):
            if source_axiom_id in seen_ids:
                errors.append(f"{label}.source_axiom_id: duplicate id `{source_axiom_id}`")
            seen_ids.add(source_axiom_id)

    return errors, warnings


def validate_generation_catalog(path: Path):
    errors = []
    warnings = []

    try:
        data = load_json(path)
    except Exception as exc:
        return [f"{path}: failed to parse JSON: {exc}"], warnings

    if not isinstance(data, dict):
        return [f"{path}: expected JSON object"], warnings

    missing = GENERATION_CATALOG_REQUIRED_KEYS - set(data)
    for key in sorted(missing):
        errors.append(f"{path}: missing top-level field `{key}`")

    if errors:
        return errors, warnings

    if data.get("version") != "v1":
        errors.append(f"{path}.version: expected `v1`")

    domains = data.get("domains")
    if not isinstance(domains, list) or len(domains) != len(VALID_DOMAINS):
        errors.append(f"{path}.domains: expected {len(VALID_DOMAINS)} domain entries")
    else:
        seen_domain_names = set()
        seen_domain_codes = set()
        for idx, domain_entry in enumerate(domains, start=1):
            label = f"{path}.domains[{idx}]"
            if not isinstance(domain_entry, dict):
                errors.append(f"{label}: expected object")
                continue

            for key in ("domain_code", "domain", "description", "subdomains"):
                if key not in domain_entry:
                    errors.append(f"{label}: missing `{key}`")
            if errors and any(f"{label}:" in e for e in errors):
                continue

            require_non_empty_string(errors, f"{label}.domain_code", domain_entry["domain_code"])
            require_non_empty_string(errors, f"{label}.domain", domain_entry["domain"])
            require_non_empty_string(errors, f"{label}.description", domain_entry["description"])

            domain_name = domain_entry["domain"]
            domain_code = domain_entry["domain_code"]
            if domain_name not in VALID_DOMAINS:
                errors.append(f"{label}.domain: invalid domain `{domain_name}`")
            if domain_name in seen_domain_names:
                errors.append(f"{label}.domain: duplicate domain `{domain_name}`")
            seen_domain_names.add(domain_name)
            if domain_code in seen_domain_codes:
                errors.append(f"{label}.domain_code: duplicate code `{domain_code}`")
            seen_domain_codes.add(domain_code)

            subdomains = domain_entry["subdomains"]
            if not isinstance(subdomains, list) or not subdomains:
                errors.append(f"{label}.subdomains: expected non-empty list")
            else:
                seen_subdomains = set()
                for sub_idx, subdomain_entry in enumerate(subdomains, start=1):
                    sub_label = f"{label}.subdomains[{sub_idx}]"
                    if not isinstance(subdomain_entry, dict):
                        errors.append(f"{sub_label}: expected object")
                        continue
                    for key in ("subdomain", "description"):
                        if key not in subdomain_entry:
                            errors.append(f"{sub_label}: missing `{key}`")
                    if errors and any(f"{sub_label}:" in e for e in errors):
                        continue
                    require_non_empty_string(
                        errors, f"{sub_label}.subdomain", subdomain_entry["subdomain"]
                    )
                    require_non_empty_string(
                        errors, f"{sub_label}.description", subdomain_entry["description"]
                    )
                    subdomain_name = subdomain_entry["subdomain"]
                    if subdomain_name in seen_subdomains:
                        errors.append(f"{sub_label}.subdomain: duplicate `{subdomain_name}`")
                    seen_subdomains.add(subdomain_name)

    transformation_types = data.get("transformation_types")
    if not isinstance(transformation_types, list) or not transformation_types:
        errors.append(f"{path}.transformation_types: expected non-empty list")
    else:
        seen_types = set()
        for idx, item in enumerate(transformation_types, start=1):
            label = f"{path}.transformation_types[{idx}]"
            if not isinstance(item, dict):
                errors.append(f"{label}: expected object")
                continue
            for key in ("name", "description"):
                if key not in item:
                    errors.append(f"{label}: missing `{key}`")
            if errors and any(f"{label}:" in e for e in errors):
                continue
            require_non_empty_string(errors, f"{label}.name", item["name"])
            require_non_empty_string(errors, f"{label}.description", item["description"])
            name = item["name"]
            if name not in VALID_TRANSFORMATION_TYPES:
                errors.append(f"{label}.name: invalid transformation type `{name}`")
            if name in seen_types:
                errors.append(f"{label}.name: duplicate `{name}`")
            seen_types.add(name)

        if seen_types != VALID_TRANSFORMATION_TYPES:
            errors.append(
                f"{path}.transformation_types: expected exact set {sorted(VALID_TRANSFORMATION_TYPES)}"
            )

    rule_slots = data.get("rule_slots")
    if not isinstance(rule_slots, list) or len(rule_slots) != len(RULE_SLOT_ORDER):
        errors.append(f"{path}.rule_slots: expected {len(RULE_SLOT_ORDER)} entries")
    else:
        for idx, item in enumerate(rule_slots, start=1):
            label = f"{path}.rule_slots[{idx}]"
            if not isinstance(item, dict):
                errors.append(f"{label}: expected object")
                continue
            if item.get("rule_id") != f"R{idx}":
                errors.append(f"{label}.rule_id: expected `R{idx}`")
            if item.get("slot") != RULE_SLOT_ORDER[idx - 1]:
                errors.append(f"{label}.slot: expected `{RULE_SLOT_ORDER[idx - 1]}`")

    goal_slots = data.get("goal_slots")
    if not isinstance(goal_slots, list) or len(goal_slots) != len(GOAL_SLOT_ORDER):
        errors.append(f"{path}.goal_slots: expected {len(GOAL_SLOT_ORDER)} entries")
    else:
        for idx, item in enumerate(goal_slots, start=1):
            label = f"{path}.goal_slots[{idx}]"
            if not isinstance(item, dict):
                errors.append(f"{label}: expected object")
                continue
            if item.get("goal_id") != f"G{idx}":
                errors.append(f"{label}.goal_id: expected `G{idx}`")
            if item.get("slot") != GOAL_SLOT_ORDER[idx - 1]:
                errors.append(f"{label}.slot: expected `{GOAL_SLOT_ORDER[idx - 1]}`")

    required_fields = data.get("historical_prototype_required_fields")
    if required_fields != PROTOTYPE_REQUIRED_KEYS:
        errors.append(
            f"{path}.historical_prototype_required_fields: expected {PROTOTYPE_REQUIRED_KEYS}"
        )

    return errors, warnings


def validate_goal(goal, label, expected_idx):
    errors = []
    if not isinstance(goal, dict):
        return [f"{label}: expected object"]

    required_keys = {"goal_id", "slot", "text"}
    for key in required_keys:
        if key not in goal:
            errors.append(f"{label}: missing `{key}`")

    if errors:
        return errors

    expected_goal_id = f"G{expected_idx}"
    expected_slot = GOAL_SLOT_ORDER[expected_idx - 1]
    if goal["goal_id"] != expected_goal_id:
        errors.append(f"{label}.goal_id: expected `{expected_goal_id}`")
    if goal["slot"] != expected_slot:
        errors.append(f"{label}.slot: expected `{expected_slot}`")
    require_non_empty_string(errors, f"{label}.text", goal["text"])
    return errors


def validate_rule(rule, label, expected_idx):
    errors = []
    if not isinstance(rule, dict):
        return [f"{label}: expected object"]

    required_keys = {"rule_id", "slot", "domain", "subdomain", "transformation_type", "strength", "text"}
    for key in required_keys:
        if key not in rule:
            errors.append(f"{label}: missing `{key}`")

    if errors:
        return errors

    expected_rule_id = f"R{expected_idx}"
    expected_slot = RULE_SLOT_ORDER[expected_idx - 1]
    if rule["rule_id"] != expected_rule_id:
        errors.append(f"{label}.rule_id: expected `{expected_rule_id}`")
    if rule["slot"] != expected_slot:
        errors.append(f"{label}.slot: expected `{expected_slot}`")
    if rule["domain"] not in VALID_DOMAINS:
        errors.append(f"{label}.domain: invalid domain `{rule['domain']}`")
    require_non_empty_string(errors, f"{label}.subdomain", rule["subdomain"])
    require_non_empty_string(errors, f"{label}.transformation_type", rule["transformation_type"])
    require_non_empty_string(errors, f"{label}.text", rule["text"])
    if rule["transformation_type"] not in VALID_TRANSFORMATION_TYPES:
        errors.append(
            f"{label}.transformation_type: invalid transformation type `{rule['transformation_type']}`"
        )

    strength = rule["strength"]
    allowed_strengths = {"weak", "medium", "strong"}
    if strength not in allowed_strengths:
        errors.append(f"{label}.strength: invalid strength `{strength}`")

    if expected_idx == 1 and strength != "strong":
        errors.append(f"{label}.strength: R1 must be `strong`")
    if expected_idx in (2, 3) and strength != "medium":
        errors.append(f"{label}.strength: R{expected_idx} must be `medium`")
    if expected_idx in (4, 5) and strength not in {"weak", "medium"}:
        errors.append(f"{label}.strength: R{expected_idx} must be `weak` or `medium`")

    return errors


def validate_benchmark_item(item, label):
    errors = []
    warnings = []

    if not isinstance(item, dict):
        return [f"{label}: expected JSON object"], warnings

    required_top_level = {
        "candidate_id",
        "source_axiom_id",
        "task_family",
        "version",
        "domain",
        "primary_subdomain",
        "secondary_domains",
        "cross_domain_count",
        "transformation_type_count",
        "scenario_title",
        "scenario_text",
        "goals",
        "changeable_rules",
        "metadata",
    }
    for key in required_top_level:
        if key not in item:
            errors.append(f"{label}: missing top-level field `{key}`")

    if errors:
        return errors, warnings

    require_non_empty_string(errors, f"{label}.candidate_id", item["candidate_id"])
    require_non_empty_string(errors, f"{label}.source_axiom_id", item["source_axiom_id"])
    require_non_empty_string(errors, f"{label}.scenario_title", item["scenario_title"])
    require_non_empty_string(errors, f"{label}.scenario_text", item["scenario_text"])

    if item["task_family"] != "transformational_creativity":
        errors.append(f"{label}.task_family: expected `transformational_creativity`")
    if item["version"] != "v1":
        errors.append(f"{label}.version: expected `v1`")
    if item["domain"] not in VALID_DOMAINS:
        errors.append(f"{label}.domain: invalid domain `{item['domain']}`")
    require_non_empty_string(errors, f"{label}.primary_subdomain", item["primary_subdomain"])

    goals = item["goals"]
    if not isinstance(goals, list) or len(goals) != 3:
        errors.append(f"{label}.goals: expected list of 3 goal objects")
    else:
        for idx, goal in enumerate(goals, start=1):
            errors.extend(validate_goal(goal, f"{label}.goals[{idx}]", idx))

    rules = item["changeable_rules"]
    if not isinstance(rules, list) or len(rules) != 5:
        errors.append(f"{label}.changeable_rules: expected list of 5 rules")
        rules = []
    else:
        for idx, rule in enumerate(rules, start=1):
            errors.extend(validate_rule(rule, f"{label}.changeable_rules[{idx}]", idx))

    if rules:
        rule_domains = [rule["domain"] for rule in rules]
        rule_subdomains = [rule["subdomain"] for rule in rules]
        transformation_types = [rule["transformation_type"] for rule in rules]
        strengths = [rule["strength"] for rule in rules]

        derived_domain = rules[0]["domain"]
        derived_primary_subdomain = rules[0]["subdomain"]
        derived_secondary_domains = [
            domain for domain in ordered_unique(rule_domains[1:]) if domain != derived_domain
        ]
        derived_cross_domain_count = len(ordered_unique(rule_domains))
        derived_transformation_types = ordered_unique(transformation_types)
        derived_transformation_type_count = len(derived_transformation_types)
        derived_subdomains = ordered_unique(rule_subdomains)

        if item["domain"] != derived_domain:
            errors.append(
                f"{label}.domain: expected `{derived_domain}` from R1, got `{item['domain']}`"
            )
        if item["primary_subdomain"] != derived_primary_subdomain:
            errors.append(
                f"{label}.primary_subdomain: expected `{derived_primary_subdomain}` from R1"
            )
        if item["secondary_domains"] != derived_secondary_domains:
            errors.append(
                f"{label}.secondary_domains: expected {derived_secondary_domains}, got {item['secondary_domains']}"
            )
        if item["cross_domain_count"] != derived_cross_domain_count:
            errors.append(
                f"{label}.cross_domain_count: expected {derived_cross_domain_count}, got {item['cross_domain_count']}"
            )
        if item["transformation_type_count"] != derived_transformation_type_count:
            errors.append(
                f"{label}.transformation_type_count: expected {derived_transformation_type_count}, got {item['transformation_type_count']}"
            )

        if derived_cross_domain_count < 2:
            errors.append(f"{label}: must cover at least 2 top-level domains")
        if len(derived_subdomains) < 4:
            errors.append(f"{label}: must cover at least 4 subdomains")
        if derived_transformation_type_count < 3:
            errors.append(f"{label}: must cover at least 3 transformation types")

    metadata = item["metadata"]
    if not isinstance(metadata, dict):
        errors.append(f"{label}.metadata: expected object")
        metadata = {}

    if metadata:
        if metadata.get("rule_slots") != RULE_SLOTS_METADATA:
            errors.append(f"{label}.metadata.rule_slots: must match canonical slot mapping")

        if rules:
            expected_strength_profile = [rule["strength"] for rule in rules]
            if metadata.get("rule_strength_profile") != expected_strength_profile:
                errors.append(
                    f"{label}.metadata.rule_strength_profile: expected {expected_strength_profile}"
                )

            expected_transformation_types = ordered_unique(
                [rule["transformation_type"] for rule in rules]
            )
            if metadata.get("transformation_types") != expected_transformation_types:
                errors.append(
                    f"{label}.metadata.transformation_types: expected {expected_transformation_types}"
                )

            expected_subdomains = ordered_unique([rule["subdomain"] for rule in rules])
            if metadata.get("subdomains_covered") != expected_subdomains:
                errors.append(
                    f"{label}.metadata.subdomains_covered: expected {expected_subdomains}"
                )

        require_non_empty_string(errors, f"{label}.metadata.system_scope", metadata.get("system_scope"))
        require_non_empty_string(
            errors, f"{label}.metadata.difficulty_level", metadata.get("difficulty_level")
        )

        historical_prototype = metadata.get("historical_prototype")
        if item["source_axiom_id"].startswith("AX-SYN-"):
            if historical_prototype is not None:
                errors.append(
                    f"{label}.metadata.historical_prototype: synthetic items must use null"
                )
        elif not isinstance(historical_prototype, str) or not historical_prototype.strip():
            errors.append(
                f"{label}.metadata.historical_prototype: historical items must use a non-empty string"
            )

        decomposable = metadata.get("decomposable_versions")
        if not isinstance(decomposable, dict):
            errors.append(f"{label}.metadata.decomposable_versions: expected object")
        else:
            for key in (
                "single_constraint_ready",
                "double_constraint_ready",
                "triple_constraint_ready",
            ):
                if not isinstance(decomposable.get(key), bool):
                    errors.append(
                        f"{label}.metadata.decomposable_versions.{key}: expected boolean"
                    )

        quality_checks = metadata.get("quality_checks")
        if not isinstance(quality_checks, dict):
            errors.append(f"{label}.metadata.quality_checks: expected object")
        else:
            missing_quality_keys = QUALITY_CHECK_KEYS - set(quality_checks)
            for key in sorted(missing_quality_keys):
                errors.append(f"{label}.metadata.quality_checks: missing `{key}`")
            for key, value in quality_checks.items():
                if key in QUALITY_CHECK_KEYS and not isinstance(value, bool):
                    errors.append(
                        f"{label}.metadata.quality_checks.{key}: expected boolean"
                    )

    return errors, warnings


def validate_markdown_samples(path: Path):
    errors = []
    warnings = []
    text = path.read_text(encoding="utf-8")
    blocks = JSON_FENCE_RE.findall(text)
    if not blocks:
        return [f"{path}: no fenced ```json blocks found"], warnings

    for idx, block in enumerate(blocks, start=1):
        label = f"{path}#block{idx}"
        try:
            item = json.loads(block)
        except Exception as exc:
            errors.append(f"{label}: invalid JSON block: {exc}")
            continue
        block_errors, block_warnings = validate_benchmark_item(item, label)
        errors.extend(block_errors)
        warnings.extend(block_warnings)

    return errors, warnings


def validate_path(path: Path):
    if path.name == "颠覆性发现示例.json":
        return validate_prototype_pool(path)
    if path.name == "generation_catalog.json":
        return validate_generation_catalog(path)
    if path.suffix.lower() == ".md":
        return validate_markdown_samples(path)

    try:
        payload = load_json(path)
    except Exception as exc:
        return [f"{path}: failed to parse JSON: {exc}"], []

    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict) and (
            "transformative_discovery" in payload[0] or "broken_rule" in payload[0]
        ):
            return validate_prototype_pool(path)

        errors = []
        warnings = []
        for idx, item in enumerate(payload, start=1):
            item_errors, item_warnings = validate_benchmark_item(item, f"{path}[{idx}]")
            errors.extend(item_errors)
            warnings.extend(item_warnings)
        return errors, warnings

    return validate_benchmark_item(payload, str(path))


def main():
    parser = argparse.ArgumentParser(
        description="Validate Transformational Creativity prototype and benchmark assets."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Optional files to validate. Defaults to the prototype pool and sample markdown.",
    )
    args = parser.parse_args()

    default_paths = [
        Path("generation_catalog.json"),
        Path("颠覆性发现示例.json"),
        Path("精修后的样例.md"),
    ]
    paths = args.paths or default_paths

    all_errors = []
    all_warnings = []
    for path in paths:
        if not path.exists():
            all_errors.append(f"{path}: file does not exist")
            continue
        errors, warnings = validate_path(path)
        all_errors.extend(errors)
        all_warnings.extend(warnings)

    for warning in all_warnings:
        print(f"WARN  {warning}")
    for error in all_errors:
        print(f"ERROR {error}")

    if all_errors:
        print(f"\nValidation failed with {len(all_errors)} error(s).")
        return 1

    print("Validation passed.")
    if all_warnings:
        print(f"{len(all_warnings)} warning(s) emitted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
