#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


RULE_LADDERS = [
    ("single", ["R1"]),
    ("double", ["R1", "R2"]),
    ("triple", ["R1", "R2", "R3"]),
    ("five", ["R1", "R2", "R3", "R4", "R5"]),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Derive formal Transformational Creativity evaluation sets from full rule-pool items. "
            "Each source item becomes four benchmark variants: single, double, triple, and five."
        )
    )
    parser.add_argument(
        "--historical-items",
        type=Path,
        default=Path("generated/final_runs/historical_55_final/historical_items.json"),
    )
    parser.add_argument(
        "--random-items",
        type=Path,
        default=Path("generated/final_runs/random_272_final/synthetic_items.json"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("generated/final_runs/transformation_eval_1235_all.json"),
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=Path("generated/final_runs/transformation_eval_1235_manifest.json"),
    )
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ordered_unique(values):
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def derive_variant(item: dict, origin: str, variant_name: str, active_rule_ids: list[str]) -> dict:
    active_rules = [
        rule for rule in item["changeable_rules"] if rule.get("rule_id") in set(active_rule_ids)
    ]
    active_domains = ordered_unique(rule["domain"] for rule in active_rules)
    active_subdomains = ordered_unique(rule["subdomain"] for rule in active_rules)
    active_transformation_types = ordered_unique(rule["transformation_type"] for rule in active_rules)

    metadata = dict(item.get("metadata", {}))
    metadata["origin_dataset"] = origin
    metadata["parent_candidate_id"] = item["candidate_id"]
    metadata["parent_source_axiom_id"] = item["source_axiom_id"]
    metadata["constraint_profile"] = variant_name
    metadata["constraint_count"] = len(active_rule_ids)
    metadata["active_rule_ids"] = active_rule_ids
    metadata["available_rule_ids"] = [rule["rule_id"] for rule in item["changeable_rules"]]
    metadata["available_rule_count"] = len(item["changeable_rules"])
    metadata["subdomains_covered"] = active_subdomains
    metadata["transformation_types"] = active_transformation_types
    metadata["rule_strength_profile"] = [rule["strength"] for rule in active_rules]

    return {
        "candidate_id": f"{item['candidate_id']}-C{len(active_rule_ids)}-{''.join(active_rule_ids)}",
        "parent_candidate_id": item["candidate_id"],
        "source_axiom_id": item["source_axiom_id"],
        "task_family": item["task_family"],
        "version": item["version"],
        "origin_dataset": origin,
        "constraint_profile": variant_name,
        "constraint_count": len(active_rule_ids),
        "active_rule_ids": active_rule_ids,
        "domain": item["domain"],
        "primary_subdomain": item["primary_subdomain"],
        "secondary_domains": [domain for domain in active_domains if domain != item["domain"]],
        "cross_domain_count": len(active_domains),
        "transformation_type_count": len(active_transformation_types),
        "scenario_title": item["scenario_title"],
        "scenario_text": item["scenario_text"],
        "goals": item["goals"],
        "changeable_rules": active_rules,
        "metadata": metadata,
    }


def expand_items(items: list[dict], origin: str) -> list[dict]:
    derived = []
    for item in items:
        for variant_name, active_rule_ids in RULE_LADDERS:
            derived.append(derive_variant(item, origin, variant_name, active_rule_ids))
    return derived


def main():
    args = parse_args()
    historical_items = load_json(args.historical_items)
    random_items = load_json(args.random_items)

    derived_items = expand_items(historical_items, "historical") + expand_items(
        random_items, "random_synthetic"
    )
    derived_items.sort(key=lambda row: row["candidate_id"])

    manifest = {
        "historical_source_file": str(args.historical_items),
        "random_source_file": str(args.random_items),
        "rule_ladders": [
            {"constraint_profile": name, "active_rule_ids": active_rule_ids}
            for name, active_rule_ids in RULE_LADDERS
        ],
        "historical_parent_count": len(historical_items),
        "random_parent_count": len(random_items),
        "parent_item_count": len(historical_items) + len(random_items),
        "derived_item_count": len(derived_items),
        "expected_per_parent_variants": 4,
        "output_json": str(args.output_json),
    }

    write_json(args.output_json, derived_items)
    write_json(args.output_manifest, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
