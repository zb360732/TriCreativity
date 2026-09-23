#!/usr/bin/env python3
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import sys
import time
import urllib.error
from pathlib import Path

from generate_transformation_dataset import call_openai_compatible, extract_json_object, load_json, resolve_model_entry
from validate_transformation_assets import (
    GOAL_SLOT_ORDER,
    QUALITY_CHECK_KEYS,
    RULE_SLOTS_METADATA,
    ordered_unique,
    validate_benchmark_item,
)


def load_random_prompt(prompt_path: Path) -> str:
    text = prompt_path.read_text(encoding="utf-8")
    match = re.search(
        r"# 2\. Generate Random Synthetic Item\s*```plain\s*(.*?)\s*```",
        text,
        re.DOTALL,
    )
    if not match:
        raise ValueError(f"failed to locate random synthetic prompt block in {prompt_path}")
    return match.group(1).strip()


def normalize_goals(goals):
    if not isinstance(goals, list):
        return goals
    if goals and isinstance(goals[0], str):
        return [
            {
                "goal_id": f"G{i}",
                "slot": GOAL_SLOT_ORDER[i - 1],
                "text": goal_text,
            }
            for i, goal_text in enumerate(goals[:3], start=1)
        ]
    return goals


def finalize_candidate_id(spec: dict) -> str:
    if spec.get("candidate_id"):
        return spec["candidate_id"]
    if spec.get("candidate_id_prefix"):
        return f"{spec['candidate_id_prefix']}-{int(spec.get('item_index_within_theme', 1)):02d}"
    return f"{spec['source_axiom_id']}-ITEM-{int(spec.get('item_index_within_theme', 1)):02d}"


def canonicalize_random_item(item: dict, spec: dict) -> dict:
    item = dict(item)
    item["source_axiom_id"] = spec["source_axiom_id"]
    item["candidate_id"] = finalize_candidate_id(spec)
    item["task_family"] = "transformational_creativity"
    item["version"] = "v1"

    if "goals" in item:
        item["goals"] = normalize_goals(item["goals"])

    rules = item.get("changeable_rules")
    if isinstance(rules, list) and len(rules) == 5:
        item["domain"] = rules[0].get("domain", item.get("domain"))
        item["primary_subdomain"] = rules[0].get("subdomain", item.get("primary_subdomain"))

        unique_domains = ordered_unique(
            [rule.get("domain") for rule in rules if isinstance(rule, dict) and rule.get("domain")]
        )
        item["cross_domain_count"] = len(unique_domains)
        item["secondary_domains"] = [
            domain
            for domain in ordered_unique(
                [
                    rule.get("domain")
                    for rule in rules[1:]
                    if isinstance(rule, dict) and rule.get("domain")
                ]
            )
            if domain != item["domain"]
        ]

        transformation_types = ordered_unique(
            [
                rule.get("transformation_type")
                for rule in rules
                if isinstance(rule, dict) and rule.get("transformation_type")
            ]
        )
        item["transformation_type_count"] = len(transformation_types)

        subdomains = ordered_unique(
            [
                rule.get("subdomain")
                for rule in rules
                if isinstance(rule, dict) and rule.get("subdomain")
            ]
        )

        metadata = item.setdefault("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
            item["metadata"] = metadata

        metadata["rule_slots"] = RULE_SLOTS_METADATA
        metadata["rule_strength_profile"] = [
            rule.get("strength") for rule in rules if isinstance(rule, dict)
        ]
        metadata["transformation_types"] = transformation_types
        metadata["subdomains_covered"] = subdomains
        metadata["historical_prototype"] = None

        if spec.get("system_scope_hint") and not metadata.get("system_scope"):
            metadata["system_scope"] = spec["system_scope_hint"]

        decomposable = metadata.get("decomposable_versions")
        if not isinstance(decomposable, dict):
            metadata["decomposable_versions"] = {
                "single_constraint_ready": True,
                "double_constraint_ready": True,
                "triple_constraint_ready": True,
            }

        quality_checks = metadata.get("quality_checks")
        if not isinstance(quality_checks, dict):
            quality_checks = {}
        for key in QUALITY_CHECK_KEYS:
            quality_checks.setdefault(key, True)
        metadata["quality_checks"] = quality_checks

    return item


def build_random_system_prompt(base_prompt: str, prompt_profile: str) -> str:
    parts = [
        base_prompt,
        (
            "Additional output language requirement:\n"
            "- Keep all JSON keys, enum values, slot names, domain names, subdomain names, "
            "and transformation type names exactly as specified in the schema.\n"
            "- Write all free-text fields in English, including scenario_title, scenario_text, "
            "goals[].text, changeable_rules[].text, and metadata.system_scope.\n"
            "- metadata.historical_prototype must be null.\n"
            "- Do not write Chinese prose unless it is part of a fixed file name or path."
        ),
    ]

    if prompt_profile == "quality_v1":
        parts.append(
            "Quality bar:\n"
            "- Prefer concrete operating systems with modules, actors, records, interfaces, and measurable failures.\n"
            "- Make Rules 2-5 downstream constraints created by Rule 1, not decorative diversity fillers.\n"
            "- Prefer 3-4 transformation types when natural; use 5 only if every type materially shapes the rebuild.\n"
            "- Keep the scenario benchmark-like, not literary."
        )
    elif prompt_profile == "quality_v2":
        parts.append(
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

    return "\n\n".join(parts)


def build_random_messages(base_prompt: str, catalog: dict, spec: dict, prompt_profile: str) -> list[dict]:
    steering = {
        key: value
        for key, value in spec.items()
        if key
        in {
            "target_domain",
            "target_subdomain",
            "shared_theme_marker",
            "variant_focus",
            "candidate_id_prefix",
            "source_axiom_id",
            "item_index_within_theme",
            "target_items_per_theme",
            "system_scope_hint",
            "banned_patterns",
            "prior_titles_or_items",
        }
        and value is not None
    }

    return [
        {
            "role": "system",
            "content": build_random_system_prompt(base_prompt, prompt_profile),
        },
        {
            "role": "user",
            "content": (
                "Use the following canonical generation catalog when choosing domains, subdomains, "
                "transformation types, slots, and difficulty labels.\n\n"
                f"{json.dumps(catalog, ensure_ascii=False, indent=2)}\n\n"
                "Now generate exactly one random synthetic benchmark item under the following steering input.\n"
                "Return JSON only.\n\n"
                f"{json.dumps(steering, ensure_ascii=False, indent=2)}"
            ),
        },
    ]


def build_random_refinement_messages(catalog: dict, spec: dict, draft_item: dict, prompt_profile: str) -> list[dict]:
    steering = {
        key: value
        for key, value in spec.items()
        if key
        in {
            "target_domain",
            "target_subdomain",
            "shared_theme_marker",
            "variant_focus",
            "source_axiom_id",
            "item_index_within_theme",
            "target_items_per_theme",
            "system_scope_hint",
            "banned_patterns",
            "prior_titles_or_items",
        }
        and value is not None
    }
    return [
        {
            "role": "system",
            "content": (
                "You are revising a random synthetic benchmark item for higher quality. Keep the JSON schema valid and "
                "return JSON only.\n"
                "- Preserve source_axiom_id, candidate_id, task_family, version, the five fixed rule slots, and the three fixed goal slots.\n"
                "- Preserve the requested target domain and target subdomain if they were specified.\n"
                "- Preserve metadata.historical_prototype as null.\n"
                "- Improve realism, causal coherence, and scenario specificity.\n"
                "- Remove decorative or overly generic constraints.\n"
                "- Reduce unnecessary transformation-type inflation; if one weakly justified type can be removed without hurting difficulty, remove it.\n"
                "- Keep sibling-item differentiation in mind when steering indicates a shared theme.\n"
                f"- Active profile: {prompt_profile}."
            ),
        },
        {
            "role": "user",
            "content": (
                "Revise the following random synthetic benchmark item into a stronger final item.\n\n"
                "Steering input:\n"
                f"{json.dumps(steering, ensure_ascii=False, indent=2)}\n\n"
                "Canonical generation catalog:\n"
                f"{json.dumps(catalog, ensure_ascii=False, indent=2)}\n\n"
                "Draft benchmark item:\n"
                f"{json.dumps(draft_item, ensure_ascii=False, indent=2)}"
            ),
        },
    ]


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def ensure_file(path: Path) -> None:
    path.touch(exist_ok=True)


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def build_default_specs(catalog: dict, items_per_theme: int, count: int | None) -> list[dict]:
    variant_focuses = [
        "dispatch and scheduling bottleneck",
        "measurement and validation bottleneck",
        "contract or obligation assignment bottleneck",
        "auditability and evidence bottleneck",
        "safety sequencing and emergency response bottleneck",
        "recovery workflow and rollback bottleneck",
        "interface translation and compatibility bottleneck",
        "institutional coordination and governance bottleneck",
    ]
    system_scope_hints = [
        "Use a concrete operating system with dispatch queues, handoff timing, and resource contention.",
        "Use a concrete operating system where classification, screening, calibration, or acceptance thresholds materially affect behavior.",
        "Use a concrete operating system where liability, service duty, authority, or execution obligation must be assigned precisely.",
        "Use a concrete operating system where review, traceability, logging, or legal/administrative proof changes what counts as a valid action.",
        "Use a concrete operating system where protective action sequencing, fallback behavior, or hazard containment changes system safety.",
        "Use a concrete operating system where service recovery, restart, rollback, or exception handling drives the rebuild challenge.",
        "Use a concrete operating system where legacy interfaces, message formats, records, or field devices constrain the migration path.",
        "Use a concrete operating system where multiple institutions must agree on one enforceable operating standard.",
    ]
    banned_templates = [
        "Do not reuse the exact abstract Rule 1 logic from earlier siblings in this theme.",
        "Do not let this sibling become a near-paraphrase of another sibling under the same subdomain.",
    ]

    specs = []
    for domain_entry in catalog["domains"]:
        domain_code = domain_entry["domain_code"]
        domain_name = domain_entry["domain"]
        for sub_idx, subdomain_entry in enumerate(domain_entry["subdomains"], start=1):
            subdomain_name = subdomain_entry["subdomain"]
            source_axiom_id = f"AX-SYN-{domain_code}-{sub_idx:03d}"
            shared_theme_marker = slugify(f"{domain_code}_{subdomain_name}")
            candidate_id_prefix = f"{source_axiom_id}-ITEM"
            for item_idx in range(1, items_per_theme + 1):
                focus_idx = (item_idx - 1) % len(variant_focuses)
                specs.append(
                    {
                        "source_axiom_id": source_axiom_id,
                        "target_domain": domain_name,
                        "target_subdomain": subdomain_name,
                        "shared_theme_marker": shared_theme_marker,
                        "variant_focus": variant_focuses[focus_idx],
                        "item_index_within_theme": item_idx,
                        "target_items_per_theme": items_per_theme,
                        "candidate_id_prefix": candidate_id_prefix,
                        "system_scope_hint": system_scope_hints[focus_idx],
                        "banned_patterns": banned_templates,
                    }
                )
                if count is not None and len(specs) >= count:
                    return specs
    return specs


def generate_one_random(
    idx: int,
    total: int,
    spec: dict,
    prompt: str,
    catalog: dict,
    prompt_profile: str,
    model_entry: dict,
    refiner_model_entry: dict | None,
    refine_passes: int,
    temperature: float,
    timeout: int,
    max_retries: int,
    sleep_seconds: float,
) -> dict:
    messages = build_random_messages(prompt, catalog, spec, prompt_profile)
    last_error = None
    attempt_errors = []
    notes = []

    for attempt in range(1, max_retries + 2):
        try:
            response_text = call_openai_compatible(
                api_base=model_entry["api_url"],
                api_key=model_entry.get("api_key", ""),
                model=model_entry["model"],
                messages=messages,
                temperature=temperature,
                timeout=timeout,
            )
            item = extract_json_object(response_text)
            item = canonicalize_random_item(item, spec)

            errors = []
            if spec.get("target_domain") and item.get("domain") != spec["target_domain"]:
                errors.append(
                    f"domain mismatch: expected `{spec['target_domain']}`, got `{item.get('domain')}`"
                )
            if spec.get("target_subdomain") and item.get("primary_subdomain") != spec["target_subdomain"]:
                errors.append(
                    "primary_subdomain mismatch: expected "
                    f"`{spec['target_subdomain']}`, got `{item.get('primary_subdomain')}`"
                )
            item_errors, warnings = validate_benchmark_item(item, item["candidate_id"])
            errors.extend(item_errors)
            if errors:
                raise ValueError("; ".join(errors))

            refined_item = item
            refined_warnings = list(warnings)
            if refiner_model_entry and refine_passes > 0:
                for refine_pass in range(1, refine_passes + 1):
                    try:
                        refinement_messages = build_random_refinement_messages(
                            catalog=catalog,
                            spec=spec,
                            draft_item=refined_item,
                            prompt_profile=prompt_profile,
                        )
                        refined_response_text = call_openai_compatible(
                            api_base=refiner_model_entry["api_url"],
                            api_key=refiner_model_entry.get("api_key", ""),
                            model=refiner_model_entry["model"],
                            messages=refinement_messages,
                            temperature=min(temperature, 0.2),
                            timeout=timeout,
                        )
                        candidate_item = extract_json_object(refined_response_text)
                        candidate_item = canonicalize_random_item(candidate_item, spec)
                        candidate_errors = []
                        if spec.get("target_domain") and candidate_item.get("domain") != spec["target_domain"]:
                            candidate_errors.append(
                                f"domain mismatch: expected `{spec['target_domain']}`, got `{candidate_item.get('domain')}`"
                            )
                        if spec.get("target_subdomain") and candidate_item.get("primary_subdomain") != spec["target_subdomain"]:
                            candidate_errors.append(
                                "primary_subdomain mismatch: expected "
                                f"`{spec['target_subdomain']}`, got `{candidate_item.get('primary_subdomain')}`"
                            )
                        item_errors, candidate_warnings = validate_benchmark_item(
                            candidate_item, candidate_item["candidate_id"]
                        )
                        candidate_errors.extend(item_errors)
                        if candidate_errors:
                            raise ValueError("; ".join(candidate_errors))
                        refined_item = candidate_item
                        refined_warnings = list(candidate_warnings)
                    except Exception as refine_exc:
                        notes.append(
                            f"refinement pass {refine_pass} skipped for {spec['candidate_id_prefix']}-{spec['item_index_within_theme']:02d}: {refine_exc}"
                        )
                        break

            if refined_warnings:
                refined_item.setdefault("_warnings", refined_warnings)
            return {
                "status": "success",
                "idx": idx,
                "candidate_id": refined_item["candidate_id"],
                "item": refined_item,
                "attempt_errors": attempt_errors,
                "notes": notes,
            }
        except Exception as exc:
            last_error = str(exc)
            attempt_errors.append({"attempt": attempt, "error": last_error})
            if attempt <= max_retries:
                time.sleep(sleep_seconds)
                continue

    return {
        "status": "failure",
        "idx": idx,
        "candidate_id": finalize_candidate_id(spec),
        "failure_record": {
            "candidate_id": finalize_candidate_id(spec),
            "source_axiom_id": spec["source_axiom_id"],
            "spec": spec,
            "error": last_error,
        },
        "attempt_errors": attempt_errors,
        "notes": notes,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Generate random synthetic Transformational Creativity items.")
    parser.add_argument("--model-config", type=Path, default=Path("models.local_http.json"))
    parser.add_argument("--prompt-file", type=Path, default=Path("Prompt.md"))
    parser.add_argument("--catalog-file", type=Path, default=Path("generation_catalog.json"))
    parser.add_argument("--spec-file", type=Path, default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--refiner-model-name", default=None)
    parser.add_argument("--refine-passes", type=int, default=0)
    parser.add_argument("--prompt-profile", default="quality_v2", choices=["baseline", "quality_v1", "quality_v2"])
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--items-per-theme", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("generated/random_synthetic_preview"))
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.count is not None and args.count < 1:
        raise ValueError("--count must be at least 1")
    if args.items_per_theme < 1:
        raise ValueError("--items-per-theme must be at least 1")
    if args.concurrency < 1:
        raise ValueError("--concurrency must be at least 1")

    model_config = load_json(args.model_config)
    models = model_config.get("models", [])
    if not models:
        raise ValueError(f"no models found in {args.model_config}")

    model_entry = resolve_model_entry(models, args.model_name)
    refiner_model_entry = (
        resolve_model_entry(models, args.refiner_model_name)
        if args.refiner_model_name
        else None
    )

    prompt = load_random_prompt(args.prompt_file)
    catalog = load_json(args.catalog_file)

    if args.spec_file:
        specs = load_json(args.spec_file)
        if not isinstance(specs, list):
            raise ValueError(f"{args.spec_file} must contain a JSON list")
    else:
        specs = build_default_specs(catalog, args.items_per_theme, args.count)

    if args.count is not None:
        specs = specs[: args.count]
    for spec in specs:
        if "source_axiom_id" not in spec:
            raise ValueError(f"spec missing source_axiom_id: {spec}")
        spec["candidate_id"] = finalize_candidate_id(spec)

    ensure_output_dir(args.output_dir)
    items_jsonl = args.output_dir / "synthetic_items.jsonl"
    failures_jsonl = args.output_dir / "synthetic_failures.jsonl"
    items_json = args.output_dir / "synthetic_items.json"
    failures_json = args.output_dir / "synthetic_failures.json"
    manifest_json = args.output_dir / "synthetic_manifest.json"
    ensure_file(items_jsonl)
    ensure_file(failures_jsonl)

    generated_items = []
    failure_records = []

    with ThreadPoolExecutor(max_workers=min(args.concurrency, len(specs))) as executor:
        future_to_spec = {}
        for idx, spec in enumerate(specs, start=1):
            future = executor.submit(
                generate_one_random,
                idx,
                len(specs),
                spec,
                prompt,
                catalog,
                args.prompt_profile,
                model_entry,
                refiner_model_entry,
                args.refine_passes,
                args.temperature,
                args.timeout,
                args.max_retries,
                args.sleep_seconds,
            )
            future_to_spec[future] = spec
            print(f"[{idx}/{len(specs)}] generating {spec['candidate_id']}", flush=True)

        for future in as_completed(future_to_spec):
            spec = future_to_spec[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "status": "failure",
                    "idx": -1,
                    "candidate_id": spec["candidate_id"],
                    "failure_record": {
                        "candidate_id": spec["candidate_id"],
                        "source_axiom_id": spec["source_axiom_id"],
                        "spec": spec,
                        "error": str(exc),
                    },
                    "attempt_errors": [],
                    "notes": [],
                }

            for attempt_error in result.get("attempt_errors", []):
                print(
                    f"[{result['candidate_id']}] attempt {attempt_error['attempt']} failed: "
                    f"{attempt_error['error']}",
                    flush=True,
                )
            for note in result.get("notes", []):
                print(f"[{result['candidate_id']}] note: {note}", flush=True)

            if result["status"] == "success":
                append_jsonl(items_jsonl, result["item"])
                generated_items.append(result["item"])
                print(f"[{result['candidate_id']}] success", flush=True)
            else:
                append_jsonl(failures_jsonl, result["failure_record"])
                failure_records.append(result["failure_record"])
                print(f"[{result['candidate_id']}] final failure", flush=True)

    generated_items.sort(key=lambda item: item["candidate_id"])
    failure_records.sort(key=lambda item: item["candidate_id"])

    write_json(items_json, generated_items)
    write_json(failures_json, failure_records)
    write_json(
        manifest_json,
        {
            "task_family": "transformational_creativity",
            "route": "random_synthetic",
            "model_name": model_entry["name"],
            "model": model_entry["model"],
            "api_url": model_entry["api_url"],
            "prompt_profile": args.prompt_profile,
            "concurrency": args.concurrency,
            "refiner_model_name": refiner_model_entry["name"] if refiner_model_entry else None,
            "refiner_model": refiner_model_entry["model"] if refiner_model_entry else None,
            "refine_passes": args.refine_passes,
            "count": len(specs),
            "items_per_theme": args.items_per_theme,
            "spec_file": str(args.spec_file) if args.spec_file else None,
            "generated_count": len(generated_items),
            "failure_count": len(failure_records),
            "output_files": {
                "items_jsonl": str(items_jsonl),
                "items_json": str(items_json),
                "failures_jsonl": str(failures_jsonl),
                "failures_json": str(failures_json),
            },
        },
    )

    print(
        json.dumps(
            {
                "generated_count": len(generated_items),
                "failure_count": len(failure_records),
                "output_dir": str(args.output_dir),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.URLError as exc:
        print(f"network_error: {exc}", file=sys.stderr)
        raise
