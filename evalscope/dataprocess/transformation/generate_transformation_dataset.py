#!/usr/bin/env python3
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from validate_transformation_assets import (
    GOAL_SLOT_ORDER,
    QUALITY_CHECK_KEYS,
    RULE_SLOT_ORDER,
    RULE_SLOTS_METADATA,
    ordered_unique,
    validate_benchmark_item,
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_model_entry(models: list[dict], model_name: str | None) -> dict:
    if model_name:
        model_entry = next((m for m in models if m.get("name") == model_name), None)
        if not model_entry:
            raise ValueError(f"model `{model_name}` not found in models.json")
        return model_entry
    return models[0]


def load_historical_prompt(prompt_path: Path) -> str:
    text = prompt_path.read_text(encoding="utf-8")
    match = re.search(r"```plain\s*(.*?)\s*```", text, re.DOTALL)
    if not match:
        raise ValueError(f"failed to locate historical prompt block in {prompt_path}")
    return match.group(1).strip()


def extract_json_object(text: str) -> dict:
    text = extract_answer_content(text)

    fence_match = re.search(r"```json\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence_match:
        return json.loads(fence_match.group(1))

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("response does not contain a JSON object")
    return json.loads(text[start : end + 1])


def strip_think_blocks(text: str) -> str:
    return re.sub(r"<think>\s*.*?\s*</think>\s*", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def extract_answer_content(text: str) -> str:
    text = text.strip()

    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL | re.IGNORECASE)
    if match:
        return strip_think_blocks(match.group(1))

    open_match = re.search(r"<answer>\s*", text, re.IGNORECASE)
    if open_match:
        return strip_think_blocks(text[open_match.end() :]).replace("</answer>", "").strip()

    cleaned = strip_think_blocks(text)
    cleaned = re.sub(r"</?answer>", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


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


def canonicalize_item(item: dict, prototype: dict) -> dict:
    item = dict(item)

    item["source_axiom_id"] = prototype["source_axiom_id"]
    item["candidate_id"] = f"{prototype['source_axiom_id']}-SAMPLE-01"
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
            domain for domain in ordered_unique(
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
        metadata["historical_prototype"] = prototype["prototype_analysis"]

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


def build_system_prompt(base_prompt: str, prompt_profile: str, has_few_shot_examples: bool) -> str:
    parts = [
        base_prompt,
        (
            "Additional output language requirement:\n"
            "- Keep all JSON keys, enum values, slot names, domain names, subdomain names, "
            "and transformation type names exactly as specified in the schema.\n"
            "- Write all free-text fields in English, including scenario_title, "
            "scenario_text, goals[].text, changeable_rules[].text, system_scope, "
            "difficulty rationale if any, and historical_prototype summary.\n"
            "- Do not write Chinese prose unless it is part of the fixed file name or path."
        ),
    ]

    if prompt_profile == "quality_v1":
        parts.append(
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
    elif prompt_profile == "quality_v2":
        parts.append(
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

    if has_few_shot_examples:
        parts.append(
            "Few-shot anti-copy rule:\n"
            "- Learn structural quality and specificity from the examples, but do not copy their title pattern, "
            "fictional geography style, exact constraint families, wording cadence, or migration template unless "
            "the current prototype independently demands the same design."
        )

    return "\n\n".join(parts)


def select_few_shot_examples(
    few_shot_items: list[dict],
    prototype_lookup: dict[str, dict],
    few_shot_count: int,
    current_source_axiom_id: str,
    current_domain: str | None,
) -> list[dict]:
    if few_shot_count <= 0:
        return []

    prepared = []
    for item in few_shot_items:
        source_axiom_id = item.get("source_axiom_id")
        if not source_axiom_id or source_axiom_id == current_source_axiom_id:
            continue
        prototype = prototype_lookup.get(source_axiom_id)
        if not prototype:
            continue
        prepared.append(
            {
                "prototype": prototype,
                "item": item,
            }
        )

    if not prepared:
        return []

    start_idx = int(hashlib.sha1(current_source_axiom_id.encode("utf-8")).hexdigest(), 16) % len(prepared)
    rotated = prepared[start_idx:] + prepared[:start_idx]

    selected = []
    for prefer_different_domain in (True, False):
        for example in rotated:
            example_domain = example["item"].get("domain")
            if prefer_different_domain and current_domain and example_domain == current_domain:
                continue
            if example in selected:
                continue
            selected.append(example)
            if len(selected) >= few_shot_count:
                return selected
    return selected


def build_messages(
    base_prompt: str,
    catalog: dict,
    prototype: dict,
    prompt_profile: str,
    few_shot_examples: list[dict] | None = None,
) -> list[dict]:
    system_prompt = build_system_prompt(
        base_prompt,
        prompt_profile=prompt_profile,
        has_few_shot_examples=bool(few_shot_examples),
    )
    messages = [
        {
            "role": "system",
            "content": system_prompt,
        }
    ]
    for example in few_shot_examples or []:
        messages.append(
            {
                "role": "user",
                "content": (
                    "Here is one reference conversion example from a historical prototype to a "
                    "benchmark item. Learn the mapping pattern, structure, and level of detail. "
                    "Do not copy its content into the final answer.\n\n"
                    "Example historical prototype:\n"
                    f"{json.dumps(example['prototype'], ensure_ascii=False, indent=2)}"
                ),
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(example["item"], ensure_ascii=False, indent=2),
            }
        )

    messages.append(
        {
            "role": "user",
            "content": (
                "Use the following canonical generation catalog when choosing domains, "
                "subdomains, transformation types, slots, and constraint thresholds.\n\n"
                f"{json.dumps(catalog, ensure_ascii=False, indent=2)}\n\n"
                "Now convert the following historical prototype into exactly one benchmark item.\n"
                "Return JSON only.\n\n"
                f"{json.dumps(prototype, ensure_ascii=False, indent=2)}"
            ),
        }
    )
    return messages


def call_openai_compatible(
    api_base: str,
    api_key: str,
    model: str,
    messages: list[dict],
    temperature: float,
    timeout: int,
    max_tokens: int | None = None,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def build_refinement_messages(
    catalog: dict,
    prototype: dict,
    draft_item: dict,
    prompt_profile: str,
) -> list[dict]:
    return [
        {
            "role": "system",
            "content": (
                "You are revising a benchmark item for higher quality. Keep the JSON schema valid and "
                "return JSON only.\n"
                "- Preserve source_axiom_id, task_family, version, the five fixed rule slots, and the three fixed goal slots.\n"
                "- Keep Rule 1 directly grounded in the historical prototype.\n"
                "- Keep the scenario title and scenario text visibly anchored to the prototype's core rule shift; "
                "do not replace the main historical transformation with a merely downstream anecdote.\n"
                "- Improve realism, causal coherence, and scenario specificity.\n"
                "- Remove decorative or overly generic constraints.\n"
                "- Reduce unnecessary transformation-type inflation; if one weakly justified type can be removed "
                "without hurting difficulty, remove it.\n"
                "- Use the most specific difficulty label from the catalog.\n"
                "- Prefer natural diversity in title style, goal wording, and subdomain selection.\n"
                "- Do not blindly imitate repeated templates from prior outputs.\n"
                f"- Active profile: {prompt_profile}."
            ),
        },
        {
            "role": "user",
            "content": (
                "Revise the following draft benchmark item into a stronger final item.\n\n"
                "Historical prototype:\n"
                f"{json.dumps(prototype, ensure_ascii=False, indent=2)}\n\n"
                "Canonical generation catalog:\n"
                f"{json.dumps(catalog, ensure_ascii=False, indent=2)}\n\n"
                "Draft benchmark item:\n"
                f"{json.dumps(draft_item, ensure_ascii=False, indent=2)}"
            ),
        },
    ]


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def ensure_file(path: Path) -> None:
    path.touch(exist_ok=True)


def load_existing_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def generate_one(
    idx: int,
    total_selected: int,
    prototype: dict,
    prompt: str,
    catalog: dict,
    prompt_profile: str,
    few_shot_examples: list[dict],
    model_entry: dict,
    refiner_model_entry: dict | None,
    refine_passes: int,
    temperature: float,
    timeout: int,
    max_retries: int,
    sleep_seconds: float,
) -> dict:
    source_axiom_id = prototype["source_axiom_id"]
    messages = build_messages(
        prompt,
        catalog,
        prototype,
        prompt_profile=prompt_profile,
        few_shot_examples=few_shot_examples,
    )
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
            item = canonicalize_item(item, prototype)
            errors, warnings = validate_benchmark_item(item, source_axiom_id)
            if warnings:
                warnings = list(warnings)
            if errors:
                raise ValueError("; ".join(errors))

            refined_item = item
            refined_warnings = warnings
            if refiner_model_entry and refine_passes > 0:
                for refine_pass in range(1, refine_passes + 1):
                    try:
                        refinement_messages = build_refinement_messages(
                            catalog=catalog,
                            prototype=prototype,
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
                        candidate_item = canonicalize_item(candidate_item, prototype)
                        candidate_errors, candidate_warnings = validate_benchmark_item(
                            candidate_item, source_axiom_id
                        )
                        if candidate_errors:
                            raise ValueError("; ".join(candidate_errors))
                        refined_item = candidate_item
                        refined_warnings = list(candidate_warnings)
                    except Exception as refine_exc:
                        notes.append(
                            f"refinement pass {refine_pass} skipped for {source_axiom_id}: {refine_exc}"
                        )
                        break

            if refined_warnings:
                refined_item.setdefault("_warnings", refined_warnings)
            return {
                "status": "success",
                "idx": idx,
                "total_selected": total_selected,
                "source_axiom_id": source_axiom_id,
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
        "total_selected": total_selected,
        "source_axiom_id": source_axiom_id,
        "failure_record": {
            "source_axiom_id": source_axiom_id,
            "prototype": prototype,
            "error": last_error,
        },
        "attempt_errors": attempt_errors,
        "notes": notes,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Transformational Creativity items.")
    parser.add_argument("--model-config", type=Path, default=Path("models.json"))
    parser.add_argument("--prompt-file", type=Path, default=Path("Prompt.md"))
    parser.add_argument("--catalog-file", type=Path, default=Path("generation_catalog.json"))
    parser.add_argument("--prototype-file", type=Path, default=Path("颠覆性发现示例.json"))
    parser.add_argument("--few-shot-file", type=Path, default=Path("精修后的样例.json"))
    parser.add_argument("--few-shot-count", type=int, default=0)
    parser.add_argument("--model-name", default=None, help="Name field from models.json")
    parser.add_argument("--refiner-model-name", default=None, help="Optional revision model name from models.json")
    parser.add_argument("--refine-passes", type=int, default=0)
    parser.add_argument("--prompt-profile", default="baseline", choices=["baseline", "quality_v1", "quality_v2"])
    parser.add_argument("--source-axiom-ids", default=None, help="Comma-separated source_axiom_id list")
    parser.add_argument("--output-dir", type=Path, default=Path("generated"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=1, help="1-based inclusive")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.concurrency < 1:
        raise ValueError("--concurrency must be at least 1")
    if args.few_shot_count < 0:
        raise ValueError("--few-shot-count must be at least 0")
    if args.refine_passes < 0:
        raise ValueError("--refine-passes must be at least 0")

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

    prompt = load_historical_prompt(args.prompt_file)
    catalog = load_json(args.catalog_file)
    prototypes = load_json(args.prototype_file)
    prototype_lookup = {
        prototype["source_axiom_id"]: prototype
        for prototype in prototypes
        if "source_axiom_id" in prototype
    }
    few_shot_items = load_json(args.few_shot_file) if args.few_shot_count > 0 else []
    if args.source_axiom_ids:
        requested_ids = [value.strip() for value in args.source_axiom_ids.split(",") if value.strip()]
        requested_id_set = set(requested_ids)
        missing_ids = [source_id for source_id in requested_ids if source_id not in prototype_lookup]
        if missing_ids:
            raise ValueError(f"unknown source_axiom_id values: {missing_ids}")
        prototypes = [prototype_lookup[source_id] for source_id in requested_ids if source_id in requested_id_set]

    start_idx = max(args.start_index - 1, 0)
    end_idx = len(prototypes) if args.limit is None else min(len(prototypes), start_idx + args.limit)
    selected = prototypes[start_idx:end_idx]

    ensure_output_dir(args.output_dir)
    items_jsonl = args.output_dir / "historical_items.jsonl"
    failures_jsonl = args.output_dir / "historical_failures.jsonl"
    items_json = args.output_dir / "historical_items.json"
    failures_json = args.output_dir / "historical_failures.json"
    manifest_json = args.output_dir / "historical_manifest.json"
    ensure_file(items_jsonl)
    ensure_file(failures_jsonl)

    existing_items = load_existing_jsonl(items_jsonl) if args.resume else []
    completed_ids = {item["source_axiom_id"] for item in existing_items if "source_axiom_id" in item}
    failures = load_existing_jsonl(failures_jsonl) if args.resume else []

    generated_items_by_id = {
        item["source_axiom_id"]: item for item in existing_items if "source_axiom_id" in item
    }
    failure_records = failures[:]
    selected_source_ids = [prototype["source_axiom_id"] for prototype in selected]
    selected_source_id_set = set(selected_source_ids)
    extra_existing_items = [
        item
        for item in existing_items
        if item.get("source_axiom_id") not in selected_source_id_set
    ]

    total_selected = len(selected)
    pending = []
    for idx, prototype in enumerate(selected, start=1):
        source_axiom_id = prototype["source_axiom_id"]
        if source_axiom_id in completed_ids:
            print(f"[{idx}/{total_selected}] skip {source_axiom_id} (already generated)", flush=True)
            continue
        pending.append((idx, prototype))

    if pending:
        max_workers = min(args.concurrency, len(pending))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_context = {}
            for idx, prototype in pending:
                source_axiom_id = prototype["source_axiom_id"]
                few_shot_examples = select_few_shot_examples(
                    few_shot_items=few_shot_items,
                    prototype_lookup=prototype_lookup,
                    few_shot_count=args.few_shot_count,
                    current_source_axiom_id=source_axiom_id,
                    current_domain=prototype.get("domain"),
                )
                future = executor.submit(
                    generate_one,
                    idx,
                    total_selected,
                    prototype,
                    prompt,
                    catalog,
                    args.prompt_profile,
                    few_shot_examples,
                    model_entry,
                    refiner_model_entry,
                    args.refine_passes,
                    args.temperature,
                    args.timeout,
                    args.max_retries,
                    args.sleep_seconds,
                )
                future_to_context[future] = (idx, prototype)
                print(f"[{idx}/{total_selected}] generating {source_axiom_id}", flush=True)

            for future in as_completed(future_to_context):
                idx, prototype = future_to_context[future]
                source_axiom_id = prototype["source_axiom_id"]
                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "status": "failure",
                        "idx": idx,
                        "total_selected": total_selected,
                        "source_axiom_id": source_axiom_id,
                        "failure_record": {
                            "source_axiom_id": source_axiom_id,
                            "prototype": prototype,
                            "error": str(exc),
                        },
                        "attempt_errors": [],
                    }

                for attempt_error in result.get("attempt_errors", []):
                    print(
                        f"[{idx}/{total_selected}] attempt {attempt_error['attempt']} failed for "
                        f"{source_axiom_id}: {attempt_error['error']}",
                        flush=True,
                    )
                for note in result.get("notes", []):
                    print(f"[{idx}/{total_selected}] note {source_axiom_id}: {note}", flush=True)

                if result["status"] == "success":
                    item = result["item"]
                    append_jsonl(items_jsonl, item)
                    generated_items_by_id[source_axiom_id] = item
                    completed_ids.add(source_axiom_id)
                    print(f"[{idx}/{total_selected}] success {source_axiom_id}", flush=True)
                    continue

                failure_record = result["failure_record"]
                append_jsonl(failures_jsonl, failure_record)
                failure_records.append(failure_record)
                print(f"[{idx}/{total_selected}] final failure {source_axiom_id}", flush=True)

    ordered_generated_items = [
        generated_items_by_id[source_axiom_id]
        for source_axiom_id in selected_source_ids
        if source_axiom_id in generated_items_by_id
    ]
    all_generated_items = ordered_generated_items + extra_existing_items

    write_json(items_json, all_generated_items)
    write_json(failures_json, failure_records)
    write_json(
        manifest_json,
        {
            "task_family": "transformational_creativity",
            "route": "historical",
            "model_name": model_entry["name"],
            "model": model_entry["model"],
            "api_url": model_entry["api_url"],
            "prompt_profile": args.prompt_profile,
            "concurrency": args.concurrency,
            "few_shot_file": str(args.few_shot_file) if args.few_shot_count > 0 else None,
            "few_shot_count": args.few_shot_count,
            "refiner_model_name": refiner_model_entry["name"] if refiner_model_entry else None,
            "refiner_model": refiner_model_entry["model"] if refiner_model_entry else None,
            "refine_passes": args.refine_passes,
            "source_axiom_ids": requested_ids if args.source_axiom_ids else None,
            "prototype_count": len(selected),
            "generated_count": len(all_generated_items),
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
                "generated_count": len(all_generated_items),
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
