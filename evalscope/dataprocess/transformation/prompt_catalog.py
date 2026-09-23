#!/usr/bin/env python3
import csv
import json
import re
from pathlib import Path


DEFAULT_PROMPT_CATALOG_JSON = Path(__file__).with_name("prompt_catalog.json")
DEFAULT_PROMPT_CATALOG_CSV = Path(__file__).with_name("prompt_catalog.csv")
DEFAULT_PROMPT_MD = Path(__file__).with_name("Prompt.md")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def extract_prompt_block(prompt_md_path: Path, heading: str) -> str:
    text = read_text(prompt_md_path)
    pattern = rf"{re.escape(heading)}\s*```plain\s*(.*?)\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if not match:
        raise ValueError(f"failed to locate prompt block for heading `{heading}` in {prompt_md_path}")
    return match.group(1).strip()


def load_prompt_catalog(path: Path | None = None) -> dict:
    path = path or DEFAULT_PROMPT_CATALOG_JSON
    return json.loads(path.read_text(encoding="utf-8"))


def get_prompt_entry(catalog: dict, key: str) -> dict:
    for entry in catalog.get("prompts", []):
        if entry.get("key") == key:
            return entry
    raise KeyError(f"prompt key `{key}` not found in catalog")


def get_prompt_text(catalog: dict, key: str) -> str:
    return get_prompt_entry(catalog, key)["content"]


def write_prompt_catalog(json_path: Path, csv_path: Path, payload: dict) -> None:
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    fieldnames = [
        "key",
        "family",
        "route",
        "variant",
        "source",
        "format",
        "description",
        "content",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for entry in payload.get("prompts", []):
            writer.writerow({name: entry.get(name, "") for name in fieldnames})
