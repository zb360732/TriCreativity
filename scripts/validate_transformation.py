"""Validate the supplied derived dataset without APIs or third-party packages."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evalscope/dataprocess/transformation/generated/final_runs/transformation_eval_1235_all.json"
EXPECTED_SHA256 = "35c25d8e92646f735c41a6c5ca40c4775f25c3371112754a50f5050cc4ca8c9d"
DOMAINS = {"Natural Physical Rules", "Living-System Rules", "Cognitive-Representational Rules", "Social-Institutional Rules", "Engineered-System Rules", "Formal-Methodological Rules"}


def validate(path=DATA, check_snapshot=True):
    payload = Path(path).read_bytes()
    records = json.loads(payload)
    assert isinstance(records, list) and records, "Dataset must be a nonempty list"
    ids = set()
    parents = defaultdict(list)
    for item in records:
        ident = item["candidate_id"]
        assert ident not in ids, f"Duplicate ID: {ident}"
        ids.add(ident)
        assert item["domain"] in DOMAINS, f"Unknown domain: {ident}"
        count = item["constraint_count"]
        assert count in {1, 2, 3, 5}, f"Invalid rule count: {ident}"
        assert len(item["changeable_rules"]) == count, f"Rule count mismatch: {ident}"
        expected_ids = [f"R{i}" for i in range(1, count + 1)]
        assert item["active_rule_ids"] == expected_ids, f"Active rule IDs: {ident}"
        assert [r["rule_id"] for r in item["changeable_rules"]] == expected_ids, f"Rule ordering: {ident}"
        assert len(item["goals"]) == 3, f"Goal count: {ident}"
        assert all(g.get("text", "").strip() for g in item["goals"]), f"Empty goal: {ident}"
        assert item["scenario_text"].strip(), f"Empty scenario: {ident}"
        parents[item["parent_candidate_id"]].append(item)
    for parent, variants in parents.items():
        assert sorted(x["constraint_count"] for x in variants) == [1, 2, 3, 5], f"Incomplete ladder: {parent}"
        full = next(x for x in variants if x["constraint_count"] == 5)
        for item in variants:
            assert item["scenario_text"] == full["scenario_text"], f"Changed parent scenario: {parent}"
            assert item["goals"] == full["goals"], f"Changed parent goals: {parent}"
            assert item["changeable_rules"] == full["changeable_rules"][:item["constraint_count"]], f"Non-prefix rules: {parent}"
    digest = hashlib.sha256(payload).hexdigest()
    if check_snapshot:
        assert len(records) == 1308 and len(parents) == 327, "Snapshot counts changed"
        assert digest == EXPECTED_SHA256, "Snapshot bytes differ from the supplied canonical data"
    return {"items": len(records), "parents": len(parents), "sha256": digest, "domains": dict(sorted(Counter(x["domain"] for x in records).items())), "origins": dict(sorted(Counter(x["origin_dataset"] for x in records).items())), "rule_counts": dict(sorted(Counter(x["constraint_count"] for x in records).items()))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--allow-new-snapshot", action="store_true", help="Validate a newly generated complete ladder without the frozen SHA/count assertion")
    args = parser.parse_args()
    print(json.dumps(validate(args.dataset, not args.allow_new_snapshot), indent=2))
