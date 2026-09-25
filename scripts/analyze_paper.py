"""Offline V7 task-equal scores and source-cluster method analysis.

The statistical functions follow the manuscript's frozen analysis. Inputs are
explicit, complete scored records; malformed/missing scores fail validation.
See docs/ANALYSIS.md for the JSON schema and aggregation boundaries.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/paper_analysis_v7.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def numeric(value, label):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{label}: expected a finite numeric score")
    if value < 0:
        raise ValueError(f"{label}: negative scores are outside the configured metrics")
    return float(value)


def fields(spec):
    return [field for dimension in spec["dimensions"].values() for field in dimension]


def validate_metrics(metrics, spec, label):
    expected = set(fields(spec))
    if not isinstance(metrics, dict) or set(metrics) != expected:
        raise ValueError(f"{label}: metrics must be exactly {sorted(expected)}")
    result = {name: numeric(metrics[name], f"{label}/{name}") for name in fields(spec)}
    empirical = set(spec.get("empirical_fields", []))
    for group in spec["dimensions"].values():
        for name, upper in group.items():
            if name not in empirical and result[name] > upper:
                raise ValueError(f"{label}/{name}: exceeds fixed score bound {upper}")
    return result


def composite(metrics, spec):
    metrics = validate_metrics(metrics, spec, "composite")
    dimensions = {
        name: sum(metrics[field] / divisor for field, divisor in group.items()) / len(group)
        for name, group in spec["dimensions"].items()
    }
    return {"dimensions": dimensions, "composite": sum(dimensions.values()) / len(dimensions)}


def comparison_specs(config, comparison, aut_rounds):
    profiles = config["normalization_profiles"]
    if comparison not in profiles:
        raise ValueError(f"Unknown comparison: {comparison}; choose {sorted(profiles)}")
    profile = profiles[comparison]
    if aut_rounds != profile["aut_rounds"]:
        raise ValueError(f"{comparison} comparison requires aut_rounds={profile['aut_rounds']!r}")
    specs = copy.deepcopy(config["tasks"])
    for task, overrides in profile["reference_divisors"].items():
        if task not in specs:
            continue
        for field, divisor in overrides.items():
            if field not in fields(specs[task]) or numeric(divisor, "reference divisor") <= 0:
                raise ValueError(f"Invalid reference divisor for {task}/{field}")
            for dimension in specs[task]["dimensions"].values():
                if field in dimension:
                    dimension[field] = divisor
    return specs


def score_summary(result, entity_key="model"):
    """Average unrounded task composites, giving each task the same weight."""
    overall = {entity: sum(t["composite"] for t in tasks.values()) / len(tasks)
               for entity, tasks in result.items()}
    rows = []
    for entity, tasks in result.items():
        value = overall[entity]
        rank = 1 + sum(v > value for v in overall.values()) + .5 * (sum(v == value for v in overall.values()) - 1)
        rows.append({entity_key: entity, "overall": value, "overall_rank": rank,
                     "task_scores": {task: item["composite"] for task, item in tasks.items()}})
    return sorted(rows, key=lambda row: -row["overall"])


def normalization_metadata(specs, comparison):
    return {"comparison": comparison, "overall": "arithmetic mean of unrounded task composites",
            "task_weight": 1 / len(specs), "task_count": len(specs),
            "reference_divisors": {task: {field: divisor for group in spec["dimensions"].values()
                                           for field, divisor in group.items()} for task, spec in specs.items()}}


def composites(payload, config):
    comparison = payload.get("comparison", "models")
    specs = comparison_specs(config, comparison, payload.get("aut_rounds"))
    mapping_key = "models" if comparison == "models" else "methods"
    models = payload.get(mapping_key)
    if not isinstance(models, dict) or not models:
        raise ValueError(f"Provide a nonempty {mapping_key} mapping")
    result = {}
    for model, tasks in models.items():
        if set(tasks) != set(specs):
            raise ValueError(f"{model}: all {len(specs)} configured tasks are required")
        result[model] = {task: composite(tasks[task], spec) for task, spec in specs.items()}
    return {"protocol": config["protocol"], "normalization": normalization_metadata(specs, comparison),
            mapping_key: result, "score_summary": score_summary(result, mapping_key[:-1])}


def cluster_id(task, key, meta):
    if task == "creative_math":
        problem = " ".join(str(meta.get("problem", "")).split())
        if not problem:
            raise ValueError("CreativeMath requires source problem text, not a competition-local number")
        return hashlib.sha256(problem.encode("utf-8")).hexdigest()
    field = {"neocoder": "problem_id", "cs4": "story_id", "transformation": "parent_candidate_id"}.get(task)
    value = meta.get(field) if field else key
    if value is None or value == "":
        raise ValueError(f"{task}/{key}: missing source-cluster field {field}")
    return str(value)


def import_reviews(manifest_path, config):
    """Export explicitly listed EvalScope review files to the canonical schema."""
    manifest_path = Path(manifest_path)
    manifest = read_json(manifest_path)
    if manifest.get("aut_rounds") != "first":
        raise ValueError("Method review manifest requires aut_rounds='first'")
    records, provenance = [], []
    for entry in manifest["reviews"]:
        task, method = entry["task"], entry["method"]
        if task not in config["tasks"] or method not in config["methods"]:
            raise ValueError(f"Unknown task/method: {task}/{method}")
        path = manifest_path.parent / entry["path"]
        # Stable dataset subset IDs must be supplied, independent of file location.
        subset = str(entry["subset"])
        provenance.append({"task": task, "method": method, "subset": subset, "sha256": digest(path)})
        for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample = row.get("sample_score") or {}
            value = (sample.get("score") or {}).get("value")
            if "index" not in row:
                raise ValueError(f"{subset}:{line_number}: missing item index")
            key = f"{subset}:{row['index']}"
            meta = sample.get("sample_metadata") or {}
            if isinstance(meta.get("item"), dict):
                meta = {**meta["item"], **meta}
            if task in {"rat", "metaphor", "bats"}:
                if isinstance(value, dict):
                    value = value.get(task + "_accuracy", value.get("accuracy"))
                metrics = {"accuracy": value}
            elif task == "aut":
                # Never silently substitute cumulative scores for first-round scores.
                single_round = entry.get("aut_score_scope") == "single_round"
                if single_round and meta.get("aut_round_count", 1) != 1:
                    raise ValueError(f"{key}: single-round declaration conflicts with review metadata")
                suffix = "" if single_round else "_r1"
                metrics = {name: value.get("aut_" + name + suffix) for name in ("fluency", "flexibility", "originality")}
                metrics["applicability"] = value.get("aut_applicability")
            elif task == "creative_math":
                metrics = {"correctness": value.get("correctness"), "coarse_novelty": value.get("coarse_grained_novelty"), "fine_novelty": value.get("fine_grained_novelty")}
            elif task == "neocoder":
                metrics = {"fluency": value.get("fluency"), "originality": value.get("originality", value.get("new_techniques")), "appropriateness": value.get("appropriateness", value.get("correctness"))}
            else:
                metrics = {name: value.get(name) for name in fields(config["tasks"][task])}
            metrics = validate_metrics(metrics, config["tasks"][task], f"{task}/{method}/{key}")
            records.append({"task": task, "method": method, "key": key, "cluster": cluster_id(task, key, meta), "metrics": metrics})
    payload = {"aut_rounds": "first", "source_files": provenance, "records": records}
    validate_records(payload, config)
    return payload


def validate_records(payload, config):
    if payload.get("aut_rounds") != "first":
        raise ValueError("Method analysis requires aut_rounds='first'")
    loaded = {task: {method: {} for method in config["methods"]} for task in config["tasks"]}
    for row in payload.get("records", []):
        task, method, key = row["task"], row["method"], row["key"]
        if task not in loaded or method not in loaded[task]:
            raise ValueError(f"Unknown task/method: {task}/{method}")
        if not isinstance(key, str) or not key or not isinstance(row.get("cluster"), str) or not row["cluster"]:
            raise ValueError("Each item requires nonempty string key and cluster")
        target = loaded[task][method]
        if key in target:
            raise ValueError(f"Duplicate item: {task}/{method}/{key}")
        metrics = validate_metrics(row["metrics"], config["tasks"][task], f"{task}/{method}/{key}")
        target[key] = {"cluster": row["cluster"], "values": list(metrics.values())}
    for task, methods in loaded.items():
        first = methods[config["methods"][0]]
        if not first:
            raise ValueError(f"No scored records for {task}")
        for method, rows in methods.items():
            if set(rows) != set(first):
                raise ValueError(f"{task}/{method}: coverage differs; supply complete aligned records")
            if any(rows[key]["cluster"] != first[key]["cluster"] for key in first):
                raise ValueError(f"{task}/{method}: inconsistent cluster identities")
        if task in {"aut", "rat", "metaphor", "bats"} and len({row["cluster"] for row in first.values()}) != len(first):
            raise ValueError(f"{task}: each input item must have its own source cluster")
    return loaded


def rankdata(a, axis=-1):
    import numpy as np
    a = np.moveaxis(np.asarray(a), axis, -1)
    ranks = (a[..., None, :] < a[..., :, None]).sum(axis=-1) + 1 + .5 * ((a[..., None, :] == a[..., :, None]).sum(axis=-1) - 1)
    return np.moveaxis(ranks, -1, axis)


def aggregate(array, task, dims):
    import numpy as np
    result = array.mean(axis=0)
    if task == "aut":
        j = dims.index("originality")
        k = max(1, math.ceil(len(array) * .1))
        result[:, j] = np.sort(array[:, :, j], axis=0)[-k:].mean(axis=0)
    return result


def prepare(task, methods, loaded, dims):
    import numpy as np
    keys = sorted(loaded[methods[0]])
    array = np.array([[loaded[m][k]["values"] for m in methods] for k in keys], dtype=float)
    groups = [loaded[methods[0]][k]["cluster"] for k in keys]
    unique = sorted(set(groups))
    indices = [np.flatnonzero(np.array(groups) == g) for g in unique]
    # AUT resampling uses singleton source clusters in the same order as keys.
    if task == "aut":
        unique, indices = groups, [np.array([i]) for i in range(len(keys))]
    sums = np.array([array[ix].sum(axis=0) for ix in indices])
    counts = np.array([len(ix) for ix in indices])
    if task == "cs4":
        array = sums / counts[:, None, None]
        sums, counts = array.copy(), np.ones(len(array), dtype=int)
    return dict(array=array, sums=sums, counts=counts, point=aggregate(array, task, dims), clusters=len(unique), dims=dims, items=len(keys))


def bootstrap(task, info, rng, reps):
    import numpy as np
    g = info["clusters"]
    boot = np.empty((reps,) + info["point"].shape)
    for start in range(0, reps, 100):
        n = min(100, reps - start)
        sample = rng.integers(0, g, size=(n, g))
        if task == "aut":
            a = info["array"][sample]
            scores = a.mean(axis=1)
            j = info["dims"].index("originality")
            k = max(1, math.ceil(g * .1))
            scores[:, :, j] = np.sort(a[:, :, :, j], axis=1)[:, -k:, :].mean(axis=1)
        else:
            scores = info["sums"][sample].sum(axis=1) / info["counts"][sample].sum(axis=1)[:, None, None]
        boot[start:start + n] = scores
    return boot


def permutation_p(task, info, rng, reps):
    import numpy as np
    observed = info["point"][0] - info["point"][1]
    hits = np.zeros(len(observed), dtype=int)
    g = info["clusters"]
    delta = info["sums"][:, 0] - info["sums"][:, 1]
    for start in range(0, reps, 100):
        n = min(100, reps - start)
        flip = rng.integers(0, 2, size=(n, g))
        if task == "aut":
            a = info["array"]
            left = np.where(flip[:, :, None], a[None, :, 1], a[None, :, 0])
            right = np.where(flip[:, :, None], a[None, :, 0], a[None, :, 1])
            diff = (left - right).mean(axis=1)
            j = info["dims"].index("originality")
            k = max(1, math.ceil(g * .1))
            diff[:, j] = np.sort(left[:, :, j], axis=1)[:, -k:].mean(axis=1) - np.sort(right[:, :, j], axis=1)[:, -k:].mean(axis=1)
        else:
            diff = ((1 - 2 * flip) @ delta) / info["counts"].sum()
        hits += (np.abs(diff) >= np.abs(observed)[None, :] - 1e-12).sum(axis=0)
    return (hits + 1) / (reps + 1)


def bh_adjust(values):
    import numpy as np
    ps = np.asarray(values, dtype=float)
    order = np.argsort(ps)
    adjusted = np.empty(len(ps))
    adjusted[order] = np.minimum(1, np.minimum.accumulate((ps[order] * len(ps) / np.arange(1, len(ps) + 1))[::-1])[::-1])
    return adjusted


def methods_analysis(payload, config, reps, seed):
    import numpy as np
    loaded = validate_records(payload, config)
    methods = config["methods"]
    specs = comparison_specs(config, "methods", payload.get("aut_rounds"))
    normalized = {method: {} for method in methods}
    rank_sum = np.zeros((reps, len(methods)))
    points, effects, coverage = [], [], []
    for ti, (task, spec) in enumerate(config["tasks"].items()):
        dims = fields(spec)
        ci = prepare(task, methods, loaded[task], dims)
        for mi, method in enumerate(methods):
            native = dict(zip(dims, ci["point"][mi].tolist()))
            normalized[method][task] = composite(native, specs[task])
        pi = prepare(task, ["tce", "direct"], loaded[task], dims)
        cb = bootstrap(task, ci, np.random.default_rng(seed + ti), reps)
        rank_sum += rankdata(-cb, axis=1).sum(axis=2)
        pb = bootstrap(task, pi, np.random.default_rng(seed + 100 + ti), reps)
        intervals = np.quantile(pb[:, 0] - pb[:, 1], [.025, .975], axis=0)
        pvals = permutation_p(task, pi, np.random.default_rng(seed + 200 + ti), reps)
        for j, dim in enumerate(dims):
            points.append({"task": task, "metric": dim, "scores": dict(zip(methods, ci["point"][:, j].tolist())), "ranks": dict(zip(methods, rankdata(-ci["point"][:, j]).tolist()))})
            effects.append({"task": task, "metric": dim, "delta_tce_minus_direct": float(pi["point"][0, j] - pi["point"][1, j]), "ci_low": float(intervals[0, j]), "ci_high": float(intervals[1, j]), "p": float(pvals[j])})
        coverage.append({"task": task, "items_per_method": ci["items"], "source_clusters": ci["clusters"]})
    for effect, p in zip(effects, bh_adjust([effect["p"] for effect in effects])):
        effect["p_bh"] = float(p)
    rank_boot = rank_sum / len(points)
    winners = np.isclose(rank_boot, rank_boot.min(axis=1)[:, None])
    unique = winners.sum(axis=1) == 1
    task_ranks = {task: {m: float(np.mean([p["ranks"][m] for p in points if p["task"] == task])) for m in methods} for task in config["tasks"]}
    summaries = []
    categories = sorted({spec["category"] for spec in config["tasks"].values()})
    for j, method in enumerate(methods):
        low, high = np.quantile(rank_boot[:, j], [.025, .975])
        category_ranks = [np.mean([p["ranks"][method] for p in points if config["tasks"][p["task"]]["category"] == category]) for category in categories]
        summaries.append({"method": method, "mean_rank": float(np.mean([p["ranks"][method] for p in points])), "ci_low": float(low), "ci_high": float(high), "bootstrap_lowest_including_ties": float(winners[:, j].mean()), "bootstrap_unique_lowest": float((winners[:, j] & unique).mean()), "equal_task_rank": float(np.mean([r[method] for r in task_ranks.values()])), "equal_category_rank": float(np.mean(category_ranks)), "leave_one_task_out": {task: float(np.mean([p["ranks"][method] for p in points if p["task"] != task])) for task in config["tasks"]}})
    return {"protocol": config["protocol"], "normalization": normalization_metadata(specs, "methods"),
            "score_summary": score_summary(normalized, "method"), "normalized_scores": normalized,
            "seed": seed, "replicates": reps, "fdr_family": len(effects), "pair_test": "two-sided source-cluster method-label permutation; +1 correction", "point_matrix": points, "paired_effects": effects, "rank_summary": sorted(summaries, key=lambda r: r["mean_rank"]), "task_ranks": task_ranks, "coverage": coverage, "source_files": payload.get("source_files", [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["composites", "import-reviews", "methods"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--replicates", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.output.resolve() in {args.input.resolve(), args.config.resolve()}:
        parser.error("Output must not replace an input or config")
    if args.output.exists():
        parser.error("Output already exists; choose a new output filename")
    config = read_json(args.config)
    try:
        if args.mode == "import-reviews":
            result = import_reviews(args.input, config)
        elif args.mode == "composites":
            result = composites(read_json(args.input), config)
        else:
            reps = args.replicates if args.replicates is not None else config["replicates"]
            seed = args.seed if args.seed is not None else config["seed"]
            if reps < 2 or seed < 0:
                raise ValueError("replicates must be >=2 and seed must be nonnegative")
            result = methods_analysis(read_json(args.input), config, reps, seed)
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    except ImportError:
        parser.error("Method statistics require NumPy: python -m pip install -r requirements-analysis.txt")
    result["provenance"] = {"input_sha256": digest(args.input), "config_sha256": digest(args.config), "script_sha256": digest(__file__), "python": sys.version.split()[0]}
    if args.mode == "methods":
        import numpy as np
        result["provenance"]["numpy"] = np.__version__
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    print(f"Wrote {args.mode} analysis to {args.output}")


if __name__ == "__main__":
    main()
