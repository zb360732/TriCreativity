# Offline paper analysis

`scripts/analyze_paper.py` implements the V7 task-composite equations and the 21-endpoint method analysis. It operates on supplied scores, writes a new JSON file, and records SHA-256 hashes of its input, configuration, and source. It does not call a model or modify existing reports.

## Environment and tests

Composites and review import use Python's standard library. Statistical analysis uses Python >=3.11 with:

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest discover -s tests -p test_paper_analysis.py -v
```

All 12 tests use synthetic data, including the actual AUT review metadata shape. Five statistical tests are explicitly skipped if NumPy is unavailable; install it to run the full suite.

## Model task composites

The input is a JSON object containing `aut_rounds: "cumulative"` and `models`. Each model maps all eight task IDs to their native aggregate fields. Required task and field names appear in `configs/paper_analysis_v7.json`. For example, the CreativeMath portion of a model is:

```json
"creative_math": {"correctness": 0.8, "coarse_novelty": 0.4, "fine_novelty": 0.2}
```

These example values produce `0.55`: one half correctness, one quarter coarse novelty, and one quarter fine novelty. The derived CreativeMath originality alias is not a third dimension. Supply aggregates after each task's native aggregation, including cumulative AUT rounds/top-decile originality and story-first CS4 means.

```bash
python scripts/analyze_paper.py composites --input model_aggregates.json --output outputs/task_composites.json
```

Ratios use divisor 1; Transformation and CS4 novelty use 5. AUT fluency/flexibility/originality use 155.9041/37.1296/194.4930; NeoCoder new-technique count uses 0.2806. Fields are averaged within dimensions before equally averaging supported dimensions. Zero stays zero and future values above empirical references are not clipped. Fixed-bound fields outside their valid ranges are rejected, as are missing fields, derived aliases, non-finite scores, and mixed task sets.

## Method input from EvalScope reviews

Create a JSON manifest listing every task/method/subset review file. Paths are relative to that manifest. A single entry looks like:

```json
{
  "aut_rounds": "first",
  "reviews": [
    {"task": "rat", "method": "direct", "subset": "rat_default", "path": "reviews/direct/rat_default.jsonl"}
  ]
}
```

This abbreviated example is not a complete run: include all eight tasks and seven methods in the configuration, and all five CS4 subsets. Subset names and item indices must identify the same instances across methods. The importer derives clusters from the source problem text for CreativeMath, `problem_id` for NeoCoder, `story_id` for CS4, and `parent_candidate_id` for Transformation. Each RAT/BATS/Metaphor/AUT item is its own cluster.

AUT imports `aut_fluency_r1`, `aut_flexibility_r1`, `aut_originality_r1`, and `aut_applicability`. If a review file comes from an explicitly single-round run and only has the unsuffixed fields, add `"aut_score_scope": "single_round"` to that file's manifest entry. This declaration must agree with its generation settings; the importer rejects conflicting multi-round metadata. It never silently treats cumulative fields as first-round scores.

```bash
python scripts/analyze_paper.py import-reviews --input review_manifest.json --output outputs/method_records.json
python scripts/analyze_paper.py methods --input outputs/method_records.json --output outputs/method_analysis.json
```

Alternatively supply canonical JSON directly:

```json
{
  "aut_rounds": "first",
  "records": [
    {"task": "rat", "method": "direct", "key": "rat_default:0", "cluster": "rat_default:0", "metrics": {"accuracy": 1}}
  ]
}
```

Again, all task/method records are required. Canonical inputs must preserve the source clusters described above. No scores are imputed and no items are silently dropped: duplicate keys, missing scores, inconsistent clusters, or unequal coverage stop the analysis. Errors must be resolved in the experiment records before publishing a result.

## Statistics

- Each native task–metric item is ranked separately, higher scores first, with average ranks for ties. The overall summary averages 21 ranks, not task composites.
- AUT originality averages the largest `ceil(0.1*n)` item scores and recomputes this selection in each resample. CS4 averages within each story, then across stories. Other point estimates are item-weighted.
- Resampling preserves paired source clusters. Defaults are 10,000 replicates and seed 20260916. TCE-minus-Direct effects use percentile bootstrap intervals and two-sided within-cluster method-label permutation tests, with a +1 Monte Carlo correction. Benjamini–Hochberg adjustment covers all 21 endpoints jointly.
- Outputs include rank intervals, bootstrap lowest-rank frequencies (with and without ties), equal-task/equal-category summaries, leave-one-task-out summaries, and coverage counts. Bootstrap frequencies are resampling summaries, not posterior probabilities.

`--replicates` and `--seed` permit explicit sensitivity/debug runs and are recorded in the output. The equations and statistical routines follow the paper analysis; the release contains no historical per-item scores, undocumented item-specific corrections, or replacements for missing judgments. Reconstructing published numerical tables requires the finalized experiment records.
