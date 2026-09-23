# Data preparation and provenance

Paths below are relative to the release root. No third-party data, human annotation records, or model weights are redistributed in this tree.

## Included Transformation dataset

Canonical path:

`evalscope/dataprocess/transformation/generated/final_runs/transformation_eval_1235_all.json`

- 1,308 evaluation items from 327 parent scenarios.
- Four active-rule variants per scenario: 1, 2, 3, and 5 rules (327 items each).
- 55 historically anchored scenarios produce 220 items; 272 synthetic scenarios produce 1,088 items.
- Six domains: Cognitive-Representational (224), Engineered-System (188), Formal-Methodological (184), Living-System (228), Natural Physical (216), Social-Institutional (268).
- SHA-256: `35c25d8e92646f735c41a6c5ca40c4775f25c3371112754a50f5050cc4ca8c9d`.

The historical filename's `1235` denotes the rule-count ladder, not the number of items. A historical prototype is an understandable anchor for constructing a counterfactual task; it is not a gold answer to recover.

Each item includes a `candidate_id`, `parent_candidate_id`, `origin_dataset`, domain/subdomain, `scenario_text`, three `goals`, `constraint_count`, ordered `active_rule_ids`, corresponding `changeable_rules`, and construction `metadata`. Adapter prompting uses the task fields; generation metadata is not a correctness label.

Validate the release without network access:

```bash
python scripts/validate_transformation.py
```

The script checks the frozen byte hash, unique IDs, goal counts, domains, complete parent ladders, and prefix-consistent rule subsets. This is a structural integrity check, not a substitute for substantive expert quality review.

## Construction and derivation

The original generation code and prompts are under `evalscope/dataprocess/transformation/`. `Prompt.md` and `generation_catalog.json` define generation requirements and the taxonomy. The historical prototype pool and refined examples are preserved under their original Unicode filenames because the code references those filenames. `derive_transformation_eval_sets.py` expands complete five-rule source items into the four evaluation variants.

The source snapshot lacks the original `historical_items.json` and `synthetic_items.json` parent files. Do not claim an exact from-parent reconstruction of the released 1,308 items. To create *new* parents using a configured model, invoke the retained generators from their directory:

```bash
cd evalscope/dataprocess/transformation
python generate_transformation_dataset.py --help
python generate_random_synthetic_dataset.py --help
python validate_transformation_assets.py --help
python derive_transformation_eval_sets.py --help
```

Generation scripts require a local model-config JSON with `models` entries containing `name`, `model`, `api_url`, and `api_key`; these legacy construction clients read the key field directly rather than `api_key_env`. Keep that config private and do not commit generation logs/configs. Generation consumes API calls and is stochastic. Commands should explicitly set the prompt profile (`quality_v2`), selected model, temperature, refinement passes, concurrency, and output directory rather than relying on historical defaults.

After obtaining your own validated parent files:

```bash
python derive_transformation_eval_sets.py --historical-items /path/to/historical_items.json --random-items /path/to/synthetic_items.json --output-json /path/to/new_eval.json --output-manifest /path/to/new_manifest.json
```

New data are not the frozen release. Validate complete rule ladders with `scripts/validate_transformation.py --dataset /path/to/new_eval.json --allow-new-snapshot` from the repository root.

## External tasks

The following are the expected **prepared** paths. Acquiring a similarly named upstream file does not guarantee the same filtered subset, row order, or preprocessing as the paper. The handoff does not provide a verified source revision and immutable raw-to-final manifest for every external dataset.

| Task | Prepared path under `evalscope/` | Additional preparation |
| --- | --- | --- |
| RAT | `evalscope/benchmarks/rat/data/rat.json` | The retained converter reads `dataprocess/combination/rat/RAT.xlsx`; obtain the intended source workbook and its use terms. Excel conversion also requires `openpyxl`. |
| BATS | `evalscope/benchmarks/bats/data/bats_sampled.json` | Place the authorized BATS category text files under `dataprocess/combination/bats/`, preserving their category folders; run `create_bats_dataset.py` there. |
| Metaphor | `evalscope/benchmarks/metaphor/data/metaphor.json` | Obtain the MUNCH (Metaphor Understanding Challenge) `correct_answers/for_generation.csv`; place its source tree under `dataprocess/combination/Metaphor/metaphor-understanding-challenge/`; run the retained converter. The task is single-word metaphor paraphrasing, scored against acceptable replacements. |
| AUT | `custom_eval/text/qa/exploration/aut.json` | The retained Cambridge-AUT converter is in `dataprocess/combination/aut/`; obtain authorized input resources and check the resulting item list. Copy the prepared QA file to the expected path. Do not redistribute underlying participant responses without permission. |
| CreativeMath | `dataprocess/exploration/CreativeMath/data/subset.json` | Obtain the [CreativeMath source](https://github.com/JunyiYe/CreativeMath), respect its terms, and retain the intended subset and reference solutions. |
| CS4 | `dataprocess/exploration/cs4_benchmark/CS4_dataset/Story-based Base Stories.csv` | Obtain [CS4](https://github.com/anirudhlakkaraju/cs4_benchmark), retaining the expected constraints and story columns. The adapter handles the five constraint levels. |
| NeoCoder | `dataprocess/exploration/NeoCoder/datasets/CodeForce/NeoCoder/NeoCoder.json` | Obtain the source linked to the [NeoCoder paper](https://aclanthology.org/2025.naacl-long.141/), plus evaluator source, `test_cases_annotated.json`, and `human_solution_techniques.json`. Run generated code only in an isolated sandbox. |

The RAT/BATS/Metaphor/AUT converters are retained for transparency and portability; they were not rerun against absent source data during packaging. Source links listed above were recorded in the supplied source documentation, not freshly downloaded or audited for license changes.

AUT/DAT semantic scoring may additionally require configured embedding resources and/or judge access; weights and caches are deliberately excluded. Inspect the relevant adapter's `extra_params` rather than substituting a different embedding model without recording it. DAT is auxiliary historical code, not a ninth paper task.

## Dataset rights

The Transformation data are project-authored assets provided in the working source. No new data license has been granted during packaging. Confirm publication rights and select an explicit dataset license before public open-data release. External source data remain under their own terms; the framework's Apache license does not license them.
