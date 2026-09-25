# TriCreativity — anonymous review code release

Anonymous review access: [Browse the code and data](https://anonymous.4open.science/r/TriCreativity-5635/README.md).

TriCreativity evaluates combinational, exploratory, and transformational creativity through task-specific metrics. This repository contains the custom benchmark adapters, scoring prompts, the Counterfactual Transformation (CFT) dataset, and the Taxonomy-Guided Creativity Elicitation (TCE) method with generic reasoning baselines. The task ID `transformation` is retained in the code.

This is a **curated research snapshot for anonymous review**, not the complete upstream EvalScope distribution. Historical implementation names such as `triskill` and `triskill_full` are retained for compatibility; they refer to the TCE implementation, not a separate paper contribution.

## Included and excluded

- **Included:** 1,308 Transformation items, their original generation/derivation/validation code and prompts, the paper-aligned V7 judge catalog, benchmark adapters, TCE routing/operators, generic baselines, offline tests, and portable composite/rank/statistical analysis.
- **Not included:** third-party task datasets or model weights, API credentials, original model generations, human annotation records, paper drafts, or Git history.
- The 1,308-item dataset is available immediately. The 55 historical and 272 synthetic *parent* files used before rule-count expansion are absent from this source snapshot. The derivation code is retained, but exact reconstruction of the existing dataset from those missing parent files is not claimed.
- Exact numerical replication requires model access, final run manifests, and the original generations. See [reproducibility scope](docs/REPRODUCIBILITY.md).

## Quick start: no network, no API, no installation

Use Python 3.10 or newer. From this repository root:

```bash
python scripts/check_release.py
python scripts/validate_transformation.py
python scripts/check_judge_prompt_alignment.py
python -m unittest discover -s tests -p test_judge_prompts.py -v
python -m unittest discover -s tests -p test_runtime_integrity.py -v
python scripts/run_offline_tests.py
python enhance/triskill_cli.py --task transformation --plan
python enhance/triskill_cli.py --task rat --prompt "Find one word connecting cottage, swiss, and cake."
```

These commands check source syntax, dataset integrity/schema, and mocked workflow behavior without evaluating a live model. The original workflow suite passes **60/60 tests**; the RAT rationale-fallback defect is fixed. An additional **15 runtime regression tests** cover strict judge verdicts, cache isolation, and actual model-call accounting. See [validation results](docs/VALIDATION.md).

The judge alignment check covers eight paper templates, 44 Transformation scoring anchors, and the actual prompt builders. Five additional regression tests cover alignment, prompt-aware caching, and independent score parsing/aggregation. See [judge protocol and updates](docs/JUDGE_PROMPTS.md).

`.gitattributes` preserves the frozen snapshot's bytes across Git checkouts; `SHA256SUMS` records all release files except itself. This prevents automatic newline conversion from invalidating the dataset integrity check.

## Installation for live evaluation

Create an isolated environment, then install the local customized framework:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ./evalscope
```

Dependencies are declared in `evalscope/requirements/framework.txt`; the upstream package metadata supports Python >=3.10. This snapshot does not contain a validated, fully pinned environment lock. A clean dependency installation and live API evaluation were not performed during release preparation. Optional upstream backends/extras are outside the tested release scope.

## Configure model access

Copy the examples to ignored local files:

```bash
python scripts/make_local_config.py
```

Edit `configs/models.local.json` and `configs/judges.local.json` to specify your endpoint and exact model IDs. Credentials are read from environment variables named by each entry's `api_key_env`; no API key belongs in committed code. `.env.example` documents the variables but is **not automatically loaded**. Set them through your shell or secret manager.

## Run Transformation

First inspect the generated command; this performs no API call:

```bash
python scripts/run_benchmark.py --task transformation --method direct --limit 2
```

After setting endpoints and credentials, explicitly execute:

```bash
python scripts/run_benchmark.py --task transformation --method direct --limit 2 --execute
python scripts/run_benchmark.py --task transformation --method tce --limit 2 --execute
python scripts/run_benchmark.py --task transformation --method self_refine --limit 2 --execute
```

Live generation and three-judge evaluation can incur substantial charges. Start with a small limit. `--limit none` runs a full task. The wrapper passes generation temperature 0.7 and maximum 2,048 output tokens explicitly; the Transformation/CreativeMath/CS4 judge temperature is set to 0.2. These are configured protocol parameters, not proof of an exact rerun of a historical experiment.

For other tasks, prepare their external assets before running the same wrapper. See [data preparation](docs/DATA.md), [execution and analysis](docs/REPRODUCIBILITY.md), and [security considerations](SECURITY.md).

## Analyze and package results

The offline [analysis entry point](docs/ANALYSIS.md) computes normalized dimension and task scores and **Overall: the equal-weight mean of eight unrounded task composites**. Separate profiles cover the 11-model table, the elicitation-method table, and the call-budget controls, including their AUT references. Supplementary outputs include 21-field mean ranks, paired source-cluster intervals, permutation tests, and joint Benjamini–Hochberg adjustment. Statistical analysis uses a NumPy-only dependency file; original scored records are supplied as inputs.

The [anonymous-release checklist](docs/ANONYMOUS_RELEASE.md) covers publishing and includes a checked ZIP builder. Local parsing and call-accounting fixes apply to new runs; they do not rewrite historical results.

## Repository layout

```text
configs/                         Credential-free endpoint/configuration examples
docs/                            Data, protocol, licensing, and validation notes
scripts/                         Safe release checks and documented launch helpers
enhance/triskill/                 TCE operators, routing, prompt and output handling
enhance/generic_baselines.py      Generic reasoning baselines
evalscope/evalscope/benchmarks/   Custom task adapters and original scoring logic
evalscope/dataprocess/transformation/
                                 Generation prompts, construction code, 1,308 items
evalscope/run/transformation_judge_prompt_experiments/
                                 Paper-aligned V7 Transformation judge catalog
```

The paper task set is RAT, BATS, Metaphor, AUT, CreativeMath, CS4, NeoCoder, and Transformation. DAT is retained as a historical auxiliary adapter and is not silently added to the paper task set.

## Licensing and anonymity

The vendored EvalScope code retains its upstream Apache-2.0 license and copyright notices; see [third-party notices](THIRD_PARTY_NOTICES.md). A blanket license for separately authored TCE code, dataset assets, and release helpers has **not** been selected on the authors' behalf; see [license status](LICENSE_STATUS.md). No additional permission is implied for externally acquired datasets.

This tree contains no author list or identifying source-repository URL. Anonymous hosting, commit identity, repository history, and future release assets must also be checked by the submitting authors. Official review guidance: [ICLR 2027 Author Guide](https://iclr.cc/Conferences/2027/AuthorGuidelines).
