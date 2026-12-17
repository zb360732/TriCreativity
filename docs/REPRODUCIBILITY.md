# Reproducibility scope and execution

## What the package establishes

The release preserves the supplied Transformation dataset, TCE operators/adaptive routing, and generic baseline implementations. Judge prompts and Transformation scoring anchors are synchronized with the current V7 paper; the adapters use prompt-aware caches for the updated tasks. Structural checks, source parsing, CLI construction, and mocked tests run offline. See [judge protocol and updates](JUDGE_PROMPTS.md) for the source mapping and verification commands.

The complete original model outputs and human ratings are not included. The parent construction files for Transformation and verified raw-to-final manifests for all external datasets are unavailable in this snapshot. API model revisions and generation behavior may change. Exact numerical replication therefore requires additional final experiment artifacts and a pinned runtime/model configuration.

## Protocol versus historical defaults

The documented paper task set contains eight tasks; old fulltask scripts also mentioned DAT. The release wrapper exposes only the eight paper tasks. Old code variable names (`TriSkill`, `triskill_full`) are retained; the paper calls the reference workflow **Taxonomy-Guided Creativity Elicitation (TCE)**.

`scripts/run_benchmark.py` explicitly passes generation temperature 0.7, maximum output length 4,096, and random subset sampling seed 42 (when `--limit` is smaller than the dataset size, subsets are drawn uniformly at random without replacement instead of slicing the leading rows). The three model names in `configs/judges.example.json` match the current manuscript: `deepseek-v3.2`, `gpt-5.4`, and `gemini-3.1-pro-preview`. Their URLs are local placeholders, not active services. Configure endpoints and exact provider model IDs yourself. Transformation, CreativeMath, and CS4 receive judge temperature 0.2; scoring prompt lengths and token budgets remain visible in the command/configuration. Changes from these settings constitute a new run and must be recorded.

Historical script defaults are not asserted to be final-paper settings. In particular, simplified/debug scoring modes must not be substituted for `full` CreativeMath/CS4 or the Transformation LLM-judge mode when reporting benchmark results.

The current judge protocol is `paper_v7_20260917_independent_dimensions`. The Transformation catalog retains its historical filename and entry keys for configuration compatibility; its contents and fallback anchors follow the Transformation Data Construction and Scoring Rubric and Three-Judge Scoring Prompts appendices of V7. Construction-time validation catalogs retain their original role in generating the dataset. For a fresh evaluation, use a new output directory so that higher-level saved reports are regenerated as well as individual judgments.

## Methods

```bash
python scripts/run_benchmark.py --task transformation --method direct --limit 2
python scripts/run_benchmark.py --task transformation --method tce --limit 2
python scripts/run_benchmark.py --task transformation --method generic_creativity --limit 2
python scripts/run_benchmark.py --task transformation --method structured_cot --limit 2
python scripts/run_benchmark.py --task transformation --method self_consistency --limit 2
python scripts/run_benchmark.py --task transformation --method self_refine --limit 2
python scripts/run_benchmark.py --task transformation --method tree_of_thought --limit 2
```

These print commands. Add `--execute` only after checking the configuration and cost. Direct uses the retained parallel EvalScope runner. TCE uses `enhance/run_adaptive_eval.py`, which routes operators then delegates generation/cache/review to `run_combination_validation.py`. Generic baselines use the latter driver's `--baseline-method` option. The same evaluator is used for their saved predictions; the wrapper does not implement a new score.

The terminal `output_normalization` operator includes task-specific final generation and repair: AUT can supplement/polish uses, NeoCoder can check or repair code, and Transformation can render a final reconstruction. It is an execution step with possible model calls, followed by output formatting. New TCE artifacts record calls at the `generate` boundary in `llm_call_accounting` (`generate_boundary_v1`), including routing, seeds, operators, and terminal calls. `num_llm_calls` is the number of logical calls; HTTP retry attempts are reported separately where available. Provider token usage is included only when returned by the endpoint. Task-profile reuse is recorded as `task_profile_cache_hit`; historical cost tables are not recalculated from these new fields.

CreativeMath generation legally receives the first `k` reference solutions as part of its task prompt and must propose a different solution. Remaining held-out reference solutions and correctness/judge labels belong to evaluation. The workflow preserves this task-defined input boundary.

The generic methods have different numbers of model calls; equal per-call token limits do not imply equal total inference cost. Do not describe these example commands as a budget-matched comparison without accounting for observed calls/tokens and the actual experiment design.

## Analysis commands

After a live run has produced EvalScope reports, summarize the native metrics:

```bash
python evalscope/run/summarize_reports.py --run-dir outputs/transformation_direct --out-dir outputs/summary
```

For standalone TCE artifacts, the retained CLI supports auditing, prediction export, joining scores, and scored summaries:

```bash
python enhance/triskill_cli.py --task transformation --input /path/to/artifacts.jsonl --output outputs/audit.json --audit
python enhance/triskill_cli.py --task transformation --input /path/to/artifacts.jsonl --output outputs/predictions.json --to-predictions
python enhance/triskill_cli.py --task transformation --input /path/to/artifacts.jsonl --scores /path/to/scores.jsonl --output outputs/scored.jsonl --join-scores
python enhance/triskill_cli.py --task transformation --input outputs/scored.jsonl --output outputs/scored_summary.json --scored-summary --primary-score score
```

For normalized task scores and the task-equal Overall in the main tables, use `scripts/analyze_paper.py` as described in [analysis schemas and commands](ANALYSIS.md). The `models`, `methods`, and `budget_controls` profiles fix the relevant AUT round definitions and reference divisors. The method analysis also provides supplementary 21-field ranks and paired statistics. Inputs contain complete scored records or native aggregates; outputs preserve AUT/CS4 aggregation rules and record input/configuration hashes.

## Runtime and safety

The inherited dependency specification is not a tested lockfile. Offline tests were executed in the available local Python runtime; package installation and full EvalScope backend imports may require additional dependencies. See `VALIDATION.md`. Full multi-task execution requires the external data in `DATA.md`, model/judge services, and suitable compute. No GPU/runtime estimate is asserted from an unrun job.

Use isolated execution for code tasks. Never publish raw output directories without checking endpoint settings, prompts, reference data, and credentials. The ZIP intentionally excludes run outputs, annotator information, private model configurations, caches, and paper working files.
