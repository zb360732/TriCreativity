# Paper-aligned judge protocol

Protocol ID: `paper_v7_20260917_independent_dimensions`.

The current V7 paper is the source of truth for the executable judge prompts. The Three-Judge Scoring Prompts appendix supplies eight templates; the Transformation Data Construction and Scoring Rubric appendix supplies the four Transformation rubrics with eleven half-point anchors each. The English templates printed in the Chinese paper match those in the English paper.

## Source mapping

| Task | Paper material | Runtime location |
| --- | --- | --- |
| CreativeMath | Correctness, coarse novelty, and fine novelty templates | `evalscope/evalscope/benchmarks/creative_math/creative_math_adapter.py` |
| CS4 | Constraint satisfaction, quality, and novelty templates | `evalscope/evalscope/benchmarks/cs4/cs4_adapter.py` |
| Transformation | System/user templates and four full scoring rubrics | `evalscope/run/transformation_judge_prompt_experiments/prompt_catalog_strict_v10_psych_hard_no_completion_gate.json` |
| Transformation | Fallback scoring rubrics and runtime JSON shape/schema | `evalscope/evalscope/benchmarks/transformation/transformation_adapter.py` |

The Transformation user prompt expands the paper's instruction-body template with the item, answer, goal/rule identifiers, full rubrics, JSON shape, and JSON Schema. The catalog retains its historical filename and entry keys for existing configurations; its top-level version identifies the current protocol. Default adapter and launcher settings select this catalog.

## Changes in this update

- Transformation novelty and appropriateness are scored independently. Novelty measures representational departure beyond the supplied change and expected reconstruction. Appropriateness measures conditional rule-goal fit, execution, verification, and failure handling. A conventional framework can receive high appropriateness when it satisfies those criteria.
- All four catalog rubrics and adapter fallback rubrics use the paper's half-point anchors. Completion diagnostics remain evidence for judging each dimension; default scoring and aggregation preserve the four scores independently.
- CS4 novelty output instructions match the paper. Its constraint-satisfaction and quality templates, and all three CreativeMath templates, already matched and remain unchanged.
- CS4 and Transformation cache keys include a SHA-256 digest of the rendered judge prompt. This includes the model answer; Transformation also includes its system prompt, expanded rubrics, and schema. An identical prompt reuses its cached judgment; changed content triggers a new judgment. Existing cache records remain intact.

The scoring templates, construction prompts, dataset, and historical scores remain unchanged in the runtime-integrity update. The catalogs under `evalscope/dataprocess/transformation/` document dataset construction and serve a different role from the runtime answer-evaluation catalog above.

## Runtime integrity update

CreativeMath accepts only an explicit structured `YES` or `NO`. Empty, truncated, or malformed judgments trigger up to three attempts by default (`judge_max_retries=2` additional attempts), then fail explicitly. A valid `NO` remains a real vote. Correctness still requires all three judges to return `YES`; the release never substitutes two-judge consensus for a failed response.

CreativeMath cache keys now include the rendered prompt/answer and parsing protocol `creative_math_explicit_verdict_v1`, in addition to the existing stage and judge identity. Legacy cached judgments are isolated; malformed records marked successful are re-evaluated. Failed attempts are stored with failure status and no fabricated verdict. Use a new output directory when rescoring, because completed higher-level reports can otherwise bypass evaluation entirely.

## Offline verification

Run from the repository root:

```bash
python scripts/check_judge_prompt_alignment.py
python -m unittest discover -s tests -p test_judge_prompts.py -v
```

The checker compares actual source-level prompt builders and rubric constants with `tests/fixtures/paper_judge_prompts_v7.json`, the paper-derived snapshot. It ignores typesetting whitespace in templates and converts TeX prose dashes in anchors to plain hyphens. It checks runtime expansion and JSON shape/schema with local inputs. The regression suite additionally exercises the actual cache-calling methods and score parser/aggregation with mocked judges, requiring only Python's standard library.

Authors can compare against manuscript sources directly:

```bash
python scripts/check_judge_prompt_alignment.py --paper /path/to/main_v7_pending_review.tex --paper-zh /path/to/main_v7_zh_pending_review.tex
```

For a later paper revision, update the templates, rubrics, protocol ID, and snapshot together, then rerun these checks. Use a fresh output directory when re-evaluating saved model answers: prompt-aware judge caching handles individual judgments, while higher-level saved reports also need regeneration. This update was verified offline; new empirical scores require a live judge run.
