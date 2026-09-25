# Release validation record

## 2026-09-25 task-equal Overall update

The analysis regression suite passes **18/18 tests** with NumPy. Added checks cover equal task weights despite different metric counts, unrounded Overall, exact-tie ranks, comparison-specific AUT references, incomplete-input rejection, and agreement between record-based method summaries and aggregate-based composites. The full release regression suite passes **42/42 tests**, the original TCE suite passes **60/60**, and all 56 task/method launcher combinations pass parser checks.

Using the existing native aggregate records, the updated scorer reproduces all eight task composites and Overall for the 11 models, seven elicitation methods, and four call-budget controls, within numerical tolerance of `1e-12`. This checks the aggregation implementation, not a rerun of generation or judging. This update makes no model calls or changes to benchmark scores.

## Original release validation

The 2026-09-19 release was checked offline on Windows with Python 3.12 and NumPy 2.3.5 for statistical tests. No model API call, external dataset download, or experimental rerun was performed. The prior release remains separate.

| Check | Result |
| --- | --- |
| Parse retained Python source and JSON assets | Passed: 271 Python files and 11 JSON files. Two inherited string-literal warnings were removed without changing their interpreted values. |
| Canonical Transformation integrity | Passed: 1,308 items, 327 complete parent ladders, six domains, unchanged SHA-256. |
| Original prototype/catalog/example validator | Passed from `evalscope/dataprocess/transformation/`. |
| Current V7 paper versus executable judge prompts | Passed: 16 checks covering eight templates in both language versions, 44 half-point anchors, catalog/fallback agreement, runtime expansion/schema, and adapter/launcher defaults. |
| Judge alignment/cache/scoring regression suite | Passed: 5 tests, including legacy-cache isolation, unchanged-prompt reuse, answer/system/rubric change detection, and independent score parsing/aggregation. |
| Original TCE mocked unit suite | **60/60 passed**, including the retained RAT rationale-fallback regression. |
| Runtime integrity regression tests | **15/15 passed**: strict verdicts, bounded retries, cache isolation, actual generation/routing/terminal calls, HTTP retries, and available provider usage. |
| Paper analysis tests | **12/12 passed** with NumPy: dimension weights, fixed divisors/ranges, actual AUT review shape, coverage/cluster checks, ties, top-decile AUT, story-first CS4, BH adjustment, and paired deterministic resampling. Synthetic inputs only. |
| Release helper guards | **4/4 passed**: three distinct judges, placeholder rejection, private-file rejection, Git/output exclusion. |
| Launcher parser compatibility | Passed: all 56 task/method combinations (8 tasks × 7 methods) accepted by the original argument parsers. This does not execute a backend. |
| Standalone TCE plan and adaptive-runner help | Passed without API calls. |
| Construction/derivation/summarization CLI help | Passed without API calls. |
| Package build | Offline wheel build passed using `pip wheel --no-index --no-deps --no-build-isolation` on a disposable copy. This verifies build metadata and package assembly, not backend dependencies. |
| Full direct-runner import/help | Requires the declared framework dependencies; the offline test runtime has no `modelscope` installation. |
| Clean dependency install, live inference, live judge scoring, exact paper tables | **Not run.** |

## Resolved defects and run provenance

CreativeMath parsing failures now fail explicitly after bounded retries, instead of becoming successful `NO` votes. Its cache binds the prompt/answer and parsing version. Three judges remain required by the paper launcher. RAT explanation text is no longer misread as a one-word answer. New TCE call counts include actual routing, generation, and terminal repair calls; HTTP attempts and provider usage are separately recorded. Historical results and cost tables were not modified.

The repository contains the analysis implementation and the supplied Transformation data. Finalized per-item experiment scores, all original generations, parent construction inputs, and human annotation records are outside this snapshot; they are required for exact historical numerical replication. See [reproducibility scope](REPRODUCIBILITY.md).

## Re-run checks

```bash
python scripts/check_release.py
python scripts/validate_transformation.py
python scripts/check_judge_prompt_alignment.py
python -m unittest discover -s tests -p test_judge_prompts.py -v
python -m unittest discover -s tests -p test_runtime_integrity.py -v
python -m unittest discover -s tests -p test_release_helpers.py -v
python -m unittest discover -s tests -p test_paper_analysis.py -v
python scripts/test_launch.py
python scripts/check_gitignore.py
python scripts/run_offline_tests.py
```

Install `requirements-analysis.txt` to run all statistical tests. `check_gitignore.py` requires Git and uses disposable metadata; it does not initialize repository history. Before public hosting, follow [the anonymous-release checklist](ANONYMOUS_RELEASE.md), including commit identity and signed-out access checks.
