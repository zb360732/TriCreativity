# Release preparation changes

Changes were made only in a separate staging copy. The original research workspace and paper were not modified.

## Initial snapshot preparation

1. Selected custom task adapters and their framework support code; excluded unrelated benchmark registrations, model deployments, demos, generated reports, private data, and irrelevant video-model resources.
2. Preserved the upstream Apache license, source notices, and upstream package metadata. No new blanket license was applied to project-specific assets.
3. Retained the canonical 1,308-item Transformation JSON byte-for-byte. The runtime catalog uses the paper-aligned V7 scoring protocol while retaining its historical filename. The construction prompt catalog's machine-specific source-path metadata was changed to `Prompt.md`; construction prompt contents were not rewritten.
4. Replaced private machine fallback paths in the CreativeMath, CS4, and NeoCoder adapters with repository-relative defaults/environment overrides. The parallel runner now honors `EVALSCOPE_JUDGE_CONFIG` instead of requiring a fixed local config filename.
5. Changed only input/output locations and the BATS interpreter shebang in retained external-data preparation scripts. Dataset conversion and sampling formulas were not redesigned.
6. Added credential-free examples, an opt-in execution wrapper, syntax/data checks, parser compatibility tests, and release documentation. Removed stale adapter README files describing obsolete judge models or simplified scoring as the recommended evaluation.
7. Kept the original TCE unit tests unchanged, including the rationale-fallback test that exposed an implementation defect. The 2026-09-19 update fixes that defect; all 60 original tests now pass.

## Runtime and release update, 2026-09-19

- CreativeMath requires explicit structured verdicts, retries malformed responses within a finite bound, and preserves three-judge scoring. Prompt/answer/protocol-aware caches isolate old parsing behavior.
- Actual TCE model-call accounting covers routing, generation, and terminal repair. HTTP attempts and returned token usage are tracked separately. Existing outputs and historical cost values are unchanged.
- The RAT fallback selects answer evidence rather than the first word of explanatory prose.
- Portable analysis covers task composites, the 21 method endpoints, source-cluster resampling/permutation, and joint BH adjustment, with explicit input validation and hashes.
- The launcher validates model configuration and three distinct judges. The package builder excludes Git/history/run artifacts and checks the final ZIP against source bytes.
- Added runtime, analysis, and release-helper regression tests and synchronized documentation. Upstream string escape warnings were corrected without changing runtime string values.

The tree is a curated snapshot, not a complete replacement for all EvalScope optional features. Its exact upstream Git revision is not recoverable from the supplied handoff.
