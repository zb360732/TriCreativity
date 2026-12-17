# Third-party notices

## EvalScope

The `evalscope/` directory contains a curated, locally customized source snapshot of [ModelScope EvalScope](https://github.com/modelscope/evalscope). The original Apache-2.0 license is preserved at `evalscope/LICENSE`, together with source copyright headers and upstream project metadata. The snapshot has no recoverable exact upstream commit ID in the supplied handoff; it is not presented as a clean release of an upstream version.

Custom creativity adapters and release portability changes are included alongside upstream framework code. The release removes unrelated benchmark registrations, third-party datasets, deployment scripts, personal machine fallbacks, and generated artifacts. Retained optional modules are not all validated backends. See `docs/RELEASE_CHANGES.md`.

## External tasks and assets

RAT, BATS, Metaphor, AUT resources, CreativeMath, CS4, NeoCoder, and embedding weights remain subject to their respective original terms. Their original data are not bundled. Preserve notices and source references when preparing these assets locally. The external acquisition pointers recorded in the supplied source are listed in `docs/DATA.md`; availability and rights must be checked before redistributing anything.

Third-party author names and copyright holders in these notices are upstream attribution, not the TriCreativity authors.
