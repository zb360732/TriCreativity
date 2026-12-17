# Release checklist

Use this clean snapshot as the repository root. Keep experiment outputs and working directories separate.

## Before publishing updates

1. Run the checks in [VALIDATION.md](VALIDATION.md), including the judge-prompt alignment check against the current paper.
2. Check tracked files and release attachments to ensure no private paths, credentials, or unintended generated files are committed.
3. Keep API keys in environment variables. Do not commit local configurations, logs, model outputs, human annotation records, virtual environments, or caches.
4. Preserve upstream copyright notices and review license terms in [LICENSE_STATUS.md](../LICENSE_STATUS.md) and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Build a checked archive

From the repository root, choose an unused filename outside the tree:

```bash
python scripts/package_release.py --output ../TriCreativity_release.zip
```

The builder runs source, dataset, and judge-template checks, rejects local-secret files and symlinks, excludes Git metadata/environments/run outputs, refreshes `SHA256SUMS`, and verifies every ZIP member byte-for-byte against the source. ZIP metadata uses fixed timestamps and contains no local absolute paths. The ZIP has the README and source folders at its root.

This packaging command does not replace the full test suite or validate a live model service. Rebuild after any code or documentation change rather than reusing an older archive.
