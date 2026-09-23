# Anonymous release checklist

Use this clean snapshot as the upload source. Keep experiment outputs and working directories separate.

## Before hosting

1. Run the checks in [VALIDATION.md](VALIDATION.md), including the judge-prompt alignment check against the current paper.
2. Check tracked files, commit author/email, repository owner/name, README links, notebook metadata, and release attachments for author identity. This folder has no Git history; importing it into an existing repository can reintroduce identifying history.
3. Keep API keys in environment variables. Do not upload local configurations, logs, model outputs, human annotation records, virtual environments, or caches.
4. Preserve upstream copyright notices. Select licenses for newly authored code and data before advertising an unrestricted open-source release; current status is documented in [LICENSE_STATUS.md](../LICENSE_STATUS.md).
5. Open the anonymous link in a signed-out/private browser and check that files and data are accessible without login or an author profile. Check links again from the submission PDF.

The ICLR guidance linked from the README governs submission. Creating or uploading a remote repository is a separate author action.

## Build a checked ZIP

From the repository root, choose an unused filename outside the tree:

```bash
python scripts/package_release.py --output ../TriCreativity_anonymous_code.zip
```

The builder runs source, dataset, and judge-template checks, rejects local-secret files and symlinks, excludes Git metadata/environments/run outputs, refreshes `SHA256SUMS`, and verifies every ZIP member byte-for-byte against the source. ZIP metadata uses fixed timestamps and contains no local absolute paths. The ZIP has the README and source folders at its root.

This packaging command does not replace the full test suite or validate a live model service. Keep the generated SHA-256 with your submission records. Rebuild after any code or documentation change rather than reusing an older ZIP.
