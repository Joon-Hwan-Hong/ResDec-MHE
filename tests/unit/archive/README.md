# Archived Tests

This directory holds tests that are no longer exercised by the canonical
ResDec-MHE pipeline. All archived tests live in the `post_redesign_upstream/`
subdirectory.

## Why archive instead of delete?

- Git history preserves the full pre-redesign test suite if anyone needs to
  resurrect a specific test for a regression hunt.
- Placing them in this folder (excluded from pytest via `--ignore=tests/unit/archive`)
  keeps them discoverable without running them in CI, and documents the rationale.

## Archived files

Every archived test lives in `post_redesign_upstream/` and targets upstream /
pre-redesign code paths that the canonical pipeline (the ResDec-MHE Lightning
module + ResDecMHEHead + `scripts/resdec_mhe/...`) does not exercise. In some
cases the imported classes still exist in `src/` (kept for legacy
baselines/analysis), but the canonical pipeline bypasses them, so the tests no
longer provide coverage of the live pipeline.

`post_redesign_upstream/MANIFEST.md` is the authoritative, maintained per-file
index. It lists every archived test together with a code-level justification
(an import target or a class/script under test that is no longer part of the
canonical pipeline). Consult the MANIFEST rather than re-listing files here, so
this README does not duplicate and drift from it.

## Restoring a test

If a future question demands running one of these tests:

1. `git log --follow tests/unit/archive/post_redesign_upstream/test_<name>.py`
   — see its history, including its original location before archiving.
2. `git mv` it back to that original location.
3. Update imports/fixtures for the current `src/` API if needed.

## Policy

- **Do not run tests in this directory.** pytest invocations should use
  `--ignore=tests/unit/archive` (or a matching `norecursedirs` rule).
- **Do not add new tests here.** Archive is write-once: entries should
  document historical tests, not accumulate new dead tests. If a test is
  obsolete, fix or delete it in its original location in the same PR that
  makes it obsolete.
