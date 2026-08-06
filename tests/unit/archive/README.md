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

- **Do not run tests in this directory.** This is enforced by `conftest.py`
  here, which deselects everything under this directory unless `--run-archived`
  is passed. Pass that flag to run them deliberately (see *Restoring a test*).
- **Do not add new tests here.** Archive is write-once: entries should
  document historical tests, not accumulate new dead tests. If a test is
  obsolete, fix or delete it in its original location in the same PR that
  makes it obsolete.

### Why a conftest and not just `--ignore`

`pytest.ini` carries `--ignore=tests/unit/archive` in `addopts`, and that is
still there, but **an `--ignore` in `addopts` does not survive explicitly named
paths.** Naming a file or directory on the command line re-includes this tree.
That matters because the project's own Tier-2 testing guidance (`agent.md`) is
to run *the test files covering the modules you edited*, by path, which is
precisely the invocation `--ignore` fails to cover.

On 2026-08-06 a targeted run listing 48 files by path pulled this directory in
and reported 54 failures. They were read first as evidence that an unrelated
refactor had broken something, then as machine-load flakes. Both wrong: the
errors were `ModuleNotFoundError` for `src.models.components.cell_type_selector`
and similar, modules deleted in past redesigns, which is exactly what an archive
of pre-redesign tests is expected to contain. The tests behaved correctly; the
enforcement did not exist. `norecursedirs` would not have closed it either, since
it governs directory recursion rather than explicitly named files. A `conftest.py`
in the directory it governs is consulted however collection reached the file, and
it lives beside this README, so rule and enforcement cannot drift apart.
