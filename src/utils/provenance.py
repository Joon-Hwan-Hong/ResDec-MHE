"""Tiny utilities for run provenance metadata.

Used by orchestrators that emit JSON output and want a git-SHA stamp without
each one re-implementing the subprocess call.
"""
from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


# Resolved SHA per working directory, so one process reports ONE sha per repo for its
# whole lifetime. See :func:`git_sha` for why that is the correct provenance semantics.
_SHA_CACHE: dict[str | None, str] = {}

# This file lives at <repo>/src/utils/provenance.py, and in a worktree that resolves to
# the worktree root, which is what producers pass as their _WORKTREE_ROOT.
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _warm_repo_sha_at_import() -> None:
    """Populate the cache with the LAUNCH commit, at import rather than at first use.

    The memo in :func:`git_sha` makes one process self-consistent, but the FIRST call
    still decides what it is consistent about, and producers call it inside the payload
    dict at the END of a run. So without this, a long run still stamps the commit that
    happened to be HEAD when it finished. Importing this module happens at process
    start, which is exactly when the code being run was frozen.

    Only SUCCESSES are cached. A transient git failure here must not poison every later
    stamp in the process with a sticky "unknown"; leaving the key absent lets the normal
    path retry.
    """
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return
    if sha:
        _SHA_CACHE[str(_REPO_ROOT)] = sha


_warm_repo_sha_at_import()


def git_sha(cwd: Path | str | None = None, *, refresh: bool = False) -> str:
    """Return this PROCESS's `git rev-parse HEAD` SHA, or 'unknown' on failure.

    MEMOIZED PER ``cwd``, and that is the point rather than an optimisation.

    Producers call this inside the payload dict, so it is evaluated when each artifact
    is WRITTEN. Python compiles a module into memory at import, so the code a run
    executes is frozen at launch while an uncached sha is sampled much later. A commit
    landing mid-run therefore restamps work that commit did not produce.

    That is measured, not hypothetical. One `run_occlusion.py --cohort seaad` process
    launched at `86dcbfc` produced all ten SEA-AD regions while three commits landed
    during the run, and the regions recorded FOUR different SHAs: DFC `86dcbfc`, MTG
    `0ade7c9`, and MEC/V1C/ITG `46c519c`. The values were identical (that producer's
    import closure was unchanged across all three commits), so the harm was not wrong
    numbers but a manufactured VINTAGE SPREAD inside the one output tree whose purpose
    was to test a vintage split.

    Caching keeps a single run self-consistent. It does NOT by itself guarantee the sha
    names the launch commit: the first call still decides, so a producer that stamps
    only at the end caches a late value. Call this once early (e.g. at ``main`` entry)
    where the launch commit matters.

    Parameters
    ----------
    cwd
        Optional working directory; defaults to ``Path.cwd()`` (which for
        worktree-based work is the worktree root).
    refresh
        Re-run `git rev-parse` and replace the cached value. For the rare caller that
        genuinely wants the CURRENT commit rather than this run's; provenance stamping
        never does.
    """
    key = str(cwd) if cwd is not None else None
    if not refresh and key in _SHA_CACHE:
        return _SHA_CACHE[key]
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=key,
        ).decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        sha = "unknown"
    _SHA_CACHE[key] = sha
    return sha


def git_sha_and_dirty(cwd: Path | str | None = None) -> tuple[str, bool]:
    """``(HEAD sha, working tree is dirty)``.

    WHY THE DIRTY FLAG EXISTS. A deployed occlusion artifact stamps
    `a2044babe84b66f94032c8016c8e280072d4d520`, a commit at which its own producer file
    did not yet exist (verified with `git cat-file -e`). The run was executed from an
    UNCOMMITTED working tree and :func:`git_sha` faithfully recorded the then-HEAD, which
    does not contain the code that produced the artifact. The stamp therefore looks
    authoritative and cannot reproduce the run.

    A sha alone cannot express that. `dirty=True` says the recorded commit describes the
    tree only APPROXIMATELY and the artifact is not reconstructible from it.

    Returns ``("unknown", True)`` when git is unavailable: unknown provenance is not
    clean provenance, and defaulting the flag to False there would be the same
    reassuring-but-wrong stamp in a different disguise.
    """
    sha = git_sha(cwd)
    if sha == "unknown":
        return sha, True
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(cwd) if cwd is not None else None,
        ).decode()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return sha, True
    return sha, bool(out.strip())


_BEST_CKPT_RE = re.compile(r"^best-(\d+)-(-?\d+\.\d+)\.ckpt$")


def pick_max_r2_ckpt(ckpt_dir: Path) -> Path:
    """Return the ``best-{epoch}-{r2}.ckpt`` with the largest R² in ``ckpt_dir``.

    The canonical training pipeline writes per-fold checkpoints named
    ``best-{epoch:03d}-{val_r2:+.4f}.ckpt``; this helper picks the one with
    the highest val_r2 (e.g. ``best-052-+0.498.ckpt``).

    Raises
    ------
    FileNotFoundError
        If no matching checkpoint is found.
    """
    best: tuple[Path, float] | None = None
    for p in ckpt_dir.glob("best-*.ckpt"):
        m = _BEST_CKPT_RE.match(p.name)
        if not m:
            continue
        r2 = float(m.group(2))
        if best is None or r2 > best[1]:
            best = (p, r2)
    if best is None:
        raise FileNotFoundError(f"No best-*.ckpt in {ckpt_dir}")
    return best[0]
