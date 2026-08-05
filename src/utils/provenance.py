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


def git_sha(cwd: Path | str | None = None) -> str:
    """Return the current `git rev-parse HEAD` SHA, or 'unknown' on failure.

    Parameters
    ----------
    cwd
        Optional working directory; defaults to ``Path.cwd()`` (which for
        worktree-based work is the worktree root).
    """
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
        ).decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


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
