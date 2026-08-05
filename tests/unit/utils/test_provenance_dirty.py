"""`git_sha_and_dirty`: a commit sha alone cannot say whether it describes the tree.

THE DEFECT THIS NAMES. A deployed occlusion artifact stamps a commit at which its own
producer file did not exist (verified with `git cat-file -e`). The run came from an
uncommitted working tree and `git_sha` faithfully recorded the then-HEAD, so the stamp
reads as authoritative provenance while being unable to reproduce the run.
"""
from __future__ import annotations

import subprocess

import pytest

from src.utils.provenance import git_sha_and_dirty


def _git(*args, cwd):
    subprocess.run(["git", *args], cwd=str(cwd), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@pytest.fixture
def repo(tmp_path):
    _git("init", "-q", cwd=tmp_path)
    _git("config", "user.email", "t@t", cwd=tmp_path)
    _git("config", "user.name", "t", cwd=tmp_path)
    (tmp_path / "f.txt").write_text("one\n")
    _git("add", "f.txt", cwd=tmp_path)
    _git("commit", "-qm", "init", cwd=tmp_path)
    return tmp_path


def test_a_CLEAN_tree_reports_not_dirty(repo):
    sha, dirty = git_sha_and_dirty(repo)
    assert len(sha) == 40 and sha != "unknown"
    assert dirty is False


def test_a_TRACKED_modification_makes_it_dirty(repo):
    """The case that produced the unreproducible artifact: the producer existed only in
    the working tree, so HEAD did not contain it."""
    (repo / "f.txt").write_text("two\n")
    _sha, dirty = git_sha_and_dirty(repo)
    assert dirty is True


def test_an_UNTRACKED_file_alone_does_NOT_make_it_dirty(repo):
    """Scratch files and outputs are untracked by design in this project, and flagging
    every run dirty for them would make the flag meaningless."""
    (repo / "scratch.tmp").write_text("x")
    _sha, dirty = git_sha_and_dirty(repo)
    assert dirty is False


def test_a_NON_REPO_directory_reports_unknown_AND_dirty(tmp_path):
    """Unknown provenance is not clean provenance. Defaulting to dirty=False here would
    be the same reassuring-but-wrong stamp in a different disguise."""
    sha, dirty = git_sha_and_dirty(tmp_path / "not-a-repo-at-all")
    assert sha == "unknown"
    assert dirty is True
