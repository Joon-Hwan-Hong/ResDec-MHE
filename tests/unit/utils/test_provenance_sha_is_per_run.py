"""`git_sha` must report ONE sha per process per repo, not the sha at write time.

THE DEFECT THIS NAMES (D327, measured). Producers call `git_sha` inside the payload
dict, so it is evaluated when each artifact is WRITTEN. Python compiles a module into
memory at import, so a run's CODE is frozen at launch while an uncached sha is sampled
later. One `run_occlusion.py --cohort seaad` process launched at 86dcbfc produced ten
regions while three commits landed mid-run, and the regions recorded FOUR different
SHAs. The values were identical, so the harm was a manufactured VINTAGE SPREAD inside
the one tree whose purpose was to test a vintage split.
"""
from __future__ import annotations

import subprocess

import pytest

from src.utils import provenance
from src.utils.provenance import git_sha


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
    provenance._SHA_CACHE.pop(str(tmp_path), None)
    return tmp_path


def test_a_commit_landing_mid_run_does_NOT_change_the_reported_sha(repo):
    """The exact #424 scenario, reproduced in miniature."""
    first = git_sha(repo)
    assert len(first) == 40

    (repo / "f.txt").write_text("two\n")
    _git("add", "f.txt", cwd=repo)
    _git("commit", "-qm", "second", cwd=repo)

    head_now = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(repo)).decode().strip()
    assert head_now != first, "the fixture failed to create a second commit"

    assert git_sha(repo) == first, (
        "a commit landed mid-run and the reported sha followed it, so artifacts "
        "written before and after would carry different provenance for one process"
    )


def test_refresh_is_available_for_the_caller_that_genuinely_wants_HEAD(repo):
    first = git_sha(repo)
    (repo / "f.txt").write_text("three\n")
    _git("add", "f.txt", cwd=repo)
    _git("commit", "-qm", "third", cwd=repo)
    assert git_sha(repo, refresh=True) != first
    # and the refreshed value becomes the new cached one
    assert git_sha(repo) == git_sha(repo, refresh=True)


def test_separate_repos_do_not_share_a_cache_entry(repo, tmp_path_factory):
    other = tmp_path_factory.mktemp("other_repo")
    _git("init", "-q", cwd=other)
    _git("config", "user.email", "t@t", cwd=other)
    _git("config", "user.name", "t", cwd=other)
    (other / "g.txt").write_text("x\n")
    _git("add", "g.txt", cwd=other)
    _git("commit", "-qm", "init", cwd=other)
    assert git_sha(repo) != git_sha(other), (
        "two distinct repos returned the same sha, so the cache is keyed too coarsely"
    )


def test_a_non_repo_still_reports_unknown_and_is_cached(tmp_path):
    missing = tmp_path / "not-a-repo-at-all"
    assert git_sha(missing) == "unknown"
    assert git_sha(missing) == "unknown"


def test_git_sha_and_dirty_INHERITS_the_memo_so_an_early_warmup_pins_the_launch_sha(repo):
    """The composition the producers actually use.

    `run_occlusion.py` stamps through `git_sha_and_dirty`, not `git_sha`, and wraps it
    in its own `lru_cache`. That wrapper caches at FIRST CALL, which is inside the
    payload dict at the end of the run, so it cannot pin the launch commit by itself.
    Calling `git_sha(root)` early warms the shared memo, and this asserts the stamping
    path then reports that warmed value rather than re-sampling HEAD.

    The dirty flag is deliberately NOT memoized, so it still reflects the tree now.
    """
    from src.utils.provenance import git_sha_and_dirty

    launch = git_sha(repo)                      # the early warm-up a producer adds

    (repo / "f.txt").write_text("mid-run\n")
    _git("add", "f.txt", cwd=repo)
    _git("commit", "-qm", "mid-run commit", cwd=repo)

    sha, dirty = git_sha_and_dirty(repo)
    assert sha == launch, (
        "the stamping path re-sampled HEAD after a mid-run commit, so the warm-up did "
        "not reach it and artifacts would carry the wrong producing commit"
    )
    assert dirty is False, "the tree is clean after committing; dirty must stay live"


def test_the_repo_sha_is_warmed_AT_IMPORT_so_a_late_first_call_still_gets_the_launch_commit():
    """The memo alone is not enough: the FIRST call decides, and producers stamp at the
    END of a run. Import happens at process start, which is when the code was frozen.

    This pins that importing the module populates the cache for THIS repo, so a
    producer whose only `git_sha` call is inside its payload dict still reports the
    launch commit rather than whatever HEAD became during the run.
    """
    from src.utils.provenance import _REPO_ROOT, _SHA_CACHE

    assert str(_REPO_ROOT) in _SHA_CACHE, (
        "the repo sha was not warmed at import, so a producer that stamps only at the "
        "end would cache a write-time commit instead of the launch one"
    )
    assert len(_SHA_CACHE[str(_REPO_ROOT)]) == 40


def test_a_FAILED_warmup_is_not_cached_so_it_cannot_poison_later_calls(monkeypatch, tmp_path):
    """A transient git failure at import must leave the key ABSENT, not sticky-unknown.

    Caching the failure would make every stamp in the process read 'unknown' even after
    git recovered, which is a worse record than retrying.
    """
    from src.utils import provenance as prov

    def _boom(*a, **k):
        raise OSError("git unavailable")

    monkeypatch.setattr(prov.subprocess, "check_output", _boom)
    monkeypatch.setattr(prov, "_REPO_ROOT", tmp_path)
    prov._SHA_CACHE.pop(str(tmp_path), None)
    prov._warm_repo_sha_at_import()
    assert str(tmp_path) not in prov._SHA_CACHE
