"""The pin-change check fires on an unexplained pin edit, and only then."""

from __future__ import annotations

import importlib.util
import subprocess

import pytest
from support import ROOT

spec = importlib.util.spec_from_file_location(
    "check_pin_changes", ROOT / "scripts/dev/check_pin_changes.py"
)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _commit(repo, path, text, message):
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)
    _git(repo, "add", path)
    _git(repo, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    _commit(tmp_path, "tests/data/pins/nz/a.csv", "1\n", "base")
    _commit(tmp_path, "src/m.py", "x = 1\n", "base code")
    _git(tmp_path, "switch", "-q", "-c", "change")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    "path",
    [
        "tests/data/pins/nz/a.csv",
        "tests/test_pin_offset_fits.py",
        "tests/test_harness_corrections.py",
        "docs/scorecard.md",
    ],
)
def test_fires_on_a_pin_edit_without_a_reason(repo, path):
    _commit(repo, path, "2\n", "Move a number")
    assert check.main("main", "HEAD") == 1


def test_passes_a_pin_edit_with_a_reason(repo):
    _commit(
        repo,
        "tests/data/pins/nz/a.csv",
        "2\n",
        "Re-record the NZ pin\n\nPin-change: NZ capacity re-read; one value moved by 1",
    )
    _commit(repo, "src/m.py", "x = 2\n", "Unrelated follow-up")
    assert check.main("main", "HEAD") == 0


def test_passes_a_change_that_touches_no_pin(repo):
    _commit(repo, "src/m.py", "x = 2\n", "Change code")
    assert check.main("main", "HEAD") == 0


def test_a_reason_on_the_base_branch_does_not_count(repo):
    _git(repo, "switch", "-q", "main")
    _commit(repo, "src/m.py", "x = 3\n", "Old\n\nPin-change: an earlier change")
    _git(repo, "switch", "-q", "change")
    _git(repo, "merge", "-q", "--no-edit", "main")
    _commit(repo, "docs/scorecard.md", "new\n", "Edit the scorecard")
    assert check.main("main", "HEAD") == 1
