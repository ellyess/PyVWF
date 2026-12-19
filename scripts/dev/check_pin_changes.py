"""Fail when a change edits a pinned expected value without saying why.

A pinned value is what a published number is checked against: the pin data
under ``tests/data/pins/``, the pin tests and the golden regression that hold
expected values inline, and the scorecard. Editing one makes a failing check
pass, which is how a coding agent could move a published number without
anyone noticing. So any commit range that touches these paths must carry, in
at least one of its commit messages, a ``Pin-change:`` trailer giving the
reason and the size of the movement:

    Pin-change: France offset fit re-recorded on ODRE's observations; largest
      offset moved by 0.04 m/s

CI runs this on every pull request against its base branch:

    python scripts/dev/check_pin_changes.py origin/main HEAD
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess

PINNED = (
    "tests/data/pins/*",
    "tests/test_pin_*.py",
    "tests/test_harness_corrections.py",
    "docs/scorecard.md",
)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def main(base: str, head: str) -> int:
    changed = _git("diff", "--name-only", f"{base}...{head}").split()
    pinned = [p for p in changed if any(fnmatch.fnmatch(p, g) for g in PINNED)]
    if not pinned:
        print("No pinned expected value changed.")
        return 0
    reasons = _git(
        "log", "--format=%(trailers:key=Pin-change,valueonly,unfold)", f"{base}..{head}"
    ).split("\n")
    reasons = [r.strip() for r in reasons if r.strip()]
    print("Pinned expected values changed:")
    print("\n".join(f"  {p}" for p in pinned))
    if reasons:
        print("Reasons given:")
        print("\n".join(f"  {r}" for r in reasons))
        return 0
    print("No commit in the range has a 'Pin-change:' trailer saying why. Add one.")
    return 1


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base", help="the base of the change, e.g. origin/main")
    parser.add_argument("head", help="the tip of the change, e.g. HEAD")
    args = parser.parse_args(argv)
    return main(args.base, args.head)


if __name__ == "__main__":
    raise SystemExit(cli())
