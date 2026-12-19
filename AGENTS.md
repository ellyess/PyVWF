# Instructions for coding agents

These rules apply to any agent working in PyVWF, and to anyone using one.
`src/pyvwf/AGENTS.md` adds the rules for package code.

PyVWF is in maintenance: the method is settled and no study is open. Work is
fixes, speed, data upkeep and documentation. A new scientific claim means
opening a study first (`docs/guides/adding-a-study.md`).

## Commands

```bash
python scripts/dev/ci_local.py                 # CI's checks in CI's 3.12 env
pytest -m "not realdata"                       # the fast set, what CI runs
python scripts/dev/stamp.py realdata           # the real-data pins, stamped
python scripts/dev/run_locked.py -- <command>  # any run that writes manifests
```

The rest are in `CONTRIBUTING.md`.

## The maintainer's decisions

- **Never merge to `main`, push `main`, tag, release, or mint a DOI.** Hand over
  the commands instead. This holds when asked in passing.
- **A denied command means stop.** Do not route around it with `git -C`, a full
  path, `sh -c` or a script.
- **Propose, then stop,** before anything irreversible or outward-facing.
- **Show the diff before each commit.** One concern per commit.

## AI-assisted contributions

- **A human is accountable for every change.** No AI co-author trailer.
- **Mark AI-drafted text** in a pull request, issue or comment with a
  `> [!NOTE]` alert. The human writes the replies.
- **Agents do not act on GitHub alone.** Open, comment on or close an issue or
  pull request only when asked.

## Data and credentials

- Commit no input data, licensed curve library or confidential source.
  `tests/test_committed_files.py` checks the tracked tree.
- Write no credential into a file. Pass it in the environment for one command.

## Runs

- Start runs from the repository root, into `output/`, on a clean tree,
  through `scripts/dev/run_locked.py`.
- While a run holds the lock, create or edit nothing in the tree. A hook blocks
  file edits, tree-changing git commands, and redirects, `tee` and `sed -i`
  into the tree; other shell writes are on you.

## Acting on state

- **Read the state now, not the state you expect.** `git status` before
  `git add`; name the paths. After a push, confirm the remote tip and the CI
  run's `headSha`. Count what you assert.
- **Read a command's whole output,** not a grep of it.
- **Resolve a file the way the code does;** never sort a glob and take the last
  entry.
- **Test a check both ways:** show it fires on a known positive and can return
  a negative.
- **Run the checks, read them, then write the message.** Claim only output
  already seen.

## Results

- **Every result states its training years and its single test year,**
  wherever it is reported.
- **Keep negative results,** as prominently as positive ones.
- **Correct a wrong claim in place, with a date:** a correction notice in a
  findings document, a dated bracket in dated history such as the CHANGELOG.
- **A commit that edits a pinned value carries a `Pin-change:` trailer** with
  the reason and the size of the movement. CI fails a pull request without one
  (`scripts/dev/check_pin_changes.py` lists the pinned paths).

## Writing

- No em dashes, in code, documents, commit messages or pull requests.
- One home per fact: `docs/README.md` says where each lives. Link to it.
- Use the terms in `docs/CONTEXT.md`.
- CHANGELOG entries go under `[Unreleased]`, with no numbers.

## Skills and agents

- Skills (`skills/`, linked as `.claude/skills`): `new-region` adds a region in gated phases;
  `findings-doc` writes a findings document or scorecard row;
  `provenance-guard` checks before any release-shaped action; `run-pyvwf`
  helps a user install PyVWF, run a region or their own fleet, and read the
  output.
- Agents (`.claude/agents/`): `docs-critic` reviews a change to a published
  page. For an independent review of a method change, run `/code-review` in a
  fresh session.
