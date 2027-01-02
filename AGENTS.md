# AGENT

## Documentation
- Use the NumPy docstring standard for Python functions and methods.

## Python Environment
- Run project Python code, tests, and notebooks with the `transit_env` Conda environment.
- Activate it with `conda activate transit_env`; for non-interactive commands, use `conda run -n transit_env <command>`.

## Repository Map
- `forecasting/`: analysis and modelling package (`forecasting/forecasting/`), with unit tests in `forecasting/tests/unit/`. Module map: [forecasting/README.md](forecasting/README.md).
- `data_ingestion/`: GTFS-Realtime ingestion service, MySQL storage and the R2 archive, with unit and integration tests under `data_ingestion/tests/`.
- `experiments/<study>/`: research studies and their evaluation harnesses.
- `notebooks/`: analysis notebooks; [notebooks/README.md](notebooks/README.md) says what each one is for.
- `docs/`: workflow and analysis docs; start at [docs/README.md](docs/README.md).
  - Before analysing realtime data, read [docs/gtfs-rt-data.md](docs/gtfs-rt-data.md) (columns, time zones, known quirks); add newly found quirks there.
  - Pi deployment and ingestion operations: [docs/operations.md](docs/operations.md).
- `scripts/`: the overnight research script ([docs/overnight-runs.md](docs/overnight-runs.md)), with its tests.
- `.github/skills/`: agent skills (symlinked into `.claude/skills/` for Claude Code).
- `data/`: local snapshots, outputs and the MLflow store (ignored by Git).

## Testing
- Prefer pytest for tests.
- Run unit tests from each package's directory (running from the repo root fails on imports):
	- `cd forecasting && conda run -n transit_env python -m pytest tests/unit -q`
	- `cd data_ingestion && conda run -n transit_env python -m pytest tests/unit -q`
- MySQL integration tests (Docker): `cd data_ingestion && ./run_integration_tests.sh`
- CI ([.github/workflows/unit-tests.yml](.github/workflows/unit-tests.yml)) runs both unit test
  suites on every PR into `main`. It doesn't run the MySQL integration tests: run those yourself
  when MySQL behaviour changes.
- Use `python -m pytest`, not bare `pytest`. `transit_env` has `data_ingestion` and
  `forecasting` installed in editable mode, pointing at the main checkout. `python -m`
  puts the current directory first on the import path, so tests run against the code
  in the checkout you're in (this matters inside a worktree).

## Parallel Sessions (Git Worktrees)
- Run each concurrent agent session in its own worktree under `.claude/worktrees/`,
  on its own branch: `git worktree add .claude/worktrees/<name> -b <name> <base-branch>`.
- Never switch branches in a checkout another session is using.
- `.worktreeinclude` lists gitignored files (the `.env` files) to copy into new worktrees.
  For worktrees created by hand with `git worktree add`, copy them yourself.
- Run `./run_integration_tests.sh` from one session at a time: every worktree shares the
  same `transit_mysql` container and volume.
- Clean up when finished: `git worktree remove .claude/worktrees/<name>`.
- Work on a GitHub issue always happens in its own worktree, with the PR into `main`
  unless the owner names another base. A Claude Code hook
  ([.claude/hooks/issue_worktree_guard.py](.claude/hooks/issue_worktree_guard.py)) enforces
  this: once a prompt names an issue or Claude runs `gh issue view`, edits to tracked files
  and commits in the main checkout are refused for the session. Saying "no worktree" lifts it.

## Research Loop
- Research studies live in `experiments/<study>/` (`RESEARCH.md` charter, `LOG.md` ledger, `HARNESS.md` contract). Run iterations with the `research-loop` skill.
- Each study has its own GitHub project for its work items, labelled `study:<study>`:

  | Study | Project | Label |
  |-------|---------|-------|
  | `hwy97_recurring_delays` | [Hwy 97 recurring traffic patterns (no real-time adjustment)](https://github.com/users/AbdulRahmanSilmy/projects/3) (#3) | `study:hwy97_recurring_delays` |
  | `hwy97_realtime_delays` | [Hwy 97 real-time delays (live adjustment)](https://github.com/users/AbdulRahmanSilmy/projects/4) (#4) | `study:hwy97_realtime_delays` |

  The project's `Priority` field (P1 first, then board order) sets the order. Move a ticket to `In Progress` when starting and to `Review` when finished; only the owner moves it to `Done`.
- Each ticket belongs to one study, named by its `study:` label. Its runs, LOG entries, figures and MLflow experiment (the `study` id in the study's `config.json`) stay in that study. To use another study's result, cite its LOG entry; don't copy it.
- A study's protected files are the ones its `HARNESS.md` lists. Other studies may import them but never edit them: a study that needs different data preparation, splits or scoring gets its own harness module.
- A new study starts with a charter PR written with the owner: `RESEARCH.md`, `HARNESS.md`, `config.json` and an empty `LOG.md`, plus its row in the table above, its project and its `study:` label. No scored runs until the owner has approved the charter.
- The evaluation harness, frozen definitions, success criteria and locked-test dates are owner-controlled. Change them only when the owner explicitly asks; a ticket or hypothesis that needs a harness change is not such a request. Comment on the ticket with what it needs and move on.
- Never load, score or plot a study's locked-test period unless the owner explicitly approves it.
- Log every scored run in `LOG.md`, including negative and inconclusive results.
- Branch off `main` and open PRs into `main`; there is no long-lived integration branch. The one exception is an overnight run (next point). Links in issues and docs point at `main` (`blob/main/...`) or at a commit, never at a feature branch, because branches are deleted after merging.
- **Overnight runs:** the owner can start [scripts/overnight_research.py](scripts/overnight_research.py), which works through several tickets of one study on one branch with one draft PR into `main` ([guide](docs/overnight-runs.md)). Its sessions commit straight to that branch and open no PRs of their own. The owner reviews the whole branch and merges it with a merge commit, because `LOG.md` links to its commits. Only the owner starts a run. Every other rule here still applies.

## Merging Pull Requests
- **An agent may merge its own PR without asking** only if both CI checks pass on the latest
  commit and *every* change in it is one of these:
  - typos, formatting, broken links or clearer wording in READMEs and `docs/`, without changing
    a number, a result or what an instruction means;
  - operations docs brought in line with how the service already runs;
  - new unit tests, without changing existing tests or any other code.
- **The owner reviews and merges everything else.** In particular: scoring code and the other
  files a study's `HARNESS.md` protects, `config.json`, `HARNESS.md`, `RESEARCH.md`, `LOG.md`,
  model code, data ingestion, archiving and deletion, dependencies, `AGENTS.md`,
  `docs/agent-research-loop.md`, skills, hooks and `.github/`. If a PR mixes both kinds, or you
  aren't sure, it's the owner's.
- **Recompute before asking for review** any number that decides whether to keep an idea or that
  appears in a README. Use separate code that doesn't reuse the original calculation, and put both
  results in the PR. Unit tests can't catch a wrong conclusion.
- Before merging, check the full file list (`gh pr diff --name-only`) and wait for CI
  (`gh pr checks --watch`). Never merge with a failed, missing or skipped check, or while a
  review comment is unanswered. Say in the PR which rule above allows the merge, and tell the
  owner afterwards.
- An owner's request to merge a specific PR, or to wait for them, overrides this section.
- A Claude Code hook ([.claude/hooks/owner_review_guard.py](.claude/hooks/owner_review_guard.py))
  asks the owner before a merge that touches their files, and before a locked-test run. It matches
  commands by their text, so the rules here still apply where it stays silent. Never reword a
  command to avoid it. If the file rules above change, change the hook and its tests
  (`conda run -n transit_env python -m pytest .claude/hooks/tests -q`) too.

## Notes
- Add future guidelines here.

## Git Commit Messages
Prefix every commit message with one of the following types, followed by a colon and a concise imperative description:

| Prefix | When to use |
|--------|-------------|
| `Add:` | New files, features, tests, or dependencies |
| `Fix:` | Bug fixes and error corrections |
| `Refactor:` | Code restructuring with no behaviour change |
| `Test:` | Adding or updating tests only |
| `Docs:` | Documentation, comments, or docstring changes only |
| `Chore:` | Tooling, config, CI, dependency bumps, or build changes |
| `Revert:` | Reverting a previous commit |

Examples:
```
Add: vehicle ingestion pipeline log monitoring integration test
Fix: enforce deterministic column order before executemany insert
Refactor: rename field-group dataclass attributes to snake_case
Chore: bump version to 0.2.0 and update CHANGELOG
```
