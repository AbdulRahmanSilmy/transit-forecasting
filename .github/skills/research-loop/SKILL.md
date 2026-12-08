---
name: research-loop
description: "Use when running one iteration of a research experiment under experiments/<study>/ (e.g. hwy97_recurring_delays): pick a hypothesis, explore it with plots, implement a candidate, run the frozen evaluation harness on development folds, log the result and recommend the next step."
---

# Research Loop: one iteration

Each study lives in `experiments/<study>/`:

- `RESEARCH.md`: the question, frozen definitions, success criterion, locked test, backlog
- `LOG.md`: append-only experiment ledger
- `HARNESS.md`: the evaluation contract

Read all three before starting.

First work out which study you are in: the one the owner named, or the ticket's `study:` label (the study-to-project table is in AGENTS.md, Research Loop). Everything below applies to that study only. If its `RESEARCH.md` or `HARNESS.md` is missing, or the owner hasn't approved it yet, stop: the charter is written with the owner, not in an iteration.

## Procedure

1. **Pick** the next ticket from the study's GitHub project: open issues labelled `study:<study>` in `Todo`, highest `Priority` first (P1 > P2 > P3, ties in board order), unless the owner named one. List them with `gh project item-list <project number> --owner AbdulRahmanSilmy --format json`. Move it to `In Progress`. Restate it as a falsifiable claim.
2. **Explore** with the `experiment-plots` skill before modelling: one plot at a time, look at each one and choose the next from what it shows, until the mechanism and the design are clear. Everything is logged to an MLflow exploration run; mark 2–4 key figures for the reviewer.
3. **Predict** the expected direction and rough size of the effect, and write it in the new LOG entry *before* running.
4. **Implement** the smallest change that tests it, in the package (`forecasting/forecasting/`). Add NumPy docstrings and focused unit tests. Follow `forecasting-development`.
5. **Run** `cd forecasting && conda run -n transit_env python -m pytest tests/unit -q`, then (from the repo root) the study's harness as its HARNESS.md describes, on development data only, tagged with the hypothesis and LOG ID (for `hwy97_recurring_delays`: `evaluate.py --split dev --hypothesis H? --log-id E0NN`). Commit before the scored run so the log's git hash reproduces it. The run is logged to the local MLflow store (see HARNESS.md).
6. **Check** the sanity outputs HARNESS.md lists (for `hwy97_recurring_delays`: leakage assertions, identical row counts, shuffled control). If any fail, stop and report. Do not interpret the scores.
7. **Record** the LOG entry, citing the MLflow run ID and the exploration run ID, and embedding the key figures (`figures/<log_id>/…`). In the summary row and the entry, write the git hash and the MLflow run ID as links: `[<hash>](https://github.com/AbdulRahmanSilmy/transit-forecasting/commit/<hash>)` (push the commit) and `[<run_id>](http://127.0.0.1:5000/#/experiments/<experiment_id>/runs/<run_id>)`, where `<experiment_id>` is the study's MLflow experiment ID (`mlflow.get_experiment_by_name("<study>").experiment_id`; `1` for `hwy97_recurring_delays`). Then include: results for every baseline the charter defines, Δ vs its reference baseline with CI, Δ vs best baseline, per-fold spread and verdict. Update the backlog status, and add new hypotheses the result suggests.
8. **Decide**: keep / discard / refine / inconclusive. A Δ whose CI spans zero, or that is smaller than the fold-to-fold spread, is **inconclusive**, not a win.
9. **Hand off**: comment on the ticket with the LOG entry ID, commit, MLflow run IDs (scored and exploration), headline numbers, verdict and the **key figures** embedded with captions (commit-pinned raw URLs; see `experiment-plots`). Add a line for the entry to the ticket body's **Experiment runs** section (create it if missing), linking the LOG.md heading on `main` (`https://github.com/AbdulRahmanSilmy/transit-forecasting/blob/main/experiments/<study>/LOG.md#<heading-anchor>`; it resolves once the PR is merged), the MLflow run and the commit, with headline numbers and verdict. In the hand-off comment, also link the entry pinned to its commit (`blob/<commit>/experiments/<study>/LOG.md#<heading-anchor>`) or the PR, so the owner can read it before merging. Never link to a feature branch: branches are deleted after merging and their links break. In the LOG summary row, write the hypothesis as `H? ([#N](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/N))`. Then move the ticket to `Review`. Never move tickets to `Done` or close them; the owner does that after reviewing.

## Branches and links

- Work each ticket on a short-lived branch off `main` and open the PR into `main`. A new study's first PR is its charter (`RESEARCH.md`, `HARNESS.md`, `config.json`, an empty `LOG.md`), so its `main` links resolve from then on.
- Links that must last (issue bodies, LOG.md, docs) point at `main` or at a commit, never at a branch. In-repo links are relative.

## Hard rules

- Never edit the harness files, frozen definitions, success criterion or locked-test dates. Tickets never authorise a harness change; only the owner's own explicit request does. The same goes for every other study's protected files: import them, never edit them. If a ticket can't be tested without a harness change (for example the anchor, the dwell rule, the chaining, the data window or the folds), don't build it: comment on the ticket with the harness change it needs, leave it in `Todo`, and move on to the next ticket.
- Never load, score or plot locked-test data. `--split test` is owner-only.
- Never drop rows by outcome to improve a score. Report exclusions.
- Use at most 10 scored runs per session. Stop after 3 consecutive runs with no improvement over the best baseline, and summarise instead.
- Negative results are logged like positive ones.
- Commit messages follow AGENTS.md prefixes, e.g. `Add: pooled harmonic traversal candidate (H4)`.
