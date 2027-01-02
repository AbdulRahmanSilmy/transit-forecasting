---
name: research-loop
description: "Use when running one iteration of a research experiment under experiments/<study>/ (e.g. hwy97_recurring_delays): pick a hypothesis, estimate the most it could gain, explore it with plots, implement a candidate, run the frozen evaluation harness on development folds, log the result and recommend the next step."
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
2. **Estimate the gain** before exploring or designing: the most this idea could improve the study's deciding score, from development forecasts already saved by earlier runs. Replace the part the idea would fix with its actual or best-in-hindsight value and rescore (for example, use the actual departure delay, or remove the leftover median error per hour and stop). This is an optimistic ceiling, not a forecast: say so, and never use it to tune a design or claim a result. It isn't a scored run.
   - **Ceiling under 2 s:** that is, even in hindsight the idea would lower the current best model's average error (MAE, on the score that decides the ticket) by less than 2 s per stop visit. Use this threshold (owner, 2026-12-27) unless the study's `RESEARCH.md` sets its own. Don't build it yet. Comment on the ticket with the estimate and ask the owner whether to go on. If they named this ticket themselves, ask them directly and wait. Otherwise move it back to `Todo`, take the next one, and don't pick it again until they answer.
   - **Can't be estimated** (no saved forecasts yet, or the ticket is a data fix or a diagnostic): say why in one line and carry on.
3. **Ask for the owner's guess**, only when the hypothesis is about how buses, drivers, passengers or traffic behave; skip it for model details and data fixes. Ask once, in one line: what do they expect, and why? Give the hypothesis and the ceiling, but not your own expectation, so it doesn't anchor them. It's optional: ask in an ordinary message and keep working, never with a question that blocks the run. Only a guess given before the scored run counts.
4. **Explore** with the `experiment-plots` skill before modelling: one plot at a time, look at each one and choose the next from what it shows, until the mechanism and the design are clear. Everything is logged to an MLflow exploration run; mark 2–4 key figures for the reviewer.
5. **Predict** the expected direction and rough size of the effect, and write it in the new LOG entry *before* running, next to the gain estimate and the owner's guess in their own words (`none given` if you asked and got no answer, `not asked` if step 3 didn't apply). Don't change your prediction to match theirs.
6. **Implement** the smallest change that tests it, in the package (`forecasting/forecasting/`). Add NumPy docstrings and focused unit tests. Follow `forecasting-development`.
7. **Run** `cd forecasting && conda run -n transit_env python -m pytest tests/unit -q`, then (from the repo root) the study's harness as its HARNESS.md describes, on development data only, tagged with the hypothesis and LOG ID (for `hwy97_recurring_delays`: `evaluate.py --split dev --hypothesis H? --log-id E0NN`). Commit before the scored run so the log's git hash reproduces it. The run is logged to the local MLflow store (see HARNESS.md).
8. **Check** the sanity outputs HARNESS.md lists (for `hwy97_recurring_delays`: leakage assertions, identical row counts, shuffled control). If any fail, stop and report. Do not interpret the scores.
9. **Record** the LOG entry, citing the MLflow run ID and the exploration run ID, and embedding the key figures (`figures/<log_id>/…`). In the summary row and the entry, write the git hash and the MLflow run ID as links: `[<hash>](https://github.com/AbdulRahmanSilmy/transit-forecasting/commit/<hash>)` (push the commit) and `[<run_id>](http://127.0.0.1:5000/#/experiments/<experiment_id>/runs/<run_id>)`, where `<experiment_id>` is the study's MLflow experiment ID (`mlflow.get_experiment_by_name("<study>").experiment_id`; `1` for `hwy97_recurring_delays`). Then include: results for every baseline the charter defines, Δ vs its reference baseline with CI, Δ vs best baseline, per-fold spread and verdict. Compare the result with your prediction and, if there is one, the owner's guess: say which was closer and what the miss suggests. Update the backlog status, and add new hypotheses the result suggests.
10. **Decide**: keep / discard / refine / inconclusive. A Δ whose CI spans zero, or that is smaller than the fold-to-fold spread, is **inconclusive**, not a win.
11. **Hand off** with a comment on the ticket. It opens with a **short summary**, readable on its own in about a minute by someone who hasn't followed the work:
    - **Finding:** one or two sentences in plain words, with the main number and the verdict. No LOG IDs, model names or undefined terms.
    - **One figure:** the key figure that best shows the finding, with a caption.
    - **Strongest reason to doubt it:** the most likely way the finding is wrong or won't last, specific to this result.
    - **Decision needed:** what the owner has to decide, with your recommendation, or "None".

    Give the same summary in your final message to the owner. Under a **Details** heading in the comment, add the LOG entry ID, commit, MLflow run IDs (scored and exploration), headline numbers, the comparison with the predictions and the other **key figures** embedded with captions (commit-pinned raw URLs; see `experiment-plots`).

    Add a line for the entry to the ticket body's **Experiment runs** section (create it if missing), linking the LOG.md heading on `main` (`https://github.com/AbdulRahmanSilmy/transit-forecasting/blob/main/experiments/<study>/LOG.md#<heading-anchor>`; it resolves once the PR is merged), the MLflow run and the commit, with headline numbers and verdict. In the hand-off comment, also link the entry pinned to its commit (`blob/<commit>/experiments/<study>/LOG.md#<heading-anchor>`) or the PR, so the owner can read it before merging. Never link to a feature branch: branches are deleted after merging and their links break. In the LOG summary row, write the hypothesis as `H? ([#N](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/N))`. Then move the ticket to `Review`. Never move tickets to `Done` or close them; the owner does that after reviewing.

## Branches and links

- Work each ticket on a short-lived branch off `main` and open the PR into `main`, except in an [overnight run](#overnight-runs). A new study's first PR is its charter (`RESEARCH.md`, `HARNESS.md`, `config.json`, an empty `LOG.md`), so its `main` links resolve from then on.
- Links that must last (issue bodies, LOG.md, docs) point at `main` or at a commit, never at a branch. In-repo links are relative.

## Overnight runs

This section applies only when the prompt says it is an overnight run. `scripts/overnight_research.py` started the session, and nobody can answer until morning. The steps above still apply, with these differences:

- **Branch:** commit to the branch that is checked out and push it after every step. Don't create a branch, worktree or PR, and don't switch branches. Another session may have worked on this branch earlier tonight, so read its LOG entries and the notes in `experiments/<study>/overnight/` first.
- **One ticket:** do only the ticket in the prompt. The script chooses the next one.
- **Save progress as you go:** a usage limit or a restart can end the session without warning. After every step, update the notes file named in the prompt and commit it: what is done, what you learned, what comes next, and any MLflow run that isn't in LOG.md yet. Someone who has only the notes and the commits must be able to continue.
- **Scored runs:** the prompt says how many are left. It replaces the limit per session below. Commit before each one, and log it before starting the next.
- **Owner's guess:** don't ask. Write `not asked (overnight run)` in the LOG entry.
- **When the owner has to decide** (the estimated gain is too small, a harness change is needed, a source can't be read): comment on the ticket as usual, set the result's status to `needs_owner` and finish. Don't pick another ticket.
- **Reading:** use a subagent for long papers or wide code searches, and keep only its short summary.
- **Public repository:** the notes and results are committed, so leave out credentials, personal details and local usage information.

Finish by writing the result file named in the prompt, committing everything, including figures, and pushing. Leave no uncommitted files. The script then runs its own checks and has a second session recompute the deciding number.

```json
{
  "status": "finished",
  "kept": false,
  "summary": "The hand-off's Finding, in plain words.",
  "decision_needed": "None",
  "deciding_number": {
    "description": "Leaned ATSE of the model minus the reference's, divided by the reference's, on the nine development weeks without holidays (negative is better)",
    "mlflow_run_id": "the scored run it comes from",
    "model": "name in the saved predictions",
    "reference": "name in the saved predictions",
    "value": -0.0042
  }
}
```

- `status`: `finished` whatever the verdict, or `needs_owner`.
- `kept`: `true` only if the charter's whole rule for keeping a model is met.
- `deciding_number`: the number that rule turns on, unrounded, described so precisely that someone can recompute it from the run's saved predictions. Use `null` if nothing was scored.

## Hard rules

- Never edit the harness files, frozen definitions, success criterion or locked-test dates. Tickets never authorise a harness change; only the owner's own explicit request does. The same goes for every other study's protected files: import them, never edit them. If a ticket can't be tested without a harness change (for example the anchor, the dwell rule, the chaining, the data window or the folds), don't build it: comment on the ticket with the harness change it needs, leave it in `Todo`, and move on to the next ticket.
- Never load, score or plot locked-test data. `--split test` is owner-only.
- Never drop rows by outcome to improve a score. Report exclusions.
- Use at most 10 scored runs per session. Stop after 3 consecutive runs with no improvement over the best baseline, and summarise instead.
- Negative results are logged like positive ones.
- Commit messages follow AGENTS.md prefixes, e.g. `Add: pooled harmonic traversal candidate (H4)`.
