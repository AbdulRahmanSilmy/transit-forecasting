# Overnight research runs

[scripts/overnight_research.py](../scripts/overnight_research.py) works through a
study's tickets while nobody is at the computer. It is an ordinary program, not an
agent: it starts one Claude Code session per ticket, checks the work with fixed rules
and decides whether to go on. It never merges, opens the locked test or moves a ticket
to `Done`.

## What it does

For each ticket, in the order given:

1. **Decides whether to start.** It skips a ticket whose **Needs:** line names one that
   isn't finished. It ends the night after the cutoff (06:00), when the scored runs are
   used up (10), after 3 in a row that didn't give a better model, or once 80% of the
   weekly usage limit is used.
2. **Starts a session** that runs the `research-loop` skill and commits and pushes as it
   goes.
3. **Checks the work:** no protected file changed, the unit tests pass, nothing is
   uncommitted, and every scored run is a development run with a `LOG.md` entry. It
   counts runs in the MLflow store, not from what the session says.
4. **Starts a second session** that recomputes the deciding number with separate code.
   The number must be within 2% of the original (or 0.001, if that is larger), and both
   must agree on whether the model is kept.
5. **Goes on, or stops the night** if anything above failed.

All the work is on one branch, with one draft pull request into `main`. The pull request's
text is the night's summary. Notes, results and recheck code are in
`experiments/<study>/overnight/`.

## Usage limits

The script prints how much of each limit is used as the sessions report it.

- **5-hour limit:** Claude Code waits for the reset, then carries on.
- **Weekly limit:** no ticket starts once 80% is used (`--max-weekly-use`), but one that
  is already running continues. If it reaches the limit and the reset is more than 5.5
  hours away, the session fails and the night ends. Finished steps are already committed.
- **Usage credits:** if they are on, a session may keep going past the limit and cost
  money. Turn them off or cap them with `/usage-credits` first.

## Set up once

Install the `claude` command (the copy inside VS Code isn't on the PATH), then run
`claude` once to sign in:

```bash
curl -fsSL https://claude.ai/install.sh | bash
```

Stop Windows from hibernating while plugged in:

```bash
powercfg.exe /change hibernate-timeout-ac 0
```

## Before each night

1. Review and merge what the tickets depend on, and close those issues. The script
   treats a closed issue as your approval.
2. Save any paper a ticket has to read where the session can open it.
3. Pause Windows updates: *Settings* → *Windows Update* → *Pause*.
4. Plug the laptop in.

The script refuses to start if `data/backtests/` holds a locked day, and its worktree has
no `.env`, so a run can only use development data that is already saved. Run the study's
harness once beforehand if its snapshots aren't there yet. These guard against mistakes,
not against code that goes out of its way.

## Start it

From the main checkout, in a Windows Terminal window (not a Claude session):

```bash
tmux new -s night
conda activate transit_env
python scripts/overnight_research.py --study hwy97_realtime_delays \
  --branch study/hwy97-realtime-1 --tickets 89 90 91 --check
```

`--check` lists anything that isn't ready and starts nothing. Run the command again
without it to begin. Leave the window open, because WSL can shut down once its last window
closes. `--help` lists the limits you can change.

For the first run, give it one ticket and stay nearby.

## In the morning

1. Read the draft pull request: what finished, why it stopped and what you have to decide.
2. Review each ticket's hand-off comment and commits.
3. Mark the pull request ready and merge it with **a merge commit, not a squash**:
   `LOG.md` links to its commits. Then remove the worktree, and use a new branch name next
   time.

Each session's full record is in `data/overnight/<branch>/`, which Git ignores.

## If it stopped

Run the same command again. Within 18 hours it continues the same night, with the same
run budget and cutoff: it skips finished tickets and resumes the interrupted one. Later
than that, it starts a new night on the same branch.

A ticket that **failed its checks** stays stopped. Once you've sorted it out, remove its
entry from `experiments/<study>/overnight/state.json`, commit, and run it again.
