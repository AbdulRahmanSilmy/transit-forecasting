#!/usr/bin/env python3
"""Work through a study's tickets unattended, one Claude session per ticket.

For each ticket this script starts a Claude Code session that runs the
``research-loop`` skill, checks the work with its own rules, then starts a
second session that recomputes the deciding number with separate code. It stops
at the first failed check, when the run budget is spent, or when it is too late
to start another ticket. Everything lands on one branch with a draft pull
request into ``main``. It never merges.

How to prepare the laptop and read the result: docs/overnight-runs.md.

Examples
--------
Check that everything is ready, without starting anything::

    python3 scripts/overnight_research.py --study hwy97_realtime_delays \
        --branch study/hwy97-realtime-1 --tickets 89 90 91 --check

Start the night by running the same command without ``--check``.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

# A restart within this time continues the same night: same budget, same cutoff.
NIGHT_HOURS = 18
# Long enough for the 5-hour limit to reset; a weekly limit fails at once.
USAGE_LIMIT_WAIT_MS = int(5.5 * 3600 * 1000)
ATTEMPTS_PER_TICKET = 2
# How far a recomputed number may be from the original: whichever is larger.
RECHECK_ABSOLUTE, RECHECK_RELATIVE = 0.001, 0.02
# BC is on UTC-7 all year and a service day starts at 03:00, so 10:00 UTC.
SERVICE_DAY_START_UTC = timedelta(hours=10)

# No overnight ticket may change these, whatever its study.
ALWAYS_PROTECTED = (
    ".claude/",
    ".github/",
    ".vscode/",
    ".worktreeinclude",
    "AGENTS.md",
    "data_ingestion/",
    "docs/agent-research-loop.md",
    "docs/overnight-runs.md",
    "scripts/",
)
OPEN_RESEARCH_SECTIONS = ("Backlog", "Findings")


class Stop(Exception):
    """A reason to end the night."""


@dataclass
class Ticket:
    """One GitHub issue to work on.

    Attributes
    ----------
    number : int
        Issue number.
    key : str
        Backlog ID from the title, such as ``RT1``.
    title : str
        Issue title.
    needs : list of str
        Backlog IDs its **Needs:** line names.
    """

    number: int
    key: str
    title: str
    needs: list[str]


def say(text):
    """Print a line with the time.

    Parameters
    ----------
    text : str
        Message.
    """
    print(f"{datetime.now():%H:%M:%S}  {text}", flush=True)


def run(*command, cwd=None, check=True, timeout=300):
    """Run a command and return its standard output, stripped.

    Parameters
    ----------
    *command : str
        Program and arguments.
    cwd : str or pathlib.Path, optional
        Directory to run in.
    check : bool, optional
        Raise ``Stop`` if the command fails; otherwise return its output anyway.
    timeout : float, optional
        Seconds to wait.

    Returns
    -------
    str
        Standard output.
    """
    try:
        done = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Stop(f"`{' '.join(command[:3])}` couldn't run: {exc}") from exc
    if check and done.returncode:
        detail = (done.stderr or done.stdout).strip()[-600:]
        raise Stop(f"`{' '.join(command[:3])}` failed: {detail}")
    return done.stdout.strip()


# --- What a ticket may not change -------------------------------------------


def harness_files(text, own):
    """Read the protected files from a study's ``HARNESS.md``.

    Parameters
    ----------
    text : str
        Contents of ``HARNESS.md``. Only the part before the first ``##``
        heading is read.
    own : bool
        True for the study being worked on. Then files that a paragraph says it
        imports from another study count too, not just the bulleted ones.

    Returns
    -------
    set of str
        Paths relative to the repository root.
    """
    files = set()
    for block in re.split(r"\n\s*\n", text.split("\n## ")[0]):
        if block.startswith("Candidate"):
            continue  # the paragraph on files agents may change
        if not own:
            block = "\n".join(x for x in block.splitlines() if x.startswith("- "))
        for name in re.findall(r"`([\w./-]+\.(?:py|json))`", block):
            files.add(name if "/" in name else f"forecasting/forecasting/{name}")
    return files


def protected_paths(read, study, studies):
    """List every file and folder that overnight work must leave alone.

    Parameters
    ----------
    read : callable
        Returns the contents of a repository path on ``main``.
    study : str
        Study being worked on.
    studies : list of str
        All studies.

    Returns
    -------
    tuple of (set of str, set of str)
        The study's own harness files, and all protected paths (folders end in
        ``/``).
    """
    own = harness_files(read(f"experiments/{study}/HARNESS.md"), own=True)
    if not own:
        raise Stop(f"No protected files found in experiments/{study}/HARNESS.md.")
    paths = own | set(ALWAYS_PROTECTED)
    paths |= {f"experiments/{study}/{x}" for x in ("HARNESS.md", "config.json")}
    for other in studies:
        if other != study:
            paths.add(f"experiments/{other}/")
            paths |= harness_files(read(f"experiments/{other}/HARNESS.md"), own=False)
    return own, paths


def touched(changed, protected):
    """Return the changed files that are protected.

    Parameters
    ----------
    changed : iterable of str
        Changed paths.
    protected : iterable of str
        Protected paths; folders end in ``/``.

    Returns
    -------
    list of str
        Protected paths that changed, sorted.
    """
    return sorted(
        name
        for name in changed
        if any(
            name.startswith(path) if path.endswith("/") else name == path
            for path in protected
        )
    )


def fixed_research_text(text):
    """Return ``RESEARCH.md`` without the sections agents may edit.

    Parameters
    ----------
    text : str
        Contents of ``RESEARCH.md``.

    Returns
    -------
    str
        Everything outside the Backlog and Findings sections.
    """
    sections = re.split(r"(?m)^(?=## )", text)
    return "".join(
        part
        for part in sections
        if not part.startswith(tuple(f"## {x}" for x in OPEN_RESEARCH_SECTIONS))
    )


# --- Reading tickets, runs and data ------------------------------------------


def parse_ticket(issue, study):
    """Turn a GitHub issue into a ticket, or refuse it.

    Parameters
    ----------
    issue : dict
        ``gh issue view`` output with number, title, body, state and labels.
    study : str
        Study it must belong to.

    Returns
    -------
    Ticket
        The ticket.
    """
    number, title = issue["number"], issue["title"]
    if issue["state"] != "OPEN":
        raise Stop(f"#{number} is closed.")
    if f"study:{study}" not in {label["name"] for label in issue["labels"]}:
        raise Stop(f"#{number} isn't labelled study:{study}.")
    match = re.match(r"([A-Z]+)\d+\b", title)
    if not match:
        raise Stop(f"#{number} has no backlog ID at the start of its title.")
    line = re.search(r"(?m)^\*\*Needs:\*\*(.*)$", issue["body"] or "")
    needs = re.findall(rf"\b{match[1]}\d+\b", line[1]) if line else []
    return Ticket(number, match[0], title, list(dict.fromkeys(needs)))


def scored_runs(database, experiment, since):
    """List the harness runs saved to MLflow since a time, oldest first.

    Exploration runs don't count; deleted runs do.

    Parameters
    ----------
    database : pathlib.Path
        MLflow's SQLite file.
    experiment : str
        Experiment name.
    since : datetime.datetime
        Earliest start time.

    Returns
    -------
    list of dict
        ``run_id`` plus the run's tags.
    """
    if not database.is_file():
        return []
    query = """
        SELECT r.run_uuid, t.key, t.value FROM runs r
        JOIN experiments e ON e.experiment_id = r.experiment_id
        JOIN tags t ON t.run_uuid = r.run_uuid
        WHERE e.name = ? AND r.start_time >= ?
        ORDER BY r.start_time, r.run_uuid
    """
    with contextlib.closing(
        sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=30)
    ) as store:
        rows = store.execute(
            query, (experiment, int(since.timestamp() * 1000))
        ).fetchall()
    runs = {}
    for run_id, key, value in rows:
        runs.setdefault(run_id, {"run_id": run_id})[key] = value
    return [
        tags
        for tags in runs.values()
        if "split" in tags and tags.get("run_type") != "exploration"
    ]


def run_problems(runs, log):
    """Check that scored runs are allowed and logged.

    Parameters
    ----------
    runs : list of dict
        Output of ``scored_runs``.
    log : str
        Contents of the study's ``LOG.md``.

    Returns
    -------
    list of str
        Problems found.
    """
    problems = []
    for item in runs:
        name = item.get("log_id") or item["run_id"]
        if item["split"] != "dev":
            problems.append(f"Run {name} scored the {item['split']} split.")
        if item.get("git_dirty") == "True":
            problems.append(f"Run {name} was scored with uncommitted changes.")
        if not item.get("log_id") or not re.search(
            rf"(?m)^### {re.escape(name)}\b", log
        ):
            problems.append(f"Run {name} has no entry in LOG.md.")
    return problems


def locked_snapshots(backtests, locked_days):
    """Find saved datasets that contain rows from a locked day.

    Parameters
    ----------
    backtests : pathlib.Path
        Folder of saved datasets.
    locked_days : list of dict
        Windows with ``first_day`` and ``last_day``.

    Returns
    -------
    list of str
        Dataset names.
    """
    windows = []
    for window in locked_days:
        first, last = (
            datetime.fromisoformat(window[key]).replace(tzinfo=timezone.utc)
            + SERVICE_DAY_START_UTC
            for key in ("first_day", "last_day")
        )
        windows.append((first, last + timedelta(days=1)))

    def utc(text):
        moment = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
        if moment.tzinfo is None:
            return moment.replace(tzinfo=timezone.utc)
        return moment

    found = []
    for manifest in sorted(backtests.glob("*/metadata.json")):
        data = json.loads(manifest.read_text())
        for table in ("trip", "vehicle"):
            start, end = data[f"{table}_start_utc"], data[f"{table}_end_utc"]
            if start is None or end is None:
                continue  # an empty table
            if any(utc(start) < stop and utc(end) >= begin for begin, stop in windows):
                found.append(manifest.parent.name)
                break
    return found


# --- Checking what the sessions report ---------------------------------------


def read_json(path):
    """Read a JSON object that a session wrote.

    Parameters
    ----------
    path : pathlib.Path
        File to read.

    Returns
    -------
    dict or None
        The object, or None if the file is missing or isn't a JSON object.
    """
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def is_number(value):
    """Return whether a JSON value is a finite number.

    Parameters
    ----------
    value : object
        Value to test.

    Returns
    -------
    bool
        False for booleans, NaN and infinities.
    """
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and abs(value) < float("inf")
    )


def result_problems(result, scored):
    """Check a ticket's result file.

    Parameters
    ----------
    result : dict
        Contents of ``<ID>.json``.
    scored : list of dict
        Scored runs the ticket made.

    Returns
    -------
    list of str
        Problems found.
    """
    problems = []
    if result.get("status") not in ("finished", "needs_owner"):
        problems.append("The result's status isn't 'finished' or 'needs_owner'.")
    if not isinstance(result.get("kept"), bool):
        problems.append("The result doesn't say whether the model was kept.")
    if result.get("kept") and not scored:
        problems.append("The result keeps a model that was never scored.")
    number = result.get("deciding_number")
    if scored and result.get("status") == "finished":
        if not isinstance(number, dict) or not is_number(number.get("value")):
            problems.append("The result has no deciding number.")
        elif number.get("mlflow_run_id") not in {x["run_id"] for x in scored}:
            problems.append("The deciding number isn't from one of this ticket's runs.")
    return problems


def recheck_problems(result, recheck):
    """Compare the recomputed number and decision with the original.

    Parameters
    ----------
    result : dict
        Contents of ``<ID>.json``.
    recheck : dict or None
        Contents of ``<ID>-recheck.json``.

    Returns
    -------
    list of str
        Disagreements.
    """
    if recheck is None or not is_number(recheck.get("value")):
        return ["The recheck gave no number."]
    problems = []
    original = result["deciding_number"]["value"]
    allowed = max(RECHECK_ABSOLUTE, RECHECK_RELATIVE * abs(original))
    if abs(recheck["value"] - original) > allowed:
        problems.append(
            f"The recheck got {recheck['value']:.4g}, not {original:.4g} "
            f"(allowed difference {allowed:.2g})."
        )
    if recheck.get("keep_rule_met") is not result["kept"]:
        problems.append("The recheck disagrees on whether the keep rule is met.")
    return problems


# --- Laptop ------------------------------------------------------------------


def windows_setting(group, name):
    """Read a Windows power setting for mains power.

    Parameters
    ----------
    group, name : str
        ``powercfg`` aliases, such as ``SUB_SLEEP`` and ``STANDBYIDLE``.

    Returns
    -------
    int or None
        The setting, or None if it can't be read.
    """
    text = run("powercfg.exe", "/qh", "SCHEME_CURRENT", group, name, check=False)
    values = re.findall(r"0x[0-9a-fA-F]{8}\b", text)
    return int(values[-2], 16) if len(values) >= 2 else None


def power_problems(supplies=Path("/sys/class/power_supply")):
    """Check that the laptop will stay on.

    Parameters
    ----------
    supplies : pathlib.Path, optional
        Where Linux lists power supplies.

    Returns
    -------
    tuple of (list of str, list of str)
        Problems that stop the night from starting, and warnings.
    """
    problems, warnings = [], []
    mains = [path.read_text().strip() for path in supplies.glob("AC*/online")]
    if mains and "1" not in mains:
        problems.append("The laptop is on battery. Plug it in.")
    if not shutil.which("powercfg.exe"):
        return problems, warnings
    checks = (
        ("SUB_SLEEP", "STANDBYIDLE", "sleeps", "standby-timeout-ac 0"),
        ("SUB_SLEEP", "HIBERNATEIDLE", "hibernates", "hibernate-timeout-ac 0"),
    )
    for group, name, verb, fix in checks:
        seconds = windows_setting(group, name)
        if seconds is None:
            warnings.append(f"Couldn't check when the laptop {verb}.")
        elif seconds:
            problems.append(
                f"The laptop {verb} after {seconds // 60} idle minutes even when "
                f"plugged in. Run: powercfg.exe /change {fix}"
            )
    if windows_setting("SUB_BUTTONS", "LIDACTION"):
        warnings.append("Closing the lid stops the laptop. Leave it open.")
    if shutil.which("reg.exe"):
        key = r"HKLM\SOFTWARE\Microsoft\WindowsUpdate\UX\Settings"
        if "REG_SZ" not in run(
            "reg.exe", "query", key, "/v", "PauseUpdatesExpiryTime", check=False
        ):
            warnings.append(
                "Windows updates aren't paused, so Windows may restart overnight."
            )
    return problems, warnings


# --- Claude sessions ---------------------------------------------------------

TICKET_PROMPT = """\
/research-loop Ticket #{number} ({key}) of the study {study}, as an overnight run.

Nobody is at the computer. Follow the skill's "Overnight runs" section.

- Work in this worktree, on the branch `{branch}` that is checked out. The owner
  chose it as the base for tonight's work: don't create a branch, a worktree or
  a pull request.
- At most {budget} scored runs for this ticket.
- Notes file: `{folder}/{key}.md`. Result file: `{folder}/{key}.json`.
{resume}"""

RESUME_PROMPT = """\
- An earlier session on this ticket was interrupted. Start from the notes file,
  `git log` and `git status`. Check what is already done before repeating it,
  above all scored runs, and keep any uncommitted work that is still good.
"""

RECHECK_PROMPT = """\
Recompute one result of the study {study} with separate code. Nobody is at the
computer, so don't wait for answers.

What to recompute: {description}
Model: {model}. Compared with: {reference}.
MLflow run: {run_id}, experiment `{study}`, in the store
`{data}/mlflow/mlflow.db`. Use its saved predictions.

- Read `experiments/{study}/RESEARCH.md` for the definitions and the rule for
  keeping a model, then write your own code from those definitions. Don't import
  or copy the harness's scoring code.
- Work blind: until your files are written, don't open `{folder}/{key}.json`,
  `{folder}/{key}.md`, the study's LOG.md, the run's metrics or the ticket's
  comments.
- Work out whether the whole keep rule is met, not only the headline number.
- Don't score anything with the harness, don't load other data, don't commit, and
  change nothing outside `{folder}/`.

Save your code as `{folder}/{key}-recheck.py`, run `pre-commit run --files` on it
and fix what it reports. Save the result as `{folder}/{key}-recheck.json`:

{{"value": <number, same unit and sign as described above>,
  "keep_rule_met": <true or false>,
  "notes": "<one or two sentences>"}}
"""


def read_usage(event):
    """Read how much of each plan limit is used from a session event.

    Parameters
    ----------
    event : dict
        A ``rate_limit_event``. Its ``unifiedWindows`` field isn't documented,
        so it may be missing.

    Returns
    -------
    dict
        Share used, from 0 to 1, by limit (``five_hour``, ``seven_day``).
    """
    info = event.get("rate_limit_info") or {}
    return {
        name: window["utilization"]
        for name, window in (info.get("unifiedWindows") or {}).items()
        if isinstance(window, dict) and is_number(window.get("utilization"))
    }


def run_session(command, prompt, cwd, log, hours, usage):
    """Run one unattended Claude session and wait for it to end.

    Parameters
    ----------
    command : list of str
        ``claude`` and its options.
    prompt : str
        Instructions, passed on standard input.
    cwd : pathlib.Path
        Worktree.
    log : pathlib.Path
        File that receives the session's events.
    hours : float
        Longest the session may take, including waits for a usage limit.
    usage : dict
        Updated with the latest ``read_usage`` values as they arrive.

    Returns
    -------
    str or None
        Why the session failed, or None if it ended normally.
    """
    env = {
        **os.environ,
        "CLAUDE_CODE_RETRY_WATCHDOG": "1",
        "CLAUDE_CODE_RETRY_WATCHDOG_MAX_USAGE_LIMIT_WAIT_MS": str(USAGE_LIMIT_WAIT_MS),
        # A scored run can take longer than the default 10-minute ceiling.
        "BASH_DEFAULT_TIMEOUT_MS": str(30 * 60 * 1000),
        "BASH_MAX_TIMEOUT_MS": str(2 * 3600 * 1000),
    }
    timed_out = threading.Event()
    final, last_wait, shown = None, None, None
    with log.open("a") as sink:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

        def kill():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)

        def give_up():
            timed_out.set()
            kill()

        timer = threading.Timer(hours * 3600, give_up)
        timer.start()
        try:
            with contextlib.suppress(BrokenPipeError):
                process.stdin.write(prompt)
                process.stdin.close()
            for line in process.stdout:
                sink.write(line)
                sink.flush()
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("type") == "result":
                    final = event
                elif event.get("type") == "rate_limit_event":
                    usage.update(read_usage(event))
                    # Report each further tenth, not every request.
                    tenths = {name: int(10 * used) for name, used in usage.items()}
                    if usage and tenths != shown:
                        text = ", ".join(f"{k} {v:.0%}" for k, v in usage.items())
                        say(f"  plan usage: {text}")
                        shown = tenths
                elif event.get("subtype") == "api_retry" and event.get("usage_limit"):
                    resets = event["usage_limit"].get("resets_at")
                    if resets and resets != last_wait:
                        at = datetime.fromtimestamp(resets)
                        say(f"  usage limit hit; waiting until {at:%a %H:%M}")
                        last_wait = resets
            process.wait()
        finally:
            timer.cancel()
            kill()  # anything the session left running
            process.wait()
    if timed_out.is_set():
        return f"the session was stopped after {hours:g} hours"
    if final is None:
        return f"the session ended without a result (exit code {process.returncode})"
    if final.get("is_error"):
        reason = final.get("result") or final.get("subtype")
        return f"the session failed: {str(reason)[:300]}"
    return None


# --- The night ---------------------------------------------------------------


class Night:
    """One night's work on a study.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line options.
    """

    def __init__(self, args):
        self.args = args
        common = Path(
            run("git", "rev-parse", "--path-format=absolute", "--git-common-dir")
        )
        self.main = common.parent
        self.data = self.main / "data"
        name = args.branch.replace("/", "-")
        self.tree = self.main / ".claude" / "worktrees" / name
        self.folder = f"experiments/{args.study}/overnight"
        self.logs = self.data / "overnight" / name
        self.state = {}
        self.tickets = []
        self.pull = None
        self.usage = {}

    def git(self, *args, **options):
        """Run git in the worktree and return its output."""
        return run("git", *args, cwd=self.tree, **options)

    def on_main(self, path):
        """Return a file's contents on ``origin/main``."""
        return run("git", "show", f"origin/main:{path}", cwd=self.main)

    def log_text(self):
        """Return the study's ``LOG.md`` from the worktree."""
        return (self.tree / f"experiments/{self.args.study}/LOG.md").read_text()

    # Preparation

    def prepare(self):
        """Check everything that must hold before the night starts.

        Returns
        -------
        list of str
            Problems that stop it from starting.
        """
        args, problems = self.args, []
        if os.environ.get("CLAUDECODE"):
            problems.append("Start this from your own terminal, not a Claude session.")
        self.claude = shutil.which(args.claude)
        if not self.claude:
            problems.append(
                "The `claude` command isn't installed. See docs/overnight-runs.md."
            )
        for tool in ("gh", "conda"):
            if not shutil.which(tool):
                problems.append(f"The `{tool}` command isn't on the PATH.")
        power, warnings = power_problems()
        problems += power
        for text in warnings:
            say(f"WARNING: {text}")

        run("git", "fetch", "origin", cwd=self.main)
        listed = run(
            *("git", "ls-tree", "-r", "--name-only", "origin/main"), cwd=self.main
        ).splitlines()
        self.studies = sorted(
            {
                Path(x).parts[1]
                for x in listed
                if re.fullmatch(r"experiments/[^/]+/HARNESS\.md", x)
            }
        )
        if args.study not in self.studies:
            raise Stop(f"{args.study} has no HARNESS.md on main.")
        own, self.protected = protected_paths(self.on_main, args.study, self.studies)
        missing = sorted(own - set(listed))
        if missing:
            problems.append(f"The harness isn't on main yet: {', '.join(missing)}.")
        self.config = json.loads(self.on_main(f"experiments/{args.study}/config.json"))
        locked = []
        for study in self.studies:
            config = json.loads(self.on_main(f"experiments/{study}/config.json"))
            locked += config.get("locked_days", [])
        found = locked_snapshots(self.data / "backtests", locked)
        if found:
            problems.append(f"data/backtests holds locked days: {', '.join(found)}.")

        fields = "number,title,body,state,labels"
        for number in args.tickets:
            issue = run(
                "gh", "issue", "view", str(number), "--json", fields, cwd=self.main
            )
            self.tickets.append(parse_ticket(json.loads(issue), args.study))
        issues = run(
            *("gh", "issue", "list", "--label", f"study:{args.study}"),
            *("--state", "all", "--limit", "500", "--json", "number,title,state"),
            cwd=self.main,
        )
        self.issues = {
            match[0]: issue
            for issue in json.loads(issues)
            if (match := re.match(r"[A-Z]+\d+\b", issue["title"]))
        }
        problems += self.branch_problems()
        self.load_state()
        tonight = {ticket.key for ticket in self.tickets}
        for ticket in self.tickets:
            for need in ticket.needs:
                if need not in tonight and not self.is_done(need):
                    number = self.issues.get(need, {}).get("number", "?")
                    problems.append(
                        f"{ticket.key} needs {need} (#{number}), which is still open. "
                        "Close it once you've approved it, or add it to --tickets."
                    )
        return problems

    def branch_problems(self):
        """Check the branch and its worktree, if they exist already."""
        args = self.args
        merged = run(
            *("gh", "pr", "list", "--head", args.branch, "--state", "merged"),
            *("--json", "number"),
            cwd=self.main,
        )
        if json.loads(merged):
            return [f"{args.branch} was already merged. Choose a new --branch."]
        if not self.tree.exists():
            heads = run(
                *(
                    "git",
                    "branch",
                    "--all",
                    "--list",
                    args.branch,
                    f"origin/{args.branch}",
                ),
                cwd=self.main,
            )
            if heads:
                return [
                    f"{args.branch} exists without its worktree. Run: git worktree "
                    f"add {self.tree} {args.branch}"
                ]
            return []
        problems = []
        if self.git("branch", "--show-current") != args.branch:
            problems.append(f"{self.tree} isn't on {args.branch}.")
        if (self.tree / ".env").exists():
            problems.append(
                f"Delete {self.tree}/.env: the night runs without credentials."
            )
        if self.git("merge-base", "HEAD", "origin/main") != self.git(
            "rev-parse", "origin/main"
        ):
            problems.append(
                f"main has moved on. Run: git -C {self.tree} merge origin/main"
            )
        return problems

    def load_state(self):
        """Read the progress file, and decide if this continues a night."""
        saved = read_json(self.tree / self.folder / "state.json") or {}
        self.state = {"night_started": None, "tickets": {}, **saved}
        now = datetime.now(timezone.utc)
        started = self.state["night_started"]
        self.started = datetime.fromisoformat(started) if started else None
        if self.started is None or now - self.started > timedelta(hours=NIGHT_HOURS):
            self.started = now
            self.state["night_started"] = now.isoformat(timespec="seconds")
            self.state["tonight"] = []
        hour, minute = map(int, self.args.until.split(":"))
        local = self.started.astimezone()
        cutoff = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
        self.cutoff = cutoff if cutoff > local else cutoff + timedelta(days=1)

    def is_done(self, key):
        """Return whether a backlog item is finished, here or on GitHub."""
        entry = self.state["tickets"].get(key, {})
        return (
            entry.get("status") == "finished"
            or self.issues.get(key, {}).get("state") == "CLOSED"
        )

    def set_up(self):
        """Create the branch, worktree and draft pull request if needed."""
        self.logs.mkdir(parents=True, exist_ok=True)
        if not self.tree.exists():
            run(
                *("git", "worktree", "add", "--no-track", "-b", self.args.branch),
                *(str(self.tree), "origin/main"),
                cwd=self.main,
            )
        unfinished = any(
            entry["status"] == "in_progress" for entry in self.state["tickets"].values()
        )
        if self.git("status", "--porcelain") and not unfinished:
            raise Stop(f"{self.tree} has uncommitted changes.")
        (self.tree / self.folder).mkdir(parents=True, exist_ok=True)
        self.save("start an overnight run")
        found = json.loads(
            run(
                *("gh", "pr", "list", "--head", self.args.branch, "--state", "open"),
                *("--json", "url"),
                cwd=self.main,
            )
        )
        if found:
            self.pull = found[0]["url"]
        else:
            self.pull = run(
                *("gh", "pr", "create", "--draft", "--base", "main"),
                *("--head", self.args.branch),
                *("--title", f"Overnight research: {self.args.study}"),
                *("--body", self.summary("The night has started.")),
                cwd=self.tree,
            ).splitlines()[-1]
        say(f"Draft pull request: {self.pull}")

    def save(self, message):
        """Commit and push the script's own files, and nothing else.

        Parameters
        ----------
        message : str
            Commit message without its prefix.
        """
        path = self.tree / self.folder / "state.json"
        path.write_text(json.dumps(self.state, indent=2) + "\n")
        try:
            for attempt in range(2):
                self.git("add", "--", self.folder)
                if not self.git("diff", "--cached", "--name-only", "--", self.folder):
                    break
                try:
                    self.git("commit", "-m", f"Chore: {message}", "--", self.folder)
                    break
                except Stop:
                    if attempt:  # the first failure may be a formatter fixing files
                        raise
        finally:  # the session's own commits should reach GitHub either way
            self.git("push", "--set-upstream", "origin", self.args.branch)

    # One ticket

    def scored(self, since):
        """Return the scored runs of this study since a time."""
        return scored_runs(
            self.data / "mlflow" / "mlflow.db", self.config["study"], since
        )

    def command(self):
        """Return the ``claude`` command for an unattended session."""
        # The hooks already refuse merges and locked-test runs when nobody can
        # answer. These rules also stop the file tools; `problems` checks the rest.
        denied = ["Bash(gh pr merge *)", "Bash(git push --force *)"]
        for path in sorted(self.protected):
            pattern = f"{path}**" if path.endswith("/") else path
            denied.append(f"Edit(/{self.tree}/{pattern})")
        denied += [f"Read(/{self.main}/.env)", f"Read(/{self.main}/**/.env)"]
        command = [self.claude, "-p", "--permission-mode", "auto"]
        command += ["--permission-prompts", "none"]
        command += ["--output-format", "stream-json", "--verbose"]
        if self.args.model:
            command += ["--model", self.args.model]
        if self.args.effort:
            command += ["--effort", self.args.effort]
        return command + ["--disallowedTools", *denied]

    def session(self, key, prompt):
        """Run a session and return why it failed, or None."""
        log = self.logs / f"{self.started.astimezone():%Y%m%d}_{key}.jsonl"
        say(f"  log: {log}")
        hours = self.args.max_session_hours
        return run_session(self.command(), prompt, self.tree, log, hours, self.usage)

    def problems(self, before, since):
        """Check the branch after a ticket session.

        Parameters
        ----------
        before : str
            Commit the session started from.
        since : datetime.datetime
            When the ticket was first started.

        Returns
        -------
        list of str
            Problems found.
        """
        found = []
        if self.git("branch", "--show-current") != self.args.branch:
            return ["The session switched branches."]
        if self.git("merge-base", before, "HEAD") != before:
            found.append("The session rewrote earlier commits.")
        if self.git("status", "--porcelain"):
            found.append("The session left uncommitted changes.")
        base = self.git("merge-base", "origin/main", "HEAD")
        changed = self.git("diff", "--no-renames", "--name-only", base).splitlines()
        bad = touched(changed, self.protected)
        if bad:
            found.append(f"Protected files changed: {', '.join(bad)}.")
        charter = f"experiments/{self.args.study}/RESEARCH.md"
        if charter in changed:
            path = self.tree / charter
            now = path.read_text() if path.exists() else ""
            old = self.git("show", f"{base}:{charter}")
            if fixed_research_text(now).strip() != fixed_research_text(old).strip():
                found.append("RESEARCH.md changed outside Backlog and Findings.")
        found += run_problems(self.scored(since), self.log_text())
        say("  running the unit tests")
        try:
            run(
                *("conda", "run", "-n", "transit_env"),
                *("python", "-m", "pytest", "tests/unit", "-q"),
                cwd=self.tree / "forecasting",
                timeout=1800,
            )
        except Stop as stop:
            found.append(f"The unit tests don't pass. {stop}")
        return found

    def work(self, ticket, budget):
        """Do one ticket: the session, the checks and the recheck.

        Parameters
        ----------
        ticket : Ticket
            Ticket to work on.
        budget : int
            Scored runs it may use.
        """
        now = datetime.now(timezone.utc)
        entry = self.state["tickets"].get(ticket.key, {})
        resume = entry.get("status") == "in_progress"
        if not resume:
            entry = {"issue": ticket.number, "started": now.isoformat()}
            entry["commit"] = self.git("rev-parse", "HEAD")
        entry["status"] = "in_progress"
        self.state["tickets"][ticket.key] = entry
        if ticket.key not in self.state["tonight"]:
            self.state["tonight"].append(ticket.key)
        self.save(f"start {ticket.key}")
        since = datetime.fromisoformat(entry["started"])

        path = self.tree / self.folder / f"{ticket.key}.json"
        before, allowed = len(self.scored(since)), budget
        for _ in range(ATTEMPTS_PER_TICKET):
            if resume and read_json(path):
                break  # only the checks were left
            budget = allowed - (len(self.scored(since)) - before)
            prompt = TICKET_PROMPT.format(
                number=ticket.number,
                key=ticket.key,
                study=self.args.study,
                branch=self.args.branch,
                budget=max(budget, 0),
                folder=self.folder,
                resume=RESUME_PROMPT if resume else "",
            )
            failure = self.session(ticket.key, prompt)
            if failure:
                raise Stop(f"{ticket.key}: {failure}.")
            resume = True
        result = read_json(path)
        if result is None:
            raise Stop(
                f"{ticket.key}: no result file after {ATTEMPTS_PER_TICKET} tries."
            )

        runs = self.scored(since)
        found = self.problems(entry["commit"], since) + result_problems(result, runs)
        if len(runs) - before > allowed:
            found.append(f"It used {len(runs) - before} scored runs, not {allowed}.")
        entry |= {
            "scored_runs": len(runs),
            "log_ids": [x.get("log_id", "") for x in runs],
            "kept": result.get("kept"),
            "summary": str(result.get("summary", "")),
            "decision_needed": str(result.get("decision_needed", "")),
        }
        if not found and runs and result["status"] == "finished":
            found = self.recheck(ticket, result)
            entry["rechecked"] = not found
        if found:
            entry["status"] = "failed"
            raise Stop(f"{ticket.key} failed its checks: " + " ".join(found))
        entry["status"] = result["status"]
        self.save(f"record {ticket.key} as {entry['status'].replace('_', ' ')}")

    def recheck(self, ticket, result):
        """Recompute the deciding number in a second session.

        Parameters
        ----------
        ticket : Ticket
            Ticket that was worked on.
        result : dict
            Its result file.

        Returns
        -------
        list of str
            Disagreements and other problems.
        """
        say(f"{ticket.key}: recomputing the deciding number")
        number, head = result["deciding_number"], self.git("rev-parse", "HEAD")
        target = self.tree / self.folder / f"{ticket.key}-recheck.json"
        target.unlink(missing_ok=True)  # never accept an older recheck
        prompt = RECHECK_PROMPT.format(
            study=self.args.study,
            key=ticket.key,
            folder=self.folder,
            data=self.data,
            description=number.get("description"),
            model=number.get("model"),
            reference=number.get("reference"),
            run_id=number["mlflow_run_id"],
        )
        runs = len(self.scored(self.started))
        failure = self.session(f"{ticket.key}-recheck", prompt)
        if failure:
            raise Stop(f"{ticket.key} recheck: {failure}.")
        found = recheck_problems(result, read_json(target))
        if len(self.scored(self.started)) != runs:
            found.append("The recheck made a scored run.")
        if self.git("rev-parse", "HEAD") != head:
            found.append("The recheck made commits.")
        allowed = {
            f"{self.folder}/{ticket.key}-recheck.{kind}" for kind in ("py", "json")
        }
        changed = set(
            self.git("diff", "--no-renames", "--name-only", "HEAD").splitlines()
        )
        changed |= set(
            self.git("ls-files", "--others", "--exclude-standard").splitlines()
        )
        if changed - allowed:
            extra = ", ".join(sorted(changed - allowed))
            found.append(f"The recheck changed other files: {extra}.")
        return found

    # The whole night

    def streak(self):
        """Count tonight's scored runs since a model was last kept."""
        count = 0
        for key in self.state["tonight"]:
            entry = self.state["tickets"][key]
            count = 0 if entry.get("kept") else count + entry.get("scored_runs", 0)
        return count

    def go(self):
        """Work through the tickets and return why the night ended."""
        for ticket in self.tickets:
            status = self.state["tickets"].get(ticket.key, {}).get("status")
            if status in ("finished", "needs_owner"):
                say(f"{ticket.key}: already {status.replace('_', ' ')}, skipped")
                continue
            if status == "failed":
                raise Stop(
                    f"{ticket.key} failed its checks earlier. Once it's sorted out, "
                    f"remove its entry from {self.folder}/state.json."
                )
            waiting = [need for need in ticket.needs if not self.is_done(need)]
            if waiting:
                say(f"{ticket.key}: skipped, because it needs {', '.join(waiting)}")
                continue
            if datetime.now().astimezone() >= self.cutoff:
                return f"It was past {self.args.until}, so {ticket.key} wasn't started."
            budget = self.args.max_runs - len(self.scored(self.started))
            if budget <= 0 and status != "in_progress":
                return f"All {self.args.max_runs} scored runs were used."
            if self.usage.get("seven_day", 0) >= self.args.max_weekly_use:
                return (
                    f"The weekly usage limit was at least {self.args.max_weekly_use:.0%} "
                    f"used, so {ticket.key} wasn't started."
                )
            if self.streak() >= self.args.max_without_gain:
                return (
                    f"{self.streak()} scored runs in a row didn't give a better model."
                )
            say(f"{ticket.key}: {ticket.title} (#{ticket.number}), {budget} runs left")
            self.work(ticket, budget)
            status = self.state["tickets"][ticket.key]["status"]
            say(f"{ticket.key}: {status.replace('_', ' ')}")
        return "Every ticket was finished, handed to you or skipped."

    def summary(self, reason):
        """Write the night's summary, which is also the pull request's text.

        Parameters
        ----------
        reason : str
            Why the night ended.

        Returns
        -------
        str
            Markdown.
        """
        lines = [
            f"Overnight work on `experiments/{self.args.study}`. "
            "**Merge it with a merge commit, not a squash:** LOG.md links to its commits.",
            "",
            f"**Last update ({datetime.now():%Y-%m-%d %H:%M}):** {reason}",
            "",
            "| Ticket | Status | Scored runs | Kept | Recheck agrees |",
            "|---|---|---|---|---|",
        ]
        tickets = dict(self.state["tickets"])
        for ticket in self.tickets:
            tickets.setdefault(ticket.key, {"issue": ticket.number})
        words = {True: "yes", False: "no", None: "–"}
        for key, entry in tickets.items():
            status = entry.get("status", "not started").replace("_", " ")
            lines.append(
                f"| {key} (#{entry['issue']}) | {status} | "
                f"{entry.get('scored_runs', '–')} | {words[entry.get('kept')]} | "
                f"{words[entry.get('rechecked')]} |"
            )
        for key, entry in tickets.items():
            if entry.get("summary"):
                lines += ["", f"**{key}:** {entry['summary']}"]
                decision = entry.get("decision_needed") or "None"
                lines += ["", f"Decision needed: {decision}"]
        lines += ["", "🤖 Generated with [Claude Code](https://claude.com/claude-code)"]
        return "\n".join(lines) + "\n"

    def finish(self, reason):
        """Save, push and publish the summary.

        Parameters
        ----------
        reason : str
            Why the night ended.
        """
        text = self.summary(reason)
        (self.tree / self.folder / "summary.md").write_text(text)
        self.save("record why the overnight run ended")
        if self.pull:
            run("gh", "pr", "edit", self.pull, "--body", text, cwd=self.tree)


def clock(text):
    """Check a ``HH:MM`` option.

    Parameters
    ----------
    text : str
        Time of day.

    Returns
    -------
    str
        The same text.
    """
    datetime.strptime(text, "%H:%M")
    return text


def main(argv=None):
    """Run the night.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments.

    Returns
    -------
    int
        0 if it ended normally, 1 if a problem stopped it.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", required=True, help="Folder under experiments/.")
    parser.add_argument("--branch", required=True, help="Branch for all the work.")
    parser.add_argument(
        "--tickets", required=True, type=int, nargs="+", help="Issue numbers, in order."
    )
    parser.add_argument(
        "--until", type=clock, default="06:00", help="Start no ticket after this time."
    )
    parser.add_argument("--max-runs", type=int, default=10, help="Scored runs a night.")
    parser.add_argument(
        "--max-without-gain",
        type=int,
        default=3,
        help="Stop after this many scored runs in a row that keep no model.",
    )
    parser.add_argument(
        "--max-weekly-use",
        type=float,
        default=0.8,
        help="Start no ticket once this share of the weekly usage limit is used.",
    )
    parser.add_argument(
        "--max-session-hours",
        type=float,
        default=10,
        help="Stop a session after this long, including waits for a usage limit.",
    )
    parser.add_argument("--model", help="Claude model; default: your own setting.")
    parser.add_argument("--effort", help="Claude effort; default: your own setting.")
    parser.add_argument("--claude", default="claude", help="The claude command.")
    parser.add_argument("--check", action="store_true", help="Only check readiness.")
    args = parser.parse_args(argv)

    try:
        night = Night(args)
        problems = night.prepare()
    except Stop as stop:
        problems = [str(stop)]
    if problems:
        print("Not ready:\n" + "\n".join(f"- {text}" for text in problems))
        return 1
    order = ", ".join(f"{x.key} (#{x.number})" for x in night.tickets)
    say(f"Ready. Tickets: {order}. None starts after {night.cutoff:%a %H:%M}.")
    if args.check:
        return 0

    night.logs.mkdir(parents=True, exist_ok=True)
    with (night.data / "overnight" / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print("Not ready:\n- Another overnight run is already going.")
            return 1
        code = 1
        try:
            night.set_up()
            reason, code = night.go(), 0
        except Stop as stop:
            reason = f"Stopped by a problem. {stop}"
        except KeyboardInterrupt:
            reason = "Stopped from the keyboard."
        except Exception as exc:  # a bug here shouldn't lose the summary
            reason = f"The script itself failed: {type(exc).__name__}: {exc}"
        say(reason)
        try:
            night.finish(reason)
        except (Stop, OSError) as exc:
            say(f"The summary couldn't be published: {exc}")
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
