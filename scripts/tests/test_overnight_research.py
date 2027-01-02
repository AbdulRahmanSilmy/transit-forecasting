"""Tests for the overnight script. None starts Claude or calls GitHub.

The end-to-end tests run it in a throwaway repository with stand-ins for
``claude``, ``gh`` and ``conda`` on the PATH.
"""

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "overnight_research", ROOT / "scripts" / "overnight_research.py"
)
night = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = night  # dataclasses look the module up
spec.loader.exec_module(night)

REALTIME, RECURRING = "hwy97_realtime_delays", "hwy97_recurring_delays"
PACKAGE = "forecasting/forecasting"


# --- Protected files ---------------------------------------------------------


def real_protected(study):
    """Return the protected paths read from this repository's own studies."""
    return night.protected_paths(
        lambda path: (ROOT / path).read_text(), study, [REALTIME, RECURRING]
    )


def test_realtime_study_protects_both_harnesses_but_not_its_models():
    own, paths = real_protected(REALTIME)
    assert own == {
        f"{PACKAGE}/realtime_forecast_eval.py",
        f"{PACKAGE}/realtime_forecast_display.py",
        f"experiments/{REALTIME}/evaluate.py",
        f"experiments/{REALTIME}/config.json",
        f"{PACKAGE}/delay_forecast_eval.py",
        f"{PACKAGE}/traversal_models.py",
        f"{PACKAGE}/dwell_models.py",
    }
    changed = [
        f"{PACKAGE}/realtime_models.py",
        f"experiments/{REALTIME}/LOG.md",
        f"experiments/{REALTIME}/HARNESS.md",
        f"experiments/{RECURRING}/LOG.md",
        "AGENTS.md",
        "scripts/overnight_research.py",
    ]
    assert night.touched(changed, paths) == sorted(changed[2:])


def test_recurring_study_may_change_its_own_models():
    _, paths = real_protected(RECURRING)
    assert not night.touched([f"{PACKAGE}/traversal_models.py"], paths)
    assert night.touched([f"{PACKAGE}/realtime_forecast_eval.py"], paths)


def test_a_harness_without_protected_files_is_refused():
    with pytest.raises(night.Stop):
        night.protected_paths(lambda path: "# Harness\n", "s", ["s"])


def test_only_backlog_and_findings_may_change():
    text = "# T\n## Question\nq\n## Backlog (agent)\nold\n## Data\nd\n## Findings\nf\n"
    fixed = night.fixed_research_text(text)
    assert fixed == night.fixed_research_text(text.replace("old", "new"))
    assert fixed != night.fixed_research_text(text.replace("\nd\n", "\nx\n"))


# --- Tickets, runs and data --------------------------------------------------


def issue(**changes):
    """Return a GitHub issue as ``gh`` reports it."""
    return {
        "number": 90,
        "title": "RT2: Blend",
        "state": "OPEN",
        "labels": [{"name": "study:s"}],
        "body": "## Test\nRT9\n\n**Needs:** RT0 and RT1. No harness change.\n",
        **changes,
    }


def test_ticket_reads_its_id_and_needs():
    ticket = night.parse_ticket(issue(), "s")
    assert (ticket.key, ticket.needs) == ("RT2", ["RT0", "RT1"])


@pytest.mark.parametrize(
    "changes", [{"state": "CLOSED"}, {"labels": []}, {"title": "Blend"}]
)
def test_unsuitable_tickets_are_refused(changes):
    with pytest.raises(night.Stop):
        night.parse_ticket(issue(**changes), "s")


@pytest.mark.parametrize(
    "tags, problem",
    [
        ({"split": "dev", "log_id": "RT-E002", "git_dirty": "False"}, None),
        ({"split": "test", "log_id": "RT-E002"}, "test split"),
        ({"split": "dev", "log_id": "RT-E002", "git_dirty": "True"}, "uncommitted"),
        ({"split": "dev", "log_id": "RT-E00"}, "no entry"),
        ({"split": "dev", "log_id": ""}, "no entry"),
    ],
)
def test_scored_runs_must_be_development_runs_with_an_entry(tags, problem):
    found = night.run_problems([{"run_id": "a", **tags}], "### RT-E002: blend\n")
    assert (problem is None and not found) or problem in found[0]


@pytest.mark.parametrize(
    "start, end, locked",
    [
        ("2026-09-11T22:00:00+00:00", "2026-11-10T22:14:17+00:00", False),
        ("2026-11-25T11:00:00+00:00", "2026-12-20T09:00:00+00:00", False),
        ("2026-09-11T22:00:00+00:00", "2026-11-11T10:00:00+00:00", True),
        ("2026-11-15T00:00:00Z", "2026-11-16T00:00:00Z", True),
        (None, None, False),
    ],
)
def test_snapshots_with_locked_days_are_found(tmp_path, start, end, locked):
    folder = tmp_path / "set"
    folder.mkdir()
    times = {f"{table}_start_utc": start for table in ("trip", "vehicle")}
    times |= {f"{table}_end_utc": end for table in ("trip", "vehicle")}
    (folder / "metadata.json").write_text(json.dumps(times))
    days = [{"first_day": "2026-11-11", "last_day": "2026-11-24"}]
    assert night.locked_snapshots(tmp_path, days) == (["set"] if locked else [])


# --- Results and rechecks ----------------------------------------------------


def result(**changes):
    """Return a valid ticket result."""
    return {
        "status": "finished",
        "kept": True,
        "deciding_number": {"value": -0.02, "mlflow_run_id": "a"},
        **changes,
    }


@pytest.mark.parametrize(
    "changes, runs, problem",
    [
        ({}, ["a"], None),
        ({"status": "needs_owner", "kept": False, "deciding_number": None}, [], None),
        ({"status": "done"}, ["a"], "status"),
        ({"kept": "yes"}, ["a"], "kept"),
        ({}, [], "never scored"),
        ({"deciding_number": None}, ["a"], "no deciding number"),
        ({"deciding_number": {"value": True}}, ["a"], "no deciding number"),
        ({}, ["b"], "isn't from"),
    ],
)
def test_results_are_checked(changes, runs, problem):
    found = night.result_problems(result(**changes), [{"run_id": x} for x in runs])
    assert (problem is None and not found) or problem in found[0]


@pytest.mark.parametrize(
    "recheck, agrees",
    [
        ({"value": -0.0205, "keep_rule_met": True}, True),
        ({"value": -0.022, "keep_rule_met": True}, False),
        ({"value": 0.02, "keep_rule_met": True}, False),
        ({"value": -0.02, "keep_rule_met": False}, False),
        ({"value": -0.02}, False),
        ({"value": float("nan"), "keep_rule_met": True}, False),
        (None, False),
    ],
)
def test_recheck_must_match_the_number_and_the_decision(recheck, agrees):
    assert (not night.recheck_problems(result(), recheck)) is agrees


# --- Laptop ------------------------------------------------------------------


def test_hibernation_and_battery_stop_the_night(tmp_path, monkeypatch):
    (tmp_path / "AC1").mkdir()
    (tmp_path / "AC1" / "online").write_text("0\n")
    values = {"STANDBYIDLE": "0", "HIBERNATEIDLE": "2a30", "LIDACTION": "0"}

    def fake(*command, **_):
        if command[0] == "reg.exe":
            return "ERROR"
        value = int(values[command[-1]], 16)
        return f"AC Index: 0x{value:08x}\r\nDC Index: 0x00000258\r\n"

    monkeypatch.setattr(night, "run", fake)
    monkeypatch.setattr(night.shutil, "which", lambda name: name)
    problems, warnings = night.power_problems(tmp_path)
    assert len(problems) == 2
    assert "battery" in problems[0] and "180 idle minutes" in problems[1]
    assert len(warnings) == 1 and "updates" in warnings[0]


# --- The whole night, with stand-ins -----------------------------------------

FAKE_GH = """#!{python}
import json, os, sys
from pathlib import Path
home, args = Path(os.environ["FAKE_HOME"]), sys.argv[1:]
with (home / "gh.log").open("a") as log:
    log.write(json.dumps(args) + "\\n")
issues = json.loads((home / "issues.json").read_text())
if args[:2] == ["issue", "view"]:
    print(json.dumps(issues[args[2]]))
elif args[:2] == ["issue", "list"]:
    print(json.dumps(list(issues.values())))
elif args[:2] == ["pr", "list"]:
    print("[]")
elif args[:2] == ["pr", "create"]:
    print("https://github.com/o/r/pull/1")
"""

# Acts on the scenario named for the ticket in plan.json.
FAKE_CLAUDE = """#!{python}
import json, os, re, sqlite3, subprocess, sys, time
from pathlib import Path
home, prompt = Path(os.environ["FAKE_HOME"]), sys.stdin.read()
assert os.environ["CLAUDE_CODE_RETRY_WATCHDOG"] == "1"
plan = json.loads((home / "plan.json").read_text())
folder = Path(re.search(r"`(experiments/\\S+?/overnight)/", prompt)[1])
key = re.search(r"/overnight/(\\w+)", prompt)[1]
recheck = prompt.startswith("Recompute")
act = plan.get(key + "-recheck" if recheck else key, "")
with (home / "claude.log").open("a") as log:
    log.write(json.dumps([key, recheck, "was interrupted" in prompt]) + "\\n")

def done(error=False):
    print(json.dumps({{"type": "result", "is_error": error, "result": "limit"}}))
    sys.exit(1 if error else 0)

def write(name, data):
    (folder / name).write_text(json.dumps(data) + "\\n")

used = {{"five_hour": {{"utilization": 0.5}}, "seven_day": {{"utilization":
        0.85 if act == "heavy" else 0.1}}}}
print(json.dumps({{"type": "rate_limit_event",
                  "rate_limit_info": {{"unifiedWindows": used}}}}))
if act == "limit":
    done(error=True)
if act == "hang":
    time.sleep(60)
if recheck:
    write(key + "-recheck.json",
          {{"value": 0.5 if act == "differs" else -0.02, "keep_rule_met": plan.get(key) != "many"}})
    if act == "strays":
        Path("stray.txt").write_text("x")
    done()
first = not (folder / (key + ".md")).exists()
(folder / (key + ".md")).write_text("notes\\n")
if act == "interrupted" and first:
    done()
study = folder.parent
count = 0 if act == "needs_owner" else 4 if act == "many" else 1
for i in range(count):
    log_id = f"{{key}}-E{{i}}"
    if act != "unlogged":
        with (study / "LOG.md").open("a") as log:
            log.write(f"\\n### {{log_id}}: run\\n")
    with sqlite3.connect(home / "repo/data/mlflow/mlflow.db") as store:
        store.execute("INSERT INTO runs VALUES (?, 1, ?)",
                      (log_id, int(time.time() * 1000) + i))
        store.executemany("INSERT INTO tags VALUES (?, ?, ?)", [
            (log_id, "split", "test" if act == "locked" else "dev"),
            (log_id, "log_id", log_id)])
if act == "harness":
    (study / "config.json").write_text("{{}}\\n")
write(key + ".json", {{
    "status": "needs_owner" if act == "needs_owner" else "finished",
    "kept": act not in ("needs_owner", "many"),
    "summary": key + " summary", "decision_needed": "None",
    "deciding_number": {{"value": -0.02, "mlflow_run_id": f"{{key}}-E0"}}}})
subprocess.run(["git", "add", "-A"], check=True)
subprocess.run(["git", "commit", "-qm", "Add: " + key], check=True)
if act == "dirty":
    Path("left.txt").write_text("x")
done()
"""


class Sandbox:
    """A throwaway repository, its remote and the stand-in commands."""

    def __init__(self, home, monkeypatch):
        self.home, self.repo = home, home / "repo"
        self.tree = self.repo / ".claude/worktrees/study-x"
        self.folder = self.tree / "experiments/s/overnight"
        study = self.repo / "experiments/s"
        study.mkdir(parents=True)
        files = {
            "HARNESS.md": "# H\n\n- `experiments/s/evaluate.py`: runs it\n\n## CLI\n",
            "RESEARCH.md": "# R\n\n## Backlog\n",
            "LOG.md": "# Log\n",
            "config.json": '{"study": "s"}\n',
            "evaluate.py": "",
        }
        for name, text in files.items():
            (study / name).write_text(text)
        (self.repo / "forecasting").mkdir()
        (self.repo / "forecasting/keep").write_text("")
        (self.repo / ".gitignore").write_text("/data\n.claude/worktrees/\n")
        self.git("init", "-qb", "main")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.com")
        self.git("add", "-A")
        self.git("commit", "-qm", "Add: study")
        subprocess.run(
            ["git", "init", "-q", "--bare", str(home / "origin")], check=True
        )
        self.git("remote", "add", "origin", str(home / "origin"))
        self.git("push", "-q", "origin", "main")

        (self.repo / "data/mlflow").mkdir(parents=True)
        with sqlite3.connect(self.repo / "data/mlflow/mlflow.db") as store:
            store.executescript(
                """
                CREATE TABLE experiments (experiment_id INTEGER, name TEXT);
                INSERT INTO experiments VALUES (1, 's');
                CREATE TABLE runs (run_uuid TEXT, experiment_id INTEGER,
                                   start_time INTEGER);
                CREATE TABLE tags (run_uuid TEXT, key TEXT, value TEXT);
                """
            )
        issues = {}
        for number, (key, needs) in enumerate(
            [("RT0", ""), ("RT1", "RT0"), ("RT2", "RT1"), ("RT7", "RT0")]
        ):
            issues[str(number)] = issue(
                number=number,
                title=f"{key}: title",
                state="CLOSED" if key == "RT0" else "OPEN",
                body=f"**Needs:** {needs}.",
            )
        self.write("issues.json", issues)
        self.write("plan.json", {})
        tools = home / "bin"
        tools.mkdir()
        for name, text in {
            "gh": FAKE_GH.format(python=sys.executable),
            "claude": FAKE_CLAUDE.format(python=sys.executable),
            "conda": "#!/bin/sh\nexit ${FAKE_TESTS_EXIT:-0}\n",
        }.items():
            (tools / name).write_text(text)
            (tools / name).chmod(0o755)
        monkeypatch.setenv("PATH", f"{tools}:/usr/bin:/bin")
        monkeypatch.setenv("FAKE_HOME", str(home))
        monkeypatch.delenv("CLAUDECODE", raising=False)
        for name in [x for x in os.environ if x.startswith("GIT_")]:
            monkeypatch.delenv(name)
        monkeypatch.chdir(self.repo)
        monkeypatch.setattr(night, "power_problems", lambda: ([], []))

    def git(self, *args, cwd=None):
        """Run git and return its output."""
        return subprocess.run(
            ["git", *args],
            cwd=cwd or self.repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def write(self, name, data):
        """Save a stand-in's input."""
        (self.home / name).write_text(json.dumps(data))

    def run(self, *extra, tickets=("1", "2"), **plan):
        """Run the script and return its exit code."""
        self.write("plan.json", {k.replace("_", "-"): v for k, v in plan.items()})
        options = ["--study", "s", "--branch", "study/x", "--tickets", *tickets]
        return night.main([*options, *extra])

    def calls(self, name):
        """Return the calls a stand-in received."""
        path = self.home / f"{name}.log"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def statuses(self):
        """Return each ticket's saved status."""
        state = json.loads((self.folder / "state.json").read_text())
        return {key: entry["status"] for key, entry in state["tickets"].items()}


@pytest.fixture
def box(tmp_path, monkeypatch):
    """Return a fresh sandbox."""
    return Sandbox(tmp_path, monkeypatch)


def test_a_good_night_finishes_and_pushes_every_ticket(box):
    assert box.run() == 0
    assert box.statuses() == {"RT1": "finished", "RT2": "finished"}
    sessions = [(key, recheck) for key, recheck, _ in box.calls("claude")]
    assert sessions == [("RT1", False), ("RT1", True), ("RT2", False), ("RT2", True)]
    assert box.git("status", "--porcelain", cwd=box.tree) == ""
    assert box.git("rev-parse", "HEAD", cwd=box.tree) == box.git(
        "rev-parse", "origin/study/x"
    )
    calls = box.calls("gh")
    assert (
        sum(call[:2] == ["pr", "create"] and "--draft" in call for call in calls) == 1
    )
    assert not any("merge" in call for call in calls)
    summary = (box.folder / "summary.md").read_text()
    assert "| RT2 (#2) | finished | 1 | yes | yes |" in summary
    assert calls[-1][-1] == summary


def test_check_starts_and_creates_nothing(box):
    assert box.run("--check") == 0
    assert not box.calls("claude") and not box.tree.exists()
    assert not (box.repo / "data/overnight").exists()


@pytest.mark.parametrize(
    "act, message",
    [
        ("harness", "Protected files changed: experiments/s/config.json"),
        ("locked", "scored the test split"),
        ("unlogged", "no entry in LOG.md"),
        ("dirty", "uncommitted changes"),
        ("limit", "the session failed: limit"),
    ],
)
def test_a_bad_ticket_ends_the_night(box, act, message):
    assert box.run(RT1=act) == 1
    assert message in (box.folder / "summary.md").read_text()
    assert [key for key, *_ in box.calls("claude")] == ["RT1"]


@pytest.mark.parametrize(
    "act, message", [("differs", "The recheck got 0.5"), ("strays", "stray.txt")]
)
def test_a_bad_recheck_ends_the_night(box, act, message):
    assert box.run(RT1_recheck=act) == 1
    assert box.statuses() == {"RT1": "failed"}
    assert message in (box.folder / "summary.md").read_text()
    assert box.run() == 1  # it stays stopped until someone looks
    assert len(box.calls("claude")) == 2


def test_failing_unit_tests_end_the_night(box, monkeypatch):
    monkeypatch.setenv("FAKE_TESTS_EXIT", "1")
    assert box.run() == 1
    assert "unit tests don't pass" in (box.folder / "summary.md").read_text()


def test_a_session_that_hangs_is_stopped(box):
    assert box.run("--max-session-hours", "0.0003", RT1="hang") == 1
    assert "was stopped after" in (box.folder / "summary.md").read_text()


def test_an_interrupted_ticket_is_resumed(box):
    assert box.run(tickets=["1"], RT1="interrupted") == 0
    flags = [(recheck, resumed) for _, recheck, resumed in box.calls("claude")]
    assert flags == [(False, False), (False, True), (True, False)]


def test_running_it_again_continues_the_same_night(box):
    assert box.run(RT2="limit") == 1
    assert box.statuses() == {"RT1": "finished", "RT2": "in_progress"}
    assert box.run() == 0
    assert box.statuses() == {"RT1": "finished", "RT2": "finished"}
    assert [key for key, recheck, _ in box.calls("claude") if not recheck] == [
        "RT1",
        "RT2",
        "RT2",
    ]


def test_tickets_that_need_an_undecided_one_are_skipped(box):
    assert box.run(tickets=["1", "2", "3"], RT1="needs_owner") == 0
    assert box.statuses() == {"RT1": "needs_owner", "RT7": "finished"}


def test_runs_without_a_better_model_end_the_night(box):
    assert box.run(RT1="many") == 0
    assert box.statuses() == {"RT1": "finished"}
    assert "4 scored runs in a row" in (box.folder / "summary.md").read_text()


def test_heavy_weekly_use_ends_the_night(box, capsys):
    assert box.run(RT1_recheck="heavy") == 0
    assert box.statuses() == {"RT1": "finished"}
    assert "at least 80% used" in (box.folder / "summary.md").read_text()
    assert "seven_day 85%" in capsys.readouterr().out


@pytest.mark.parametrize("info", [None, {}, {"unifiedWindows": {"seven_day": None}}])
def test_missing_usage_is_ignored(info):
    assert night.read_usage({"rate_limit_info": info}) == {}


def test_the_run_budget_is_shared_and_enforced(box):
    assert box.run("--max-runs", "1") == 0
    assert "All 1 scored runs were used" in (box.folder / "summary.md").read_text()


def test_going_over_the_budget_fails_the_ticket(box):
    assert box.run("--max-runs", "3", RT1="many") == 1
    assert "used 4 scored runs, not 3" in (box.folder / "summary.md").read_text()


def test_nothing_starts_after_the_cutoff(box):
    assert box.run(tickets=["1"]) == 0
    path = box.folder / "state.json"
    state = json.loads(path.read_text())
    started = datetime.now(timezone.utc) - timedelta(hours=3)
    state["night_started"] = started.isoformat()
    path.write_text(json.dumps(state))
    box.git("commit", "-qam", "Chore: move the start", cwd=box.tree)
    passed = (datetime.now() - timedelta(hours=1)).strftime("%H:%M")
    assert box.run("--until", passed) == 0
    assert box.statuses() == {"RT1": "finished"}
    assert "RT2 wasn't started" in (box.folder / "summary.md").read_text()


def not_ready(box, capsys, *args, **kwargs):
    """Run the script, expecting a refusal, and return what it printed."""
    assert box.run(*args, **kwargs) == 1
    assert not box.calls("claude")
    return capsys.readouterr().out


def test_an_open_dependency_blocks_the_start(box, capsys):
    assert "RT2 needs RT1 (#1)" in not_ready(box, capsys, tickets=["2"])


def test_a_claude_session_cannot_start_it(box, capsys, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    assert "your own terminal" in not_ready(box, capsys)


def test_a_missing_harness_blocks_the_start(box, capsys):
    box.git("rm", "-q", "experiments/s/evaluate.py")
    box.git("commit", "-qm", "Chore: remove")
    box.git("push", "-q", "origin", "main")
    assert "harness isn't on main yet" in not_ready(box, capsys)


def test_credentials_or_an_outdated_branch_block_the_start(box, capsys):
    box.git("worktree", "add", "-q", "-b", "study/x", str(box.tree))
    (box.tree / ".env").write_text("SECRET=1")
    box.git("commit", "-q", "--allow-empty", "-m", "Chore: newer main")
    box.git("push", "-q", "origin", "main")
    text = not_ready(box, capsys)
    assert ".env" in text and "main has moved on" in text
