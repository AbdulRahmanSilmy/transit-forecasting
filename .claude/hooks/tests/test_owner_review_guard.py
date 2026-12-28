"""Tests for the owner-review hook. No test calls GitHub or the harness."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[1]
SCRIPT = HOOKS / "owner_review_guard.py"
spec = importlib.util.spec_from_file_location("owner_review_guard", SCRIPT)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

EVALUATE = "experiments/hwy97_recurring_delays/evaluate.py"


def fake_gh(files, changed=None):
    """Return a stand-in for ``guard.gh`` serving one pull request."""

    def run(cwd, *args):
        if args[0] == "pr":
            return json.dumps(
                {
                    "number": 7,
                    "url": "https://github.com/o/r/pull/7",
                    "changedFiles": len(files) if changed is None else changed,
                }
            )
        return "\n".join(
            json.dumps({"filename": name, "status": status}) for name, status in files
        )

    return run


@pytest.mark.parametrize(
    "command",
    [
        f"conda run -n transit_env python {EVALUATE} --model b3 --split test",
        f"python {EVALUATE} --split=test --i-have-owner-approval",
        f"python {EVALUATE} --split 'test'",
        f"python3.11 -u {EVALUATE} --sp test",
        f"python {EVALUATE} --i-have",
        f"cd x && python {EVALUATE} --model b3 \\\n  --split test",
        "python -m experiments.study.evaluate --split test",
        "python - <<'E'\nrun_study(c, t, split='test', approved=True)\nE",
    ],
)
def test_locked_test_runs_ask(command):
    assert "LOCKED TEST" in guard.locked_test_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        f"conda run -n transit_env python {EVALUATE} --model b3 --split dev",
        f"python {EVALUATE} --model b3 --hypothesis H1 --log-id E022",
        f"grep -n 'i-have-owner-approval' {EVALUATE}",
        f"python {EVALUATE} --split dev && python -m pytest tests/unit",
        "cd forecasting && python -m pytest tests/unit -q",
        "",
    ],
)
def test_other_commands_do_not_ask_about_the_locked_test(command):
    assert guard.locked_test_reason(command) is None


@pytest.mark.parametrize(
    "name, status, expected",
    [
        ("README.md", "modified", False),
        ("forecasting/README.md", "modified", False),
        ("docs/operations.md", "modified", False),
        ("docs/new.md", "added", True),
        ("docs/operations.md", "removed", True),
        ("docs/agent-research-loop.md", "modified", True),
        ("docs/images/map.png", "modified", True),
        ("forecasting/tests/unit/test_new.py", "added", False),
        ("forecasting/tests/unit/test_old.py", "modified", True),
        ("forecasting/tests/unit/conftest.py", "added", True),
        ("forecasting/forecasting/delay_forecast_eval.py", "modified", True),
        ("experiments/hwy97_recurring_delays/LOG.md", "modified", True),
        ("experiments/hwy97_recurring_delays/README.md", "added", True),
        ("AGENTS.md", "modified", True),
        (".github/skills/research-loop/SKILL.md", "modified", True),
        (".claude/hooks/owner_review_guard.py", "modified", True),
        ("docs/../AGENTS.md.py", "added", True),
    ],
)
def test_needs_owner_follows_the_merge_rule(name, status, expected):
    assert guard.needs_owner({"filename": name, "status": status}) is expected


@pytest.mark.parametrize(
    "text, expected",
    [
        (" 75 --merge", ("75", None, False)),
        (" --merge", (None, None, False)),
        (" --match-head-commit abc 75", ("75", None, False)),
        (" -R o/r 75 --admin", ("75", "o/r", True)),
        (" --repo=o/r -b 'two words' my-branch", ("my-branch", "o/r", False)),
    ],
)
def test_merge_arguments_are_read(text, expected):
    assert guard.parse_merge_args(text) == expected


def test_merge_of_agent_files_does_not_ask(monkeypatch):
    files = [
        ("docs/operations.md", "modified"),
        ("data_ingestion/tests/unit/test_new.py", "added"),
    ]
    monkeypatch.setattr(guard, "gh", fake_gh(files))
    assert guard.merge_reason("gh pr merge 7 --merge") is None


def test_one_owner_file_makes_the_merge_ask_and_is_named(monkeypatch):
    files = [
        ("docs/operations.md", "modified"),
        ("experiments/s/LOG.md", "modified"),
    ]
    monkeypatch.setattr(guard, "gh", fake_gh(files))
    reason = guard.merge_reason("git status; gh pr merge 7 --merge; git fetch")
    assert "PR #7" in reason and "experiments/s/LOG.md" in reason
    assert "docs/operations.md" not in reason


def test_long_file_lists_are_shortened(monkeypatch):
    monkeypatch.setattr(guard, "gh", fake_gh([(f"f{i}.py", "added") for i in range(8)]))
    assert "f4.py and 3 more" in guard.merge_reason("gh pr merge 7")


def test_admin_api_and_multiple_merges_ask_without_reading_files(monkeypatch):
    monkeypatch.setattr(guard, "gh", None)
    assert "--admin" in guard.merge_reason("gh pr merge 7 --merge --admin")
    assert "API" in guard.merge_reason("gh api -X PUT repos/o/r/pulls/7/merge")
    assert "more than one" in guard.merge_reason("gh pr merge 7\ngh pr merge 8")


def test_unreadable_or_incomplete_file_list_asks(monkeypatch):
    def broken(cwd, *args):
        raise subprocess.TimeoutExpired("gh", 1)

    monkeypatch.setattr(guard, "gh", broken)
    assert "couldn't be checked" in guard.merge_reason("gh pr merge $n --merge")
    monkeypatch.setattr(guard, "gh", fake_gh([("README.md", "modified")], changed=2))
    assert "couldn't be checked" in guard.merge_reason("gh pr merge 7")


@pytest.mark.parametrize(
    "command",
    ["gh pr view 7 --json mergeable", "gh pr checks 7 --watch", "git merge main"],
)
def test_commands_that_do_not_merge_a_pull_request_are_ignored(command):
    assert guard.merge_reason(command) is None


def run_script(text):
    """Run the hook as Claude Code does, with ``text`` on standard input."""
    return subprocess.run(
        [sys.executable, str(SCRIPT)], input=text, capture_output=True, text=True
    )


def test_script_prints_an_ask_decision_or_nothing():
    command = f"python {EVALUATE} --split test"
    asked = run_script(json.dumps({"tool_input": {"command": command}}))
    output = json.loads(asked.stdout)["hookSpecificOutput"]
    assert asked.returncode == 0
    assert output["hookEventName"] == "PreToolUse"
    assert output["permissionDecision"] == "ask"
    quiet = run_script(json.dumps({"tool_input": {"command": "ls"}}))
    assert (quiet.returncode, quiet.stdout) == (0, "")


def test_script_fails_on_bad_input_so_the_command_is_blocked():
    assert run_script("not json").returncode not in (0, 2)


def test_settings_run_the_guard_on_bash_and_block_on_failure():
    settings = json.loads((HOOKS.parent / "settings.json").read_text())
    entries = [
        (group["matcher"], hook)
        for group in settings["hooks"]["PreToolUse"]
        for hook in group["hooks"]
        if "owner_review_guard.py" in hook["command"]
    ]
    [(matcher, hook)] = entries
    assert matcher == "Bash"
    assert hook["onFailure"] == "block"
    assert hook["timeout"] > 2 * guard.GH_TIMEOUT_S
