#!/usr/bin/env python3
"""Ask the owner before two actions that need their decision.

Claude Code runs this script as a PreToolUse hook on every Bash command:

Locked test
    Asks before a study's ``evaluate.py`` runs with the test split or the
    approval flag, and before inline code that passes ``approved=True``.
Merging
    Asks before a pull request is merged, unless every changed file is one an
    agent may merge itself (AGENTS.md, "Merging Pull Requests"): an edit to an
    existing Markdown file under ``docs/`` or to a package or root README, or
    a new unit test file.
    It also asks when the merge would bypass the required checks (``--admin``)
    and when the file list can't be read.

"Ask" shows the owner a permission prompt; it doesn't refuse the command. The
hook is set to ``"onFailure": "block"`` in ``.claude/settings.json``, so a
crash or timeout blocks the command instead of letting it through.

It recognises commands by their text, so it guards against mistakes, not
against code that goes out of its way. It can't tell whether a change to an
allowed file is only wording: that part of the rule stays with the agent.
"""

import json
import re
import shlex
import subprocess
import sys

GH_TIMEOUT_S = 10

# evaluate.py as the script being run, up to the end of that command.
EVALUATE_RUN = re.compile(
    r"\bpython[\d.]*\s[^\n;|&]*?\bevaluate(?:\.py)?\b(?P<args>[^\n;|&]*)"
)
# argparse accepts any unambiguous prefix (--sp test, --i-have).
TEST_FLAGS = re.compile(r"""--s[plit]*(?:=|\s+)["']?test\b|--i[\w-]*""")
APPROVED_IN_CODE = re.compile(r"\bapproved\s*=\s*True\b")

GH_MERGE = re.compile(r"\bgh\s+(?:-\S+\s+\S+\s+)*pr\s+merge\b(?P<args>[^\n;|&]*)")
API_MERGE = re.compile(r"\bpulls/[^/\s]+/merge\b|\bmergePullRequest\b")
FLAGS_WITH_VALUE = {
    "-A",
    "--author-email",
    "-b",
    "--body",
    "-F",
    "--body-file",
    "--match-head-commit",
    "-t",
    "--subject",
}

AGENT_DOC = re.compile(r"(?:(?:forecasting|data_ingestion)/)?README\.md|docs/.+\.md")
AGENT_INSTRUCTIONS = {"docs/agent-research-loop.md"}
UNIT_TEST = re.compile(r"(?:forecasting|data_ingestion)/tests/unit/test_[^/]+\.py")


def locked_test_reason(command):
    """Explain why a command may touch the locked test, if it may.

    Parameters
    ----------
    command : str
        Bash command.

    Returns
    -------
    str or None
        Reason to show the owner, or None if the command is unrelated.
    """
    joined = command.replace("\\\n", " ")
    runs_test = any(
        TEST_FLAGS.search(match["args"]) for match in EVALUATE_RUN.finditer(joined)
    )
    if runs_test or APPROVED_IN_CODE.search(joined):
        return (
            "This may score a study's LOCKED TEST. Looking at it can't be undone. "
            "Allow it only if you decided to use the locked test now."
        )
    return None


def needs_owner(changed_file):
    """Decide whether one changed file makes a pull request the owner's.

    Parameters
    ----------
    changed_file : dict
        Entry of GitHub's pull request file list (``filename``, ``status``).

    Returns
    -------
    bool
        True unless an agent may merge a change to this file.
    """
    name = changed_file["filename"]
    status = changed_file["status"]
    if UNIT_TEST.fullmatch(name):
        return status != "added"
    if AGENT_DOC.fullmatch(name) and name not in AGENT_INSTRUCTIONS:
        return status != "modified"  # a new document is never just wording
    return True


def parse_merge_args(text):
    """Read the pull request and options from ``gh pr merge`` arguments.

    Parameters
    ----------
    text : str
        Text after ``gh pr merge``.

    Returns
    -------
    tuple of (str or None, str or None, bool)
        Pull request selector, repository and whether ``--admin`` is given.
    """
    tokens = shlex.split(text, comments=True)
    selector = repo = None
    admin = False
    position = 0
    while position < len(tokens):
        token = tokens[position]
        position += 1
        if token in {"-R", "--repo"}:
            repo = tokens[position]
            position += 1
        elif token.startswith("--repo="):
            repo = token.split("=", 1)[1]
        elif token in FLAGS_WITH_VALUE:
            position += 1
        elif token.startswith("--admin"):
            admin = True
        elif not token.startswith("-") and selector is None:
            selector = token
    return selector, repo, admin


def gh(cwd, *args):
    """Run a read-only GitHub CLI command.

    Parameters
    ----------
    cwd : str or None
        Directory to run in.
    *args : str
        Arguments for ``gh``.

    Returns
    -------
    str
        Standard output.
    """
    result = subprocess.run(
        ["gh", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=GH_TIMEOUT_S,
        check=True,
    )
    return result.stdout


def changed_files(selector, repo, cwd):
    """List the files a pull request changes.

    Parameters
    ----------
    selector : str or None
        Number, URL or branch; None means the current branch's pull request.
    repo : str or None
        Repository given with ``--repo``.
    cwd : str or None
        Directory the command runs in.

    Returns
    -------
    tuple of (int, list of dict)
        Pull request number and its files, each with ``filename`` and ``status``.
    """
    view = ["pr", "view"]
    if selector:
        view.append(selector)
    if repo:
        view += ["--repo", repo]
    pull = json.loads(gh(cwd, *view, "--json", "number,url,changedFiles"))
    owner_repo = re.match(r"https://[^/]+/([^/]+/[^/]+)/pull/", pull["url"])[1]
    lines = gh(
        cwd,
        "api",
        "--paginate",
        f"repos/{owner_repo}/pulls/{pull['number']}/files?per_page=100",
        "--jq",
        ".[] | {filename, status} | tojson",
    ).splitlines()
    files = [json.loads(line) for line in lines if line]
    if not files or len(files) != pull["changedFiles"]:
        raise ValueError("incomplete file list")
    return pull["number"], files


def merge_reason(command, cwd=None):
    """Explain why a merge needs the owner, if the command is one that does.

    Parameters
    ----------
    command : str
        Bash command.
    cwd : str or None, optional
        Directory the command runs in.

    Returns
    -------
    str or None
        Reason to show the owner, or None if nothing needs them.
    """
    joined = command.replace("\\\n", " ")
    if API_MERGE.search(joined):
        return "This merges a pull request through GitHub's API, so its files weren't checked."
    merges = list(GH_MERGE.finditer(joined))
    if len(merges) > 1:
        return "This merges more than one pull request, so their files weren't checked."
    if not merges:
        return None
    try:
        selector, repo, admin = parse_merge_args(merges[0]["args"])
        if admin:
            return "This merge uses --admin, which bypasses the required test checks."
        number, files = changed_files(selector, repo, cwd)
        owned = [item["filename"] for item in files if needs_owner(item)]
    except Exception as exc:  # unreadable means unchecked, so the owner decides
        return (
            "This merges a pull request whose files couldn't be checked "
            f"({type(exc).__name__})."
        )
    if not owned:
        return None
    shown = ", ".join(owned[:5])
    more = f" and {len(owned) - 5} more" if len(owned) > 5 else ""
    return f"PR #{number} changes files you review yourself: {shown}{more}. Merge it?"


def decide(data):
    """Build the hook's answer for one tool call.

    Parameters
    ----------
    data : dict
        PreToolUse hook input.

    Returns
    -------
    dict or None
        Hook output asking the owner, or None to stay out of the way.
    """
    command = (data.get("tool_input") or {}).get("command") or ""
    reasons = [
        reason
        for reason in (
            locked_test_reason(command),
            merge_reason(command, data.get("cwd")),
        )
        if reason
    ]
    if not reasons:
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": " ".join(reasons),
        }
    }


if __name__ == "__main__":
    answer = decide(json.load(sys.stdin))
    if answer:
        print(json.dumps(answer))
