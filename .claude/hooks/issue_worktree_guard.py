#!/usr/bin/env python3
"""Keep GitHub-issue work out of the main checkout.

Claude Code runs this script as a hook in three roles, chosen by the first
argument:

``prompt`` (UserPromptSubmit)
    If the prompt names a GitHub issue (``#42``, ``issue 42``, an
    ``.../issues/42`` URL), mark the session as an issue task and tell Claude
    to work in a worktree and open the PR into ``main``. A prompt containing
    "no worktree" clears the mark.
``gh`` (PostToolUse, Bash)
    If Claude runs ``gh issue view|develop|edit|comment``, mark the session
    the same way: picking up a ticket by itself counts as taking on the issue.
``guard`` (PreToolUse, Edit|Write|NotebookEdit|Bash)
    In a marked session, refuse file edits to tracked files in the main
    checkout, and ``git commit`` run from it. Linked worktrees, gitignored
    files and paths outside the repository are left alone.

The mark lives in ``$XDG_STATE_HOME/claude-issue-worktree/<session_id>`` and
lasts for the session. Any failure here exits 0 so a broken hook never blocks
work.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

STATE_DIR = (
    Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    / "claude-issue-worktree"
)

ISSUE_REF = re.compile(
    r"github\.com/[\w.-]+/[\w.-]+/issues/\d+"
    r"|(?<![\w&/])#\d+\b"
    r"|\b(?:issue|ticket)s?\s*#?\d+\b",
    re.IGNORECASE,
)
OPT_OUT = re.compile(r"\bno[- ]worktree\b", re.IGNORECASE)
GH_ISSUE_CMD = re.compile(r"\bgh\s+issue\s+(?:view|develop|edit|comment)\b")
GIT_COMMIT = re.compile(r"\bgit\s+(?:-C\s+\S+\s+)?commit\b")

CONTEXT = (
    "This session is working on a GitHub issue, so the work belongs in a git "
    "worktree, not the main checkout. Before editing, call EnterWorktree "
    "(name it after the issue, e.g. issue-42-short-slug; it branches from "
    "origin/main and copies the .env files in .worktreeinclude), or run "
    "`git fetch origin && git worktree add .claude/worktrees/<name> -b <name> "
    "origin/main` and copy the .env files yourself. For an existing PR, check "
    "out its branch in the worktree instead. When the work is done, open the "
    "pull request into main unless the user named another base branch. "
    "Edits to tracked files in the main checkout are blocked for the rest of "
    "this session; if this is not an issue task, ask the user to say "
    "'no worktree' to lift the block."
)


def marker(session_id):
    """Return the path of the session's issue-task marker.

    Parameters
    ----------
    session_id : str
        Claude Code session id from the hook input.

    Returns
    -------
    pathlib.Path
        Marker file path; the session is an issue task if it exists.
    """
    safe = re.sub(r"[^\w.-]", "_", session_id or "unknown")
    return STATE_DIR / safe


def mark(session_id):
    """Mark the session as an issue task.

    Parameters
    ----------
    session_id : str
        Claude Code session id.

    Returns
    -------
    bool
        True if the mark is new, False if the session was already marked.
    """
    path = marker(session_id)
    if path.exists():
        return False
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path.touch()
    return True


def git(cwd, *args):
    """Run a git command and return its stdout lines, or None on failure.

    Parameters
    ----------
    cwd : str or pathlib.Path
        Directory to run git in.
    *args : str
        Arguments passed to git.

    Returns
    -------
    list of str or None
        Output lines, or None if git failed or the directory is not a repo.
    """
    result = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if result.returncode != 0:
        return None
    return result.stdout.splitlines()


def repo_info(directory):
    """Locate the working tree and shared git dir that contain a directory.

    Parameters
    ----------
    directory : pathlib.Path
        An existing directory.

    Returns
    -------
    tuple of (pathlib.Path, pathlib.Path) or None
        ``(toplevel, common_dir)``, or None outside a git repository.
    """
    lines = git(
        directory,
        "rev-parse",
        "--path-format=absolute",
        "--show-toplevel",
        "--git-common-dir",
    )
    if not lines or len(lines) < 2:
        return None
    return Path(lines[0]).resolve(), Path(lines[1]).resolve()


def project_common_dir(data):
    """Return the shared git dir of the project this session belongs to.

    Parameters
    ----------
    data : dict
        Hook input.

    Returns
    -------
    pathlib.Path or None
        The project's ``.git`` directory, or None if it cannot be found.
    """
    root = os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or os.getcwd()
    info = repo_info(Path(root))
    return info[1] if info else None


def in_main_checkout(path, project_common):
    """Tell whether a path lies in the project's main checkout.

    Parameters
    ----------
    path : pathlib.Path
        Absolute path, which need not exist yet.
    project_common : pathlib.Path
        The project's shared git dir.

    Returns
    -------
    bool
        True if the path is in the main working tree (not a linked worktree)
        of this project.
    """
    directory = path if path.is_dir() else path.parent
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent
    info = repo_info(directory)
    if info is None:
        return False
    toplevel, common = info
    return common == project_common and toplevel == common.parent


def deny(reason):
    """Print a PreToolUse decision that refuses the tool call.

    Parameters
    ----------
    reason : str
        Explanation shown to Claude.
    """
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason,
                }
            }
        )
    )


def add_context(event, text):
    """Print hook output that adds text to Claude's context.

    Parameters
    ----------
    event : str
        Hook event name.
    text : str
        Text to add.
    """
    print(
        json.dumps(
            {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}
        )
    )


def on_prompt(data):
    """Handle UserPromptSubmit: mark issue tasks or clear the mark.

    Parameters
    ----------
    data : dict
        Hook input.
    """
    prompt = data.get("prompt") or ""
    session_id = data.get("session_id")
    if OPT_OUT.search(prompt):
        marker(session_id).unlink(missing_ok=True)
        return
    if ISSUE_REF.search(prompt):
        mark(session_id)
        add_context("UserPromptSubmit", CONTEXT)


def on_gh(data):
    """Handle PostToolUse on Bash: mark the session when Claude opens an issue.

    Parameters
    ----------
    data : dict
        Hook input.
    """
    command = (data.get("tool_input") or {}).get("command") or ""
    if GH_ISSUE_CMD.search(command) and mark(data.get("session_id")):
        add_context("PostToolUse", CONTEXT)


def on_guard(data):
    """Handle PreToolUse: refuse main-checkout edits in an issue session.

    Parameters
    ----------
    data : dict
        Hook input.
    """
    if not marker(data.get("session_id")).exists():
        return
    project_common = project_common_dir(data)
    if project_common is None:
        return
    tool = data.get("tool_name")
    tool_input = data.get("tool_input") or {}
    cwd = Path(data.get("cwd") or os.getcwd())

    if tool == "Bash":
        command = tool_input.get("command") or ""
        if (
            GIT_COMMIT.search(command)
            and ".claude/worktrees/" not in command
            and in_main_checkout(cwd, project_common)
        ):
            deny(
                "Issue task: commit from the issue's worktree, not the main "
                "checkout. " + CONTEXT
            )
        return

    raw = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not raw:
        return
    path = Path(raw) if os.path.isabs(raw) else cwd / raw
    path = path.resolve()
    if not in_main_checkout(path, project_common):
        return
    if git(project_common.parent, "check-ignore", "-q", str(path)) is not None:
        return  # gitignored (data/, .env, ...): not part of any branch
    deny(f"Issue task: {raw} is in the main checkout. " + CONTEXT)


def main():
    """Dispatch on the role given as the first argument."""
    role = sys.argv[1] if len(sys.argv) > 1 else ""
    data = json.load(sys.stdin)
    {"prompt": on_prompt, "gh": on_gh, "guard": on_guard}[role](data)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # never block work because the hook broke
        print(f"issue_worktree_guard: {exc}", file=sys.stderr)
        sys.exit(0)
