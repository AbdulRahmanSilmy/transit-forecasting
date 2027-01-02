#!/usr/bin/env python3
"""Keep the VS Code workspace's folders in step with open-issue worktrees.

Each worktree ``.claude/worktrees/issue-<number>...`` is listed as a folder in
``transit-forecasting.code-workspace`` while its issue is open on GitHub. VS
Code reloads the folder list when that file changes. Only the workspace file is
written: worktrees are never deleted, and folders or settings added to the
workspace by hand are kept.

Runs once by default, or every ``INTERVAL_S`` seconds with ``--watch`` (the
"Sync issue worktrees" task in ``tasks.json``). Run it from the main checkout.
"""

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKTREES = REPO / ".claude" / "worktrees"
WORKSPACE = REPO / "transit-forecasting.code-workspace"
GH = shutil.which("gh") or str(Path.home() / "miniconda3/envs/transit_env/bin/gh")
INTERVAL_S = 30


def run(*command):
    """Run a command in the repository.

    Parameters
    ----------
    *command : str
        Program and its arguments.

    Returns
    -------
    str
        Standard output.
    """
    return subprocess.run(
        command, cwd=REPO, capture_output=True, text=True, check=True, timeout=30
    ).stdout


def open_issue_folders():
    """List the worktrees whose issue is open, as workspace folder entries.

    Returns
    -------
    list of dict
        Entries with the folder's ``name`` and its ``path`` relative to the
        repository.
    """
    issues = json.loads(
        run(
            GH,
            "issue",
            "list",
            "--state",
            "open",
            "--limit",
            "1000",
            "--json",
            "number",
        )
    )
    open_issues = {issue["number"] for issue in issues}

    folders = []
    for line in run("git", "worktree", "list", "--porcelain").splitlines():
        if not line.startswith("worktree "):
            continue
        path = Path(line.removeprefix("worktree "))
        issue = re.search(r"issue-(\d+)", path.name)
        if (
            issue
            and int(issue[1]) in open_issues
            and path.parent == WORKTREES
            and path.is_dir()
        ):
            folders.append({"name": path.name, "path": str(path.relative_to(REPO))})
    return folders


def sync():
    """Rewrite the workspace file if its issue folders are out of date."""
    old = (
        WORKSPACE.read_text() if WORKSPACE.exists() else '{"folders": [{"path": "."}]}'
    )
    config = json.loads(old)
    # The main checkout stays first: VS Code restarts extensions when the first
    # folder changes.
    kept = [f for f in config["folders"] if (REPO / f["path"]).parent != WORKTREES]
    config["folders"] = kept + open_issue_folders()
    new = json.dumps(config, indent=4) + "\n"
    if new != old:
        WORKSPACE.write_text(new)
        print("Workspace folders:", [f["path"] for f in config["folders"]], flush=True)


def main():
    """Sync once, or keep syncing with ``--watch``."""
    if "--watch" not in sys.argv[1:]:
        sync()
        return
    while True:
        try:
            sync()
        except Exception as exc:  # e.g. offline: keep the folders and try again
            print(f"Sync skipped: {exc}", file=sys.stderr, flush=True)
        time.sleep(INTERVAL_S)


if __name__ == "__main__":
    main()
