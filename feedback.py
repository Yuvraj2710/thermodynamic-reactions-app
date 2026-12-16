"""Links from the app to its issues on GitHub: a bug report filled in with what the app
knows of the visit.

Nothing here imports Streamlit, so the tests check it on its own.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional
from urllib.parse import quote, urlencode

REPOSITORY = "https://github.com/Yuvraj2710/thermodynamic-reactions-app"
NEW_ISSUE = f"{REPOSITORY}/issues/new"
#: GitHub's page to choose the kind of a new issue, from the repository's templates.
CHOOSE_ISSUE = f"{NEW_ISSUE}/choose"
#: GitHub turns away a new-issue address much longer than this.
LONGEST_URL = 8000

APP = Path(__file__).resolve().parent


def app_commit() -> str:
    """The commit of the app: written into the site when it is built, and read from git
    when the app runs from a checkout; empty when neither says."""
    try:
        from build_info import COMMIT
        return COMMIT
    except ImportError:
        pass
    try:
        found = subprocess.run(["git", "rev-parse", "HEAD"], cwd=APP, capture_output=True,
                               text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return ""
    return found.stdout.strip()


def bug_report_body(page: str, version: str, commit: str, setup: Optional[str] = None,
                    changed: Optional[str] = None) -> str:
    """The body of a bug report: sections for the visitor, then what the app knows."""
    known = [f"- Page: {page}"]
    if setup:
        known.append(f"- Setup: {setup}")
    if changed:
        known.append(f"- Changed from the example: {changed}")
    known.append(f"- thermodynamic-reactions: {version}")
    known.append(f"- App commit: {commit[:12] if commit else 'unknown'}")
    return "\n".join([
        "**What happened**", "", "", "",
        "**What you expected**", "", "", "",
        "**Steps to reproduce**", "", "1. ", "",
        "---", "", "_Filled in by the app:_", "", *known, "",
    ])


def bug_report_url(page: str, version: str, commit: str, setup: Optional[str] = None,
                   changed: Optional[str] = None) -> str:
    """The address of a new issue, labelled a bug, filled in with what the app knows.

    What the app knows of a run goes first to make room, should the address grow too
    long, and then the setup's link: GitHub turns away an address past LONGEST_URL."""
    for kept_setup, kept_changed in ((setup, changed), (setup, None), (None, None)):
        query = urlencode({
            "labels": "bug",
            "title": "Bug: ",
            "body": bug_report_body(page, version, commit, kept_setup, kept_changed),
        }, quote_via=quote)
        address = f"{NEW_ISSUE}?{query}"
        if len(address) <= LONGEST_URL:
            return address
    return f"{NEW_ISSUE}?{urlencode({'labels': 'bug', 'title': 'Bug: '}, quote_via=quote)}"
