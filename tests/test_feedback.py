"""The links from the app to its issues on GitHub."""

import subprocess
import sys
import types
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import feedback


def query(address):
    parts = urlsplit(address)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == feedback.NEW_ISSUE
    assert "+" not in parts.query   # spaces as %20, which every client reads alike
    return {name: values[0] for name, values in parse_qs(parts.query).items()}


def test_a_bug_report_is_labelled_and_filled_in_with_the_visit():
    found = query(feedback.bug_report_url("Model equations", "0.9.1", "0123456789abcdef",
                                          "https://example.org/app/?mode=equil", "pH 5"))
    assert found["labels"] == "bug" and found["title"] == "Bug: "
    body = found["body"]
    for section in ("**What happened**", "**What you expected**", "**Steps to reproduce**"):
        assert section in body
    assert body.index("**What happened**") < body.index("_Filled in by the app:_")
    assert "- Page: Model equations" in body
    assert "- Setup: https://example.org/app/?mode=equil" in body
    assert "- Changed from the example: pH 5" in body
    assert "- thermodynamic-reactions: 0.9.1" in body
    assert "- App commit: 0123456789ab" in body


def test_a_page_without_a_setup_reports_only_the_page():
    body = query(feedback.bug_report_url("API reference", "0.9.1", ""))["body"]
    assert "- Page: API reference" in body
    assert "Setup:" not in body and "Changed" not in body
    assert "- App commit: unknown" in body


def test_a_report_that_would_be_too_long_drops_the_run_then_the_setup():
    long = "x" * feedback.LONGEST_URL
    address = feedback.bug_report_url("Model equations", "0.9.1", "abc", "https://e.org/?a=b", long)
    assert len(address) <= feedback.LONGEST_URL
    body = query(address)["body"]
    assert "- Setup: https://e.org/?a=b" in body and "Changed" not in body
    address = feedback.bug_report_url("Model equations", "0.9.1", "abc", long, long)
    assert len(address) <= feedback.LONGEST_URL and "Setup" not in query(address)["body"]
    address = feedback.bug_report_url(long, "0.9.1", "abc")
    assert query(address) == {"labels": "bug", "title": "Bug: "}


def test_the_commit_comes_from_the_site_build_else_from_git(monkeypatch):
    monkeypatch.setitem(sys.modules, "build_info", types.SimpleNamespace(COMMIT="feedface"))
    assert feedback.app_commit() == "feedface"
    monkeypatch.setitem(sys.modules, "build_info", None)   # no such module
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=APP, capture_output=True,
                          text=True).stdout.strip()
    assert feedback.app_commit() == head

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(subprocess, "run", no_git)
    assert feedback.app_commit() == ""


def test_the_bug_template_has_the_sections_of_a_report():
    template = (APP / ".github" / "ISSUE_TEMPLATE" / "bug_report.md").read_text()
    front, body = template.split("---\n")[1:3]
    assert "labels: bug" in front and 'title: "Bug: "' in front
    for section in ("**What happened**", "**What you expected**", "**Steps to reproduce**"):
        assert section in body
