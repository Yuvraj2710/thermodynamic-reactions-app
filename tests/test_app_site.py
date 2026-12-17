"""The static build of the documentation app, which GitHub Pages serves.

build_site.py writes a page that runs the app in the browser with stlite and puts
beside it the files the page mounts. These tests read the build back: every script of
the app and module of the package is mounted with its content, each page of the app
has an address of its own, and the requirements and settings are the app's.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("tomllib")  # Python 3.11 on, which build_site.py needs

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import build_site

PACKAGE = build_site.imported_package()


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    output = tmp_path_factory.mktemp("site")
    build_site.build(output, PACKAGE)
    return output


def mounted(page: str) -> dict:
    """The options `page` hands to stlite's mount."""
    return json.loads(re.search(r"mount\((\{.*\}), document\.getElementById", page, re.S)[1])


def test_site_mounts_every_script_and_module(site):
    files = mounted((site / "index.html").read_text())["files"]
    scripts = {p.name: p for p in APP.glob("*.py") if p.name != "build_site.py"}
    modules = {f"reactions/{p.name}": p for p in (PACKAGE / "reactions").glob("*.py")}
    assert set(files) == set(scripts) | set(modules) | {build_site.BUILD_INFO}
    assert build_site.ENTRYPOINT in files
    for name, file in files.items():
        if name == build_site.BUILD_INFO:   # written by the build, not copied
            continue
        path, version = file["url"].split("?v=")
        content = (scripts | modules)[name].read_bytes()
        assert (site / path).read_bytes() == content
        # A new build changes the address of every file whose content changed
        assert version == hashlib.sha256(content).hexdigest()[:12]


def test_each_page_has_an_address(site):
    addresses = re.findall(r'url_path="([^"]+)"', (APP / "streamlit_app.py").read_text())
    assert addresses == ["getting-started", "buffers", "fit", "api-reference"]
    page = (site / "index.html").read_text()
    assert re.search(r"const pages = (\[.*\]);", page)[1] == json.dumps(addresses)
    for address in addresses:
        assert (site / f"{address}.html").read_text() == page


def test_requirements_leave_out_streamlit_and_the_package(site):
    requirements = mounted((site / "index.html").read_text())["requirements"]
    assert requirements == ["numpy>=1.24", "scipy>=1.10", "pdoc>=16,<17"]


def test_settings_are_the_apps(site):
    config = mounted((site / "index.html").read_text())["streamlitConfig"]
    assert config["browser.gatherUsageStats"] is False
    assert config["client.toolbarMode"] == "viewer"
    # The theme's light and dark tables, inside [theme], come out as Streamlit names them
    assert config["theme.headingFont"] == "serif"
    assert config["theme.light.primaryColor"] == "#1c69c4"
    assert config["theme.dark.backgroundColor"] == "#0e1621"
    assert not any(isinstance(value, dict) for value in config.values())


def test_nested_settings_are_flattened():
    assert build_site.flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {"a.b": 1, "a.c.d": 2,
                                                                           "e": 3}


def test_page_loads_one_pinned_stlite(site):
    page = (site / "index.html").read_text()
    # What the page loads, by a link, a script or an import; a meta tag's address of
    # the site itself loads nothing
    urls = re.findall(r'(?:<link[^>]*href=|<script[^>]*src=|import [^;]* from )"(https://[^"]+)"',
                      page)
    assert urls == [f"{build_site.CDN}/stlite.css", f"{build_site.CDN}/stlite.js"]
    assert re.fullmatch(r"https://cdn\.jsdelivr\.net/npm/@stlite/browser@\d+\.\d+\.\d+/build",
                        build_site.CDN)


def test_command_line_builds_from_a_checkout(tmp_path, capsys):
    build_site.main([str(tmp_path / "site"), "--package", str(PACKAGE)])
    assert (tmp_path / "site" / "index.html").exists()
    assert f"stlite {build_site.STLITE}" in capsys.readouterr().err


def test_a_folder_without_the_package_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="holds no reactions package"):
        build_site.build(tmp_path / "site", tmp_path)


def test_page_shows_what_is_loading_until_stlite_takes_over(site):
    page = (site / "index.html").read_text()
    root = re.search(r'<div id="root">(.*?)\n  </div>\n', page, re.S)[1]
    assert 'role="status"' in root
    assert "Thermodynamic reactions" in root and "Loading Python" in root


def test_loading_page_takes_the_colours_of_the_theme(site):
    page = (site / "index.html").read_text()
    colours = build_site.theme_colours()
    for version in ("light", "dark"):
        assert colours[version]["backgroundColor"] in page
        assert colours[version]["primaryColor"] in page
    assert "@media (prefers-color-scheme: dark)" in page
    assert "$" not in re.search(r"<style>(.*?)</style>", page, re.S)[1]


def test_a_shared_link_shows_a_title_and_a_description(site):
    page = (site / "index.html").read_text()
    meta = dict(re.findall(r'<meta (?:name|property)="([^"]+)" content="([^"]*)"', page))
    assert meta["description"] == meta["og:description"] == build_site.DESCRIPTION
    assert meta["og:title"] == "Thermodynamic reactions"
    assert meta["og:url"] == build_site.SITE
    readme = (APP / "README.md").read_text()
    assert build_site.SITE in readme


def test_the_tab_has_an_icon_before_python_loads(site):
    page = (site / "index.html").read_text()
    href = re.search(r'<link rel="icon" href="([^"]+)" type="image/svg\+xml">', page)[1]
    icon = (site / href).read_text()
    assert icon.startswith("<svg") and build_site.theme_colours()["light"]["primaryColor"] in icon


def test_the_site_holds_the_commit_it_was_built_from(site, monkeypatch):
    files = mounted((site / "index.html").read_text())["files"]
    assert build_site.BUILD_INFO in files
    written = (site / build_site.FILES / build_site.BUILD_INFO).read_text()
    assert f"COMMIT = {build_site.build_commit()!r}" in written
    monkeypatch.setenv("GITHUB_SHA", "feedface")
    assert build_site.build_commit() == "feedface"
    monkeypatch.delenv("GITHUB_SHA")

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(build_site.subprocess, "run", no_git)
    assert build_site.build_commit() == ""

