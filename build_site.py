"""Build the documentation app into a static site that runs in the browser.

GitHub Pages serves files and runs no Python, so the site runs the app with stlite:
Streamlit on Pyodide, in the visitor's browser. The page fetches the app's scripts and
the `reactions` package as files and installs the rest of requirements.txt.

    python build_site.py site --package ../thermodynamic-reactions

builds the site into site/ with the package of a checkout of thermodynamic-reactions;
without --package it takes the package Python imports. A browser runs the site from a
web server only, for example ``python -m http.server --directory site``, since a page
opened from disk may not fetch files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

APP = Path(__file__).resolve().parent

#: The stlite release the page loads, which comes with Streamlit 1.65.
STLITE = "1.13.0"
CDN = f"https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE}/build"

#: The script Streamlit runs, as the page mounts it.
ENTRYPOINT = "streamlit_app.py"

#: Requirements the page leaves out: stlite brings Streamlit, and the page mounts the
#: package itself.
LEFT_OUT = {"streamlit", "thermodynamic-reactions"}

#: Settings for the site on top of .streamlit/config.toml: a visitor gets the menu of
#: someone viewing the app, without the developer's options.
SITE_CONFIG = {"client.toolbarMode": "viewer"}

#: Where the page finds the files it mounts, relative to itself.
FILES = "files"

PAGE = """\
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no">
  <title>Thermodynamic reactions</title>
  <link rel="stylesheet" href="{cdn}/stlite.css">
</head>
<body>
  <div id="root"></div>
  <noscript>The documentation app runs Python in the browser, which needs JavaScript.</noscript>
  <script type="module">
    import {{ mount }} from "{cdn}/stlite.js";

    // stlite takes the address the page opens at as the app's own, and Streamlit picks
    // the page from what follows it. So mount at the app's address, then go back to a
    // page's, which a reload or a link may open: the site has a copy of this file there.
    const pages = {pages};
    const asked = new URL(location.href);
    const app = new URL(".", asked);
    app.search = asked.search;
    app.hash = asked.hash;
    history.replaceState(history.state, "", app);
    mount({options}, document.getElementById("root"));
    if (pages.includes(asked.pathname.slice(app.pathname.length))) {{
      history.replaceState(history.state, "", asked);
    }}
  </script>
</body>
</html>
"""


def imported_package() -> Path:
    """The folder that holds the `reactions` package Python imports."""
    import reactions

    return Path(reactions.__file__).resolve().parent.parent


def sources(package: Path) -> dict[str, Path]:
    """The files the app runs from, by where the page mounts them.

    `package` is the folder that holds the `reactions` package, such as a checkout of
    thermodynamic-reactions.
    """
    scripts = {path.name: path for path in sorted(APP.glob("*.py"))
               if path.name != Path(__file__).name}
    modules = {f"reactions/{path.name}": path
               for path in sorted((package / "reactions").glob("*.py"))}
    if "reactions/__init__.py" not in modules:
        raise FileNotFoundError(f"{package} holds no reactions package")
    return scripts | modules


def pages() -> list[str]:
    """The address of each page of the app but the first, as streamlit_app.py sets it."""
    return re.findall(r'url_path="([^"]+)"', (APP / ENTRYPOINT).read_text())


def requirements() -> list[str]:
    """What requirements.txt asks for, less what the page leaves out."""
    wanted = []
    for line in (APP / "requirements.txt").read_text().splitlines():
        requirement = line.split("#", 1)[0].strip()
        if requirement:
            name = re.match(r"[A-Za-z0-9_.-]+", requirement).group()
            if name.lower().replace("_", "-") not in LEFT_OUT:
                wanted.append(requirement)
    return wanted


def streamlit_config() -> dict:
    """The settings of .streamlit/config.toml and SITE_CONFIG, as stlite takes them."""
    path = APP / ".streamlit" / "config.toml"
    config = tomllib.loads(path.read_text()) if path.exists() else {}
    return flatten(config) | SITE_CONFIG


def flatten(settings: dict, prefix: str = "") -> dict:
    """Settings as Streamlit names them, with a dot for each table they are in: the
    theme's [theme.light] and [theme.dark] tables sit inside [theme]."""
    flat = {}
    for name, value in settings.items():
        if isinstance(value, dict):
            flat |= flatten(value, f"{prefix}{name}.")
        else:
            flat[f"{prefix}{name}"] = value
    return flat


def url(name: str, path: Path) -> str:
    """Where the page fetches a file: the hash of its content keeps a browser from
    mixing a file it holds from an older build with the newer ones."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return f"{FILES}/{name}?v={digest}"


def options(files: dict[str, Path]) -> dict:
    """What the page hands to stlite's mount."""
    return {
        "entrypoint": ENTRYPOINT,
        "requirements": requirements(),
        "files": {name: {"url": url(name, path)} for name, path in files.items()},
        "streamlitConfig": streamlit_config(),
    }


def _script(value) -> str:
    """`value` as JavaScript in an HTML script element."""
    return json.dumps(value, indent=2).replace("<", "\\u003c").replace("\n", "\n    ")


def page(files: dict[str, Path]) -> str:
    """The HTML of the page that runs the app."""
    return PAGE.format(cdn=CDN, pages=json.dumps(pages()), options=_script(options(files)))


def build(output: Path, package: Path) -> dict[str, Path]:
    """Write the site into `output` and return the files the app runs from."""
    files = sources(package)
    for name, path in files.items():
        target = output / FILES / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    html = page(files)
    for name in ["index", *pages()]:
        (output / f"{name}.html").write_text(html)
    return files


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="the folder to write the site into")
    parser.add_argument("--package", type=Path,
                        help="the folder that holds the reactions package, such as a "
                             "checkout of thermodynamic-reactions; by default the one "
                             "Python imports")
    arguments = parser.parse_args(argv)
    files = build(arguments.output, arguments.package or imported_package())
    print(f"Built the app from {len(files)} files with stlite {STLITE}.", file=sys.stderr)


if __name__ == "__main__":
    main()
