# thermodynamic-reactions-app

[![CI](https://github.com/Yuvraj2710/thermodynamic-reactions-app/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuvraj2710/thermodynamic-reactions-app/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Yuvraj2710/thermodynamic-reactions-app/graph/badge.svg)](https://codecov.io/gh/Yuvraj2710/thermodynamic-reactions-app)

The documentation app of [thermodynamic-reactions][package], the Python package for
thermodynamically consistent reaction source terms. It runs in the browser at
**https://yuvraj2710.github.io/thermodynamic-reactions-app/**; the first visit takes a
while, as the browser loads Python.

The **Getting started** page explains the package and the app, and opens each example
setup. Pick a reaction setup in the sidebar, and the **Model equations** page sets out the
equations the package solves for it: the balances, the rate law, the activities and the
temperature dependence. A symbol table names the argument that gives each symbol, and
the page downloads as LaTeX, and as a script that builds the model, which the page runs
for a batch. The **Buffers** page draws the speciation, titration curve and buffer
capacity of the buffers in `reactions.common`, at a temperature and salt of your choice,
with the script that works them out. The **Fit to data** page fits k_f, K and the
activation energy of a reaction to measured concentrations, the sample's or your own
CSV, with `rx.fit`. The **API reference** page has the package's public names from their
docstrings, searchable.

## Running it locally

```sh
git clone https://github.com/Yuvraj2710/thermodynamic-reactions-app.git
cd thermodynamic-reactions-app
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run streamlit_app.py --server.address localhost
```

`requirements.txt` installs the package from the main branch of its repository, which
is what the app documents. To see the app with changes to the package before they are
pushed, install a checkout of it in their place:

```sh
.venv/bin/pip install --no-deps -e ../thermodynamic-reactions
```

## Tests

```sh
.venv/bin/pip install pytest
.venv/bin/python -m pytest tests
```

With `nbformat` installed, the tests also check that the notebook the page offers is
valid; CI installs it. With `pytest-cov` installed, `.venv/bin/python -m pytest tests --cov` also reports the
coverage of the app, as `.coveragerc` measures it. CI sends it to Codecov, which
checks each pull request: the coverage of the whole app may not fall by more than 1%,
and 90% of the lines a pull request adds or changes have to be covered
(`codecov.yml`).

`test_app.py` drives both pages through Streamlit's testing API. `test_app_content.py`
goes through every setup the equations page offers: the equations are well formed, each
symbol names an argument of the package and, in a column, a field the solver's reaction
model reads, and the scripts run. `test_app_site.py` reads back the static build. The
check of the solver's fields needs a checkout of the package installed as above, and
the LaTeX check needs pdflatex; each skips without.

## The site

GitHub Pages serves files and runs no Python, so `build_site.py` builds a site that runs
the app in the browser with [stlite][stlite], Streamlit on Pyodide. The page fetches the
app's scripts and the package as files, and installs numpy, scipy and pdoc in the
browser.

```sh
python build_site.py site --package ../thermodynamic-reactions
python -m http.server --directory site
```

CI tests the app against the package's main branch on every push and pull request, and
daily, and then builds the site; on main it publishes the site. A change to the package
that breaks the app fails the daily run and leaves the published site as it was.

## License

GPL-3.0-or-later, as the package; see [LICENSE](LICENSE).

[package]: https://github.com/Yuvraj2710/thermodynamic-reactions
[stlite]: https://github.com/whitphx/stlite
