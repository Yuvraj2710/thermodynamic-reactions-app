"""The documentation app of thermodynamic-reactions.

    pip install -r requirements.txt
    streamlit run streamlit_app.py

requirements.txt installs the package from the main branch of its repository, which
is what the app documents. build_site.py builds the app into a site that runs in the
browser, which GitHub Pages serves at
https://yuvraj2710.github.io/thermodynamic-reactions-app/.
"""

import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import streamlit as st

import feedback

REPOSITORY = "https://github.com/Yuvraj2710/thermodynamic-reactions"
PYPI = "https://pypi.org/project/thermodynamic-reactions/"
APP_REPOSITORY = "https://github.com/Yuvraj2710/thermodynamic-reactions-app"

st.set_page_config(page_title="Thermodynamic reactions", page_icon=":material/science:",
                   layout="wide")

# Room for narrow screens, such as a phone's: a long equation or a wide table scrolls
# in a box of its own, rather than push the whole page sideways. Streamlit centres an
# equation by shrinking its box to the equation's width, which would put the equation's
# number, which KaTeX sets at the right of the box, on the equation itself: the box
# takes the whole width instead, and KaTeX centres the equation in it. A style alone
# takes up no space on the page.
st.html("""<style>
div:has(> [data-testid="stMarkdownContainer"] > .katex-display),
[data-testid="stMarkdownContainer"]:has(> .katex-display) { width: 100%; }
.katex-display > .katex > .katex-html:has(> .tag) { display: flex; align-items: baseline; }
.katex-display > .katex > .katex-html:has(> .tag) > .base:first-child { margin-left: auto; }
.katex-display > .katex > .katex-html > .tag { position: static; margin-left: auto; padding-left: 1em; }
.katex-display { overflow-x: auto; overflow-y: hidden; padding: 0.25rem 0; }
[data-testid="stMarkdownContainer"] table { display: block; max-width: 100%; overflow-x: auto; }
</style>""")

page = st.navigation([
    st.Page("getting_started_page.py", title="Getting started", icon=":material/school:",
            url_path="getting-started"),
    st.Page("equations_page.py", title="Model equations", icon=":material/function:",
            default=True),
    st.Page("buffers_page.py", title="Buffers", icon=":material/water_drop:",
            url_path="buffers"),
    st.Page("fit_page.py", title="Fit to data", icon=":material/insights:", url_path="fit"),
    st.Page("reference_page.py", title="API reference", icon=":material/menu_book:",
            url_path="api-reference"),
])
page.run()

# The package once the page has run: the model equations page shows its first equations
# before it imports the package, which takes a while in the browser.
import reactions  # noqa: E402

st.sidebar.divider()
# What the page on show knows of the visit, for a bug report: a page leaves its setup
# in the session, and a report takes it only on that page.
context = st.session_state.get("report_context", {})
if context.get("page") != page.title:
    context = {}
# A row that wraps, rather than columns, which squash on a narrow screen.
with st.sidebar.container(horizontal=True):
    st.link_button(
        "Report a bug", icon=":material/bug_report:",
        url=feedback.bug_report_url(page.title, reactions.__version__, feedback.app_commit(),
                                    context.get("setup"), context.get("changed")),
        help="Opens a bug report on GitHub, filled in with this page and its setup.")
    st.link_button(
        "Open an issue", icon=":material/add_comment:", url=feedback.CHOOSE_ISSUE,
        help="An idea for the app, or a question: opens a new issue on GitHub.")
st.sidebar.caption(f"thermodynamic-reactions {reactions.__version__} · [Source]({REPOSITORY})"
                   f" · [PyPI]({PYPI}) · [App source]({APP_REPOSITORY})")
