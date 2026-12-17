"""The documentation app: its pages, driven by Streamlit's testing API, and its API
reference, read from the docstrings by pdoc.

Both need the app's requirements, requirements.txt, so these tests skip themselves
without them.
"""

import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pdoc")

import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import Block

import reactions as rx

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import api_reference as ar
import model_equations as me


def start():
    return AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()


def choose(at, name, value):
    widget = at.sidebar.selectbox(key=f"option_{name}")
    return widget.select(value).run()


def texts(at):
    return [element.value for element in at.main.markdown]


def tagged_equations(at):
    """The equations of the page with their numbers, as given to st.latex, which wraps
    each in $$ lines."""
    return [re.fullmatch(r"\$\$\n(.*)\n\$\$", latex.value, flags=re.S).group(1)
            for latex in at.main.latex]


def equations(at):
    """The equations of the page without their numbers."""
    return [re.sub(r" \\tag\{\d+\}$", "", equation) for equation in tagged_equations(at)]


def script(at):
    """The script the page shows, the one Python code block it has."""
    return next(code.value for code in at.main.code if code.language == "python")


def expected_equations(options):
    return [equation for section in me.sections(options) for equation in section.equations]


def names(at):
    """The names the reference page lists, in order."""
    return [re.match(r"`([^`]+)`", expander.label).group(1) for expander in at.expander]


def reference_page():
    at = start()
    return at.switch_page("reference_page.py").run()


# ── the sidebar ───────────────────────────────────────────────────────────────

def bug_report(at):
    """What the sidebar's Report a bug button fills in, by line of the report."""
    from urllib.parse import parse_qs, urlsplit
    button = at.sidebar.get("link_button")[0]
    assert button.proto.label == "Report a bug"
    body = parse_qs(urlsplit(button.proto.url).query)["body"][0]
    return body.splitlines()


def test_the_sidebar_ends_with_a_row_to_report_a_bug_and_open_an_issue():
    import feedback
    at = start()
    buttons = at.sidebar.get("link_button")
    assert [button.proto.label for button in buttons] == ["Report a bug", "Open an issue"]
    assert buttons[1].proto.url == feedback.CHOOSE_ISSUE
    row = next(block for block in at.sidebar.children.values()
               if block.type == "flex_container" and len(block.get("link_button")) == 2)
    assert row.proto.flex_container.wrap


def test_every_page_has_a_button_to_report_a_bug():
    at = start()
    assert "- Page: Model equations" in bug_report(at)
    at.switch_page("reference_page.py").run()
    assert "- Page: API reference" in bug_report(at)
    # The setup of the equations page stays behind: it is no part of this page.
    assert not [line for line in bug_report(at) if line.startswith("- Setup")]
    at.switch_page("getting_started_page.py").run()
    assert "- Page: Getting started" in bug_report(at)


def test_a_bug_report_names_what_the_visitor_changed():
    at = start()
    assert not [line for line in bug_report(at) if line.startswith("- Changed")]
    at.number_input(key="run_acid_pH").set_value(5.0).run()
    at.number_input(key="constant_acid_Ea").set_value(60.0).run()
    assert "- Changed from the example: pH 5, Ea 60 kJ/mol" in bug_report(at)


# ── the getting started page ─────────────────────────────────────────────────

def getting_started():
    at = start()
    return at.switch_page("getting_started_page.py").run()


def test_the_getting_started_page_explains_the_package_and_the_app():
    at = getting_started()
    assert not at.exception
    assert at.title[0].value == "Getting started"
    headers = [header.value for header in at.header]
    assert headers == ["How this app works", "Reading the equations", "Running the model",
                       "Buffers", "Fit to data", "Start from an example", "More"]
    text = " ".join(texts(at))
    for words in ("Where the reaction runs", "ThermodynamicReaction", "MassActionReaction",
                  "EnzymaticReaction", "kinetic", "Symbols", "API reference", "Jupyter notebook",
                  "sweep", "README", "titration curve",
                  "least squares"):
        assert words in text, words


def test_the_getting_started_page_comes_first_in_the_navigation():
    source = (APP / "streamlit_app.py").read_text()
    pages = re.findall(r'st\.Page\("([a-z_]+)\.py"', source)
    assert pages == ["getting_started_page", "equations_page", "buffers_page", "fit_page",
                     "reference_page"]
    # The model equations page stays at the address of the site, where shared links point.
    assert re.search(r'"equations_page\.py"[^)]*default=True', source)


@pytest.mark.parametrize("number, name", list(enumerate(me.EXAMPLES)))
def test_an_example_opens_the_model_equations_page_at_its_setup(number, name):
    at = getting_started()
    assert me.summary(me.EXAMPLES[name]) in [caption.value for caption in at.main.caption]
    at.button(key=f"open_example_{number}").click().run()
    assert not at.exception
    assert at.title[0].value == "Model equations"
    assert at.main.markdown[0].value == me.summary(me.EXAMPLES[name])
    assert dict(at.query_params) == me.to_query(me.EXAMPLES[name])


def test_the_model_equations_page_points_newcomers_to_getting_started():
    at = start()
    assert [link.proto.page for link in at.main.get("page_link")]
    at.button(key="dismiss_intro").click().run()
    assert not at.exception
    assert not at.main.get("page_link")
    # A link to a setup is a visitor who knows the way: no pointer for them.
    linked = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60)
    linked.query_params["mode"] = "equil"
    linked.run()
    assert not linked.main.get("page_link")


# ── the model equations page ─────────────────────────────────────────────────

def test_the_default_setup_renders_its_equations():
    at = start()
    assert not at.exception
    options = me.Options()
    assert at.title[0].value == "Model equations"
    assert me.summary(options) in texts(at)
    sections = me.sections(options)
    titles = [subheader.value for subheader in at.main.subheader]
    assert titles[:len(sections)] == [section.title for section in sections]
    assert equations(at) == expected_equations(options)
    assert script(at) == me.python_script(options).rstrip("\n")
    assert len(at.get("download_button")) == 3


@pytest.mark.parametrize("setting", list(me.SETTINGS))
def test_each_setting_renders_its_equations(setting):
    at = choose(start(), "setting", setting)
    assert not at.exception
    assert equations(at) == expected_equations(me.normalise(me.Options(setting=setting)))


def test_the_sidebar_shows_an_option_only_where_it_applies():
    at = start()
    shown = {widget.key for widget in [*at.sidebar.selectbox, *at.sidebar.toggle]} - {"example"}
    assert shown == {"option_setting", "option_programme", "option_reaction", "option_mode",
                     "option_equilibrium_constant", "option_rate_constant", "option_activity",
                     "option_permittivity", "option_ionic_strength"}

    seen = set(shown)
    for name, value in [("reaction", "enzymatic"), ("setting", "energy_balance"),
                        ("setting", "liquid")]:
        choose(at, name, value)
        seen |= {widget.key for widget in [*at.sidebar.selectbox, *at.sidebar.toggle]} - {"example"}
    assert seen == {f"option_{name}" for name in me.OPTION_NAMES}


def test_a_choice_a_setting_rules_out_comes_back_with_a_setting_that_allows_it():
    at = choose(start(), "mode", "equil")
    choose(at, "setting", "bound")
    mode = at.sidebar.selectbox(key="option_mode")
    assert mode.value == "kinetic" and mode.disabled
    choose(at, "setting", "batch")
    assert at.sidebar.selectbox(key="option_mode").value == "equil"


def test_the_toggles_hide_the_descriptions_and_show_the_assumptions():
    at = start()
    options = me.Options()
    description = me.sections(options)[0].text
    assumptions = "\n".join(f"- {text}" for text in me.assumptions(options))
    assert description in texts(at)
    assert assumptions not in texts(at)

    at.toggle(key="show_description").set_value(False).run()
    at.toggle(key="show_assumptions").set_value(True).run()
    assert description not in texts(at)
    assert assumptions in texts(at)
    assert equations(at) == expected_equations(options)


def test_the_page_comes_in_tabs_with_the_downloads_above_them():
    at = start()
    options = me.Options()
    labels = [tab.label for tab in at.tabs]
    assert [label.split(" ", 1)[1] for label in labels] == ["Equations", "Symbols",
                                                            "The model in Python"]
    equations_tab, symbols_tab, python_tab = at.tabs
    assert [latex.value for latex in equations_tab.latex] == [latex.value for latex in at.main.latex]
    table = next(markdown.value for markdown in symbols_tab.markdown if markdown.value.startswith("|"))
    assert table == me.symbol_table(options, link=lambda name: f"api-reference?name={name}")
    assert python_tab.code[0].value == me.python_script(options).rstrip("\n")
    assert python_tab.button(key="run_script")
    # The downloads come before the tabs, so they show without scrolling
    assert not any(tab.get("download_button") for tab in at.tabs)


def test_a_link_opens_the_page_at_its_setup():
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60)
    at.query_params["setting"] = "liquid"
    at.query_params["sections"] = "yes"
    at.run()
    assert not at.exception
    assert at.sidebar.selectbox(key="option_setting").value == "liquid"
    assert at.sidebar.toggle(key="option_sections").value is True
    options = me.normalise(me.Options(setting="liquid", sections=True))
    assert equations(at) == expected_equations(options)


def test_the_address_follows_the_sidebar():
    at = start()
    assert not at.query_params
    choose(at, "setting", "liquid")
    assert dict(at.query_params) == {"setting": "liquid"}
    choose(at, "setting", "batch")
    assert not at.query_params


def test_the_share_link_holds_the_setup():
    at = choose(start(), "setting", "liquid")
    link = at.main.code[0].value
    assert link.endswith("?setting=liquid")


def test_reset_brings_back_the_defaults():
    at = start()
    assert at.sidebar.button(key="reset_setup").disabled
    choose(at, "setting", "liquid")
    at.sidebar.toggle(key="option_sections").set_value(True).run()
    assert not at.sidebar.button(key="reset_setup").disabled
    at.sidebar.button(key="reset_setup").click().run()
    assert not at.exception
    assert at.sidebar.selectbox(key="option_setting").value == "batch"
    assert equations(at) == expected_equations(me.Options())
    assert not at.query_params
    assert at.sidebar.button(key="reset_setup").disabled


@pytest.mark.parametrize("name", list(me.EXAMPLES))
def test_an_example_sets_up_the_sidebar(name):
    at = start()
    at.sidebar.selectbox(key="example").select(name).run()
    assert not at.exception
    options = me.EXAMPLES[name]
    assert equations(at) == expected_equations(options)
    assert at.sidebar.selectbox(key="option_setting").value == options.setting
    # The menu clears, so it names no setup the visitor goes on to change
    assert at.sidebar.selectbox(key="example").value is None


def test_each_equation_shows_its_number():
    at = start()
    expected = [me.tagged(equation, number) for section, numbers in me.numbered(me.Options())
                for equation, number in zip(section.equations, numbers)]
    assert tagged_equations(at) == expected
    table = next(markdown.value for markdown in at.tabs[1].markdown if markdown.value.startswith("|"))
    assert table.splitlines()[0].endswith("| Used in |")


def test_the_latex_of_each_equation_shows_to_copy():
    at = start()
    assert not [code for code in at.main.code if code.language == "latex"]
    at.toggle(key="show_source").set_value(True).run()
    assert not at.exception
    sources = [code.value for code in at.main.code if code.language == "latex"]
    assert sources == expected_equations(me.Options())


def charts(at):
    """The Altair charts of the page, by title, with their specification."""
    found = {}
    for chart in at.main.get("vega_lite_chart"):
        spec = json.loads(chart.proto.spec)
        found[spec["title"]] = spec
    return found


RUN_CHARTS = {"Concentrations", "Temperature"}


def run_charts(at):
    """The charts of a batch run, without those of the laws on the Equations tab."""
    return {title: spec for title, spec in charts(at).items() if title in RUN_CHARTS}


LAW_CHARTS = {"Activity coefficients by ionic strength", "Equilibrium constant by temperature",
              "Rate constant by temperature"}


def chosen(spec):
    """The model a law chart draws over the others, from its opacity condition."""
    condition = spec["layer"][0] if "layer" in spec else spec
    test = condition["encoding"]["opacity"]["condition"]["test"]
    return re.search(r"=== ['\"](.*)['\"]", test).group(1)


def test_the_equations_plot_the_laws_the_setup_uses():
    at = start()
    assert not at.exception
    assert set(charts(at)) == LAW_CHARTS
    assert chosen(charts(at)["Activity coefficients by ionic strength"]) == "Davies"
    assert chosen(charts(at)["Equilibrium constant by temperature"]) == "Van't Hoff"
    # A law's chart comes under its section, with a caption to read it by.
    assert any("The models hold up to about" in caption.value for caption in at.main.caption)


def test_a_law_chart_follows_the_sidebar():
    at = start()
    choose(at, "activity", "sit")
    choose(at, "rate_constant", "tabulated")
    assert chosen(charts(at)["Activity coefficients by ionic strength"]) == "SIT"
    assert chosen(charts(at)["Rate constant by temperature"]) == "Tabulated"
    choose(at, "activity", "ideal")
    assert set(charts(at)) == LAW_CHARTS - {"Activity coefficients by ionic strength"}


def test_the_activity_chart_takes_the_charge_of_the_ion():
    at = start()
    title = "Activity coefficients by ionic strength"
    assert "charge +1" in charts(at)[title]["layer"][0]["encoding"]["y"]["title"]
    at.main.get("button_group")[0].set_value(2).run()
    assert not at.exception
    assert "charge +2" in charts(at)[title]["layer"][0]["encoding"]["y"]["title"]


def test_the_law_charts_can_be_turned_off():
    at = start()
    at.toggle(key="show_laws").set_value(False).run()
    assert not charts(at)


def page_pauses(monkeypatch):
    """The pauses of the model equations page: stlite turns its time.sleep into an
    asyncio.sleep, while AppTest's own sleeps go on as they are."""
    import time

    pauses, sleep = [], time.sleep

    def recorded(seconds):
        if sys._getframe(1).f_code.co_filename.endswith("equations_page.py"):
            pauses.append(seconds)
        else:
            sleep(seconds)

    monkeypatch.setattr(time, "sleep", recorded)
    return pauses


def test_in_the_browser_the_page_pauses_before_its_first_chart(monkeypatch):
    # stlite sends the page on when the script pauses: the equations above the first
    # chart, and the sidebar, show while the package draws the chart.
    monkeypatch.setattr(me, "IN_BROWSER", True)
    pauses = page_pauses(monkeypatch)
    at = start()
    assert not at.exception
    assert len(pauses) == 1 and pauses[0] <= 0.1
    assert charts(at)


def test_out_of_the_browser_the_page_does_not_pause(monkeypatch):
    pauses = page_pauses(monkeypatch)
    assert not start().exception
    assert not pauses


def test_the_first_equations_need_neither_the_package_pandas_nor_altair():
    # In a fresh interpreter: the page reaches its pause before it imports them, which
    # take seconds in the browser.
    probe = f"""
import sys, time
sys.path.insert(0, {str(APP)!r})
import model_equations as me
from streamlit.testing.v1 import AppTest
me.IN_BROWSER = True
loaded, sleep = [], time.sleep
def recorded(seconds):
    if sys._getframe(1).f_code.co_filename.endswith("equations_page.py"):
        loaded.append(sorted(m for m in ("reactions", "pandas", "altair") if m in sys.modules))
    else:
        sleep(seconds)
time.sleep = recorded
at = AppTest.from_file({str(APP / "streamlit_app.py")!r}, default_timeout=60).run()
assert not at.exception, at.exception
print(loaded)
"""
    import subprocess

    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-1] == "[[]]"


def test_running_a_batch_plots_the_concentrations():
    at = start()
    assert not run_charts(at)
    at.button(key="run_script").click().run()
    assert not at.exception
    assert set(run_charts(at)) == {"Concentrations"}
    csv = at.main.get("download_button")[-1]
    assert csv.proto.label == "The results as CSV"


def test_the_results_stay_through_a_rerun_and_go_with_the_setup():
    at = start()
    at.button(key="run_script").click().run()
    at.toggle(key="log_axis").set_value(True).run()
    assert charts(at)["Concentrations"]["encoding"]["y"]["scale"] == {"type": "log"}
    choose(at, "rate_constant", "fixed")
    assert not run_charts(at)


def test_a_temperature_that_changes_has_a_chart_of_its_own():
    at = start()
    at.sidebar.toggle(key="option_programme").set_value(True).run()
    at.button(key="run_script").click().run()
    assert set(run_charts(at)) == {"Concentrations", "Temperature"}


def keep(at):
    return at.button(key="keep_run").click().run()


def condition(at, name, value):
    return at.number_input(key=f"run_acid_{name}").set_value(value).run()


def dashed_runs(spec):
    """The runs a chart draws, in the order of its dash patterns."""
    return spec["encoding"]["strokeDash"]["scale"]["domain"]


def test_a_kept_run_stays_on_the_charts_next_to_the_next_run():
    at = start()
    at.button(key="run_script").click().run()
    assert dashed_runs(run_charts(at)["Concentrations"]) == ["This run"]
    keep(at)
    assert not at.exception
    assert at.button(key="keep_run").disabled
    # The run on show is the kept one, so it is drawn once, under its label.
    assert dashed_runs(run_charts(at)["Concentrations"]) == ["The example"]
    condition(at, "pH", 5.0)
    at.button(key="run_script").click().run()
    assert dashed_runs(run_charts(at)["Concentrations"]) == ["This run", "The example"]
    assert not at.button(key="keep_run").disabled
    keep(at)
    assert dashed_runs(run_charts(at)["Concentrations"]) == ["The example", "pH 5"]


def test_kept_runs_survive_a_change_of_setup():
    at = start()
    at.button(key="run_script").click().run()
    keep(at)
    choose(at, "activity", "debye_huckel")
    # No run of the new setup yet, but the kept one still shows.
    assert dashed_runs(run_charts(at)["Concentrations"]) == ["The example"]
    assert any(markdown.value == "The example" for markdown in at.main.markdown)
    at.button(key="run_script").click().run()
    keep(at)
    assert dashed_runs(run_charts(at)["Concentrations"]) == ["The example",
                                                              "Extended Debye-Hückel"]


def test_a_kept_run_can_be_removed_and_all_cleared():
    at = start()
    at.button(key="run_script").click().run()
    keep(at)
    condition(at, "pH", 5.0)
    at.button(key="run_script").click().run()
    keep(at)
    at.button(key="remove_run_0").click().run()
    assert not at.exception
    assert dashed_runs(run_charts(at)["Concentrations"]) == ["pH 5"]
    at.button(key="clear_runs").click().run()
    assert dashed_runs(run_charts(at)["Concentrations"]) == ["This run"]
    assert not [button for button in at.main.button if button.key == "clear_runs"]


def test_kept_runs_have_labels_of_their_own_and_a_limit():
    at = start()
    # Two pH values the label rounds alike still keep labels apart.
    for pH in (5.0, 5.0000001, 6.0, 7.5, 8.0, 9.0):
        condition(at, "pH", pH)
        at.button(key="run_script").click().run()
        keep(at)
    assert dashed_runs(run_charts(at)["Concentrations"]) == [
        "pH 5", "pH 5 (2)", "pH 6", "pH 7.5", "pH 8", "pH 9"]
    condition(at, "pH", 10.0)
    at.button(key="run_script").click().run()
    assert at.button(key="keep_run").disabled


def test_a_heated_run_and_a_kept_one_share_the_temperature_chart():
    at = start()
    at.sidebar.toggle(key="option_programme").set_value(True).run()
    at.button(key="run_script").click().run()
    keep(at)
    condition(at, "T", 288.15)
    at.button(key="run_script").click().run()
    assert dashed_runs(run_charts(at)["Temperature"]) == ["This run", "temperature programme"]


def sweep_points(at):
    """The points of the sweep on show, by species, as (value, concentration)."""
    assert "At the end of each run" in charts(at)
    found = {}
    for value, finals in at.session_state["swept"]["rows"]:
        for species, c in finals.items():
            found.setdefault(species, []).append((value, c))
    return found


def test_a_sweep_of_ph_finds_the_optimum_of_an_enzyme():
    at = start()
    choose(at, "reaction", "enzymatic")
    at.sidebar.toggle(key="option_ph_dependent").set_value(True).run()
    at.selectbox(key="sweep_name").select("pH").run()
    assert "At the end of each run" not in charts(at)
    at.button(key="run_sweep").click().run()
    assert not at.exception
    found = sweep_points(at)
    assert set(found) == {"S", "P"}
    product = dict(found["P"])
    assert list(product) == [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    best = max(product, key=product.get)
    assert 5.0 < best < 9.0 and product[best] > 5 * max(product[4.0], product[10.0])
    assert at.main.get("download_button")[-1].proto.label == "The sweep as CSV"


def test_a_sweep_takes_its_range_and_points():
    at = start()
    at.selectbox(key="sweep_name").select("T").run()
    at.number_input(key="sweep_T_low").set_value(288.15).run()
    at.number_input(key="sweep_T_high").set_value(318.15).run()
    at.number_input(key="sweep_points").set_value(4).run()
    at.button(key="run_sweep").click().run()
    assert [x for x, _ in sweep_points(at)["HAc"]] == [288.15, 298.15, 308.15, 318.15]
    # A change of the range takes the results away, until the sweep runs again.
    at.number_input(key="sweep_points").set_value(5).run()
    assert "At the end of each run" not in charts(at)


def test_a_sweep_needs_a_range_that_rises():
    at = start()
    at.selectbox(key="sweep_name").select("pH").run()
    at.number_input(key="sweep_pH_low").set_value(9.0).run()
    at.number_input(key="sweep_pH_high").set_value(5.0).run()
    assert at.button(key="run_sweep").disabled


def test_a_column_has_no_sweep():
    at = start()
    choose(at, "setting", "liquid")
    assert not [box for box in at.main.selectbox if box.key == "sweep_name"]


def described(at):
    """Each chart's description, by title, with whether its caption shows the same."""
    captions = [caption.value for caption in at.main.caption]
    return {title: (spec.get("description"), spec.get("description") in captions)
            for title, spec in charts(at).items()}


def data_tables(at):
    return [expander for expander in at.main.expander if expander.label == "Show the data"]


def test_every_chart_says_what_it_shows_and_has_its_data_as_a_table():
    at = start()
    at.sidebar.toggle(key="option_programme").set_value(True).run()
    at.button(key="run_script").click().run()
    at.button(key="run_sweep").click().run()
    assert not at.exception
    found = described(at)
    assert set(found) == LAW_CHARTS | {"Concentrations", "Temperature", "At the end of each run"}
    for title, (description, captioned) in found.items():
        assert description and captioned, title
    assert "HAc falls from 100 to 98.3 mol/m³" in found["Concentrations"][0]
    assert found["Temperature"][0] == "The temperature rises from 25 to 45 °C over 10 s."
    assert found["Equilibrium constant by temperature"][0].startswith("Van't Hoff: the ")
    assert found["At the end of each run"][0].startswith(
        "As acetic acid goes from 10 to 200 mol/m³: HAc ends highest")
    tables = data_tables(at)
    assert len(tables) == len(found)
    assert all(len(table.dataframe) == 1 for table in tables)


def test_the_summary_of_kept_runs_names_each_run():
    at = start()
    at.button(key="run_script").click().run()
    keep(at)
    condition(at, "pH", 5.0)
    at.button(key="run_script").click().run()
    summary = described(at)["Concentrations"][0]
    assert summary.startswith("This run: ") and " The example: " in summary
    table = next(frame for frame in (table.dataframe[0].value for table in data_tables(at))
                 if "t / s" in frame.columns)
    assert list(table.columns)[0] == "run"
    assert set(table["run"]) == {"This run", "The example"}


def constant(at, name, value):
    return at.number_input(key=f"constant_acid_{name}").set_value(value).run()


def test_the_constants_of_the_reaction_set_the_script_and_the_laws():
    at = start()
    assert [box.key for box in at.number_input if box.key.startswith("constant_")] == [
        "constant_acid_pKa", "constant_acid_dH", "constant_acid_kf", "constant_acid_Ea"]
    assert at.button(key="restore_constants").disabled
    constant(at, "pKa", 5.2)
    assert not at.exception
    assert "10**-5.2" in script(at)
    summary = described(at)["Equilibrium constant by temperature"][0]
    # pKa 5.2 puts K at 6.31e-06 at 25 °C, so from 5 to 65 °C it runs just either side.
    assert "falls from 6.39e-06 to 6.19e-06" in summary
    assert not at.button(key="restore_constants").disabled
    at.button(key="restore_constants").click().run()
    assert script(at) == me.python_script(me.Options()).rstrip("\n")


def test_a_changed_constant_stays_through_a_change_of_details_and_names_the_run():
    at = start()
    constant(at, "Ea", 60.0)
    choose(at, "equilibrium_constant", "vant_hoff_cp")
    assert at.number_input(key="constant_acid_Ea").value == 60.0
    assert "Ea=60000.0" in script(at)
    at.button(key="run_script").click().run()
    keep(at)
    assert dashed_runs(run_charts(at)["Concentrations"]) == ["Van't Hoff with heat capacity, Ea 60 kJ/mol"]


def test_a_run_that_fails_says_so(monkeypatch):
    def fail(script, main=True):
        raise RuntimeError("no convergence")
    st.cache_data.clear()
    monkeypatch.setattr(me, "run_script", fail)
    at = start()
    at.button(key="run_script").click().run()
    assert not at.exception
    assert any("The run failed: RuntimeError: no convergence" in error.value for error in at.error)
    assert not run_charts(at)
    at.button(key="run_sweep").click().run()
    assert not at.exception
    assert any("7 of 7 runs failed" in warning.value for warning in at.warning)
    st.cache_data.clear()


def test_a_sweep_leaves_out_the_points_that_fail(monkeypatch):
    real = me.run_script

    def fail_at_150(script, main=True):
        if '"HAc": 150.0' in script:
            raise RuntimeError("no convergence")
        return real(script, main)
    st.cache_data.clear()
    monkeypatch.setattr(me, "run_script", fail_at_150)
    at = start()
    at.number_input(key="sweep_concentration_low").set_value(50.0).run()
    at.number_input(key="sweep_concentration_high").set_value(200.0).run()
    at.number_input(key="sweep_points").set_value(4).run()
    at.button(key="run_sweep").click().run()
    assert any("1 of 4 runs failed, at 150" in warning.value for warning in at.warning)
    assert [x for x, _ in sweep_points(at)["HAc"]] == [50.0, 100.0, 200.0]
    st.cache_data.clear()


def test_a_unit_shows_every_concentration_in_it_and_keeps_the_run():
    at = start()
    at.button(key="run_script").click().run()
    before = script(at)
    at.radio(key="unit").set_value("mol/L").run()
    assert not at.exception
    concentration = at.number_input(key="run_acid_concentration")
    assert concentration.value == 0.1 and concentration.label == "Acetic acid / (mol/L)"
    assert at.number_input(key="run_acid_salt").value == 0.1
    assert run_charts(at)["Concentrations"]["encoding"]["y"]["title"] == "c / (mol/L)"
    assert "HAc falls from 0.1 to 0.0983 mol/L" in described(at)["Concentrations"][0]
    assert dict(at.query_params) == {"unit": "mol/L"}
    # The script stays in mol/m³ and says so; the code itself does not change.
    assert "showed concentrations in mol/L" in script(at)
    assert script(at).split('"""', 2)[2] == before.split('"""', 2)[2]
    at.number_input(key="run_acid_concentration").set_value(0.05).run()
    assert '"HAc": 50.0' in script(at)
    at.radio(key="unit").set_value("mol/m³").run()
    assert at.number_input(key="run_acid_concentration").value == 50.0
    assert not at.query_params


def test_a_link_with_a_unit_opens_the_page_in_it():
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60)
    at.query_params["unit"] = "mmol/L"
    at.run()
    assert at.radio(key="unit").value == "mmol/L"
    assert at.number_input(key="run_acid_concentration").label == "Acetic acid / (mmol/L)"
    assert "unit=mmol%2FL" in at.main.code[0].value   # the share link keeps it
    wrong = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60)
    wrong.query_params["unit"] = "furlongs"
    wrong.run()
    assert wrong.radio(key="unit").value == "mol/m³"


def test_a_sweep_of_a_concentration_runs_in_mol_per_cubic_metre_and_shows_the_unit():
    at = start()
    at.radio(key="unit").set_value("mol/L").run()
    assert at.number_input(key="sweep_concentration_low").value == 0.01
    at.number_input(key="sweep_points").set_value(3).run()
    at.button(key="run_sweep").click().run()
    assert not at.exception
    assert [x for x, _ in sweep_points(at)["HAc"]] == [10.0, 105.0, 200.0]   # in mol/m³
    spec = charts(at)["At the end of each run"]
    assert spec["encoding"]["x"]["title"] == "Acetic acid / (mol/L)"
    assert spec["encoding"]["y"]["title"] == "c / (mol/L)"
    assert described(at)["At the end of each run"][0].startswith(
        "As acetic acid goes from 0.01 to 0.2 mol/L")


def test_the_script_follows_the_conditions_of_the_run():
    at = start()
    at.number_input(key="run_acid_concentration").set_value(50.0).run()
    at.number_input(key="run_acid_t_end").set_value(5.0).run()
    assert not at.exception
    run = me.Conditions(concentration=50.0, salt=100.0, pH=7.0, t_end=5.0)
    assert script(at) == me.python_script(me.Options(), run).rstrip("\n")
    at.button(key="run_script").click().run()
    assert "Concentrations" in charts(at)

    at.button(key="restore_conditions").click().run()
    assert script(at) == me.python_script(me.Options()).rstrip("\n")
    assert at.button(key="restore_conditions").disabled


def test_a_column_has_no_conditions_to_change():
    at = choose(start(), "setting", "liquid")
    # Only the constants of its reaction, which the group it writes takes.
    assert [box.key for box in at.number_input] == [
        f"constant_acid_{name}" for name in me.shown_constants(me.Options(setting="liquid"),
                                                               me.constants(me.Options()))]


def test_running_a_batch_script_shows_what_it_prints():
    at = start()
    at.button(key="run_script").click().run()
    _, printed, _ = me.run_script(me.python_script(me.Options()))
    assert at.code[-1].value == printed.rstrip("\n")


def test_running_a_script_shows_the_warnings_of_the_package():
    # Without a permittivity the activity model keeps its 25 °C coefficients, and says
    # so once the temperature programme takes the batch 20 K away from it
    at = start()
    at.sidebar.toggle(key="option_permittivity").set_value(False).run()
    at.sidebar.toggle(key="option_programme").set_value(True).run()
    at.button(key="run_script").click().run()
    assert any("298.15 K" in warning.value for warning in at.warning)


def test_a_column_setting_shows_the_group_its_script_writes():
    at = choose(start(), "setting", "cross_phase")
    assert [button.key for button in at.main.button] == ["restore_constants"]
    namespace, _, _ = me.run_script(me.python_script(me.normalise(me.Options(setting="cross_phase"))),
                                    main=False)
    assert json.loads(at.json[0].value) == namespace["group"]


# ── narrow screens ───────────────────────────────────────────────────────────

def rows(at):
    """The keys of the widgets in each row of the page that wraps on a narrow screen."""
    def walk(node):
        for child in getattr(node, "children", {}).values():
            if isinstance(child, Block) and child.type == "flex_container":
                proto = child.proto.flex_container
                if type(proto).Direction.Name(proto.direction) == "HORIZONTAL" and proto.wrap:
                    yield [getattr(widget, "key", None) for widget in child.children.values()]
            yield from walk(child)
    return list(walk(at._tree))


def test_the_rows_of_the_page_wrap_rather_than_squash():
    at = start()
    assert not at.main.columns
    found = rows(at)
    assert [None, "download_tex", "download_py", "download_ipynb"] in found   # the share popover, then the downloads
    assert ["show_description", "show_assumptions", "show_source", "show_laws"] in found
    assert [f"run_acid_{name}" for name in ("concentration", "salt", "pH", "t_end", "T")] in found


def test_long_equations_and_wide_tables_scroll_in_their_own_box():
    style = start().get("html")[0].proto.body
    assert re.search(r"\.katex-display \{[^}]*overflow-x: auto", style)
    # An equation's box takes the whole width, so its number sits clear of it at the right
    assert re.search(r'div:has\(> \[data-testid="stMarkdownContainer"\] > \.katex-display\),\s*'
                     r'\[data-testid="stMarkdownContainer"\]:has\(> \.katex-display\) '
                     r'\{[^}]*width: 100%', style)
    # and its number follows the equation in a row, so a long equation scrolls, rather
    # than run under a number pinned to the right edge
    assert re.search(r"\.katex-html:has\(> \.tag\) \{[^}]*display: flex", style)
    assert re.search(r"> \.tag \{[^}]*position: static; margin-left: auto", style)
    assert re.search(r"table \{[^}]*overflow-x: auto", style)


# ── the API reference page ───────────────────────────────────────────────────

def test_the_reference_page_lists_every_public_name_of_the_package():
    at = reference_page()
    assert not at.exception
    assert names(at) == list(rx.__all__)
    assert not any(expander.proto.expanded for expander in at.expander)


def test_a_search_lists_and_opens_what_matches():
    at = reference_page()
    at.sidebar.text_input(key="reference_query").input("arrhenius").run()
    assert "RateConstantArrhenius" in names(at)
    assert len(names(at)) < len(rx.__all__)
    assert all(expander.proto.expanded for expander in at.expander)

    at.sidebar.text_input(key="reference_query").input("no such words anywhere").run()
    assert names(at) == []
    assert "Nothing" in at.info[0].value


@pytest.mark.parametrize("module", ["reactions.common", "reactions.plots"])
def test_the_reference_page_shows_the_other_modules(module):
    at = reference_page()
    at.sidebar.radio(key="reference_module").set_value(module).run()
    assert not at.exception
    assert names(at) == [entry.name for entry in ar.reference(module).entries]


def test_a_search_says_how_many_names_match():
    at = reference_page()
    at.sidebar.text_input(key="reference_query").input("arrhenius").run()
    count = len(names(at))
    assert any(caption.value.startswith(f"{count} names match “arrhenius”")
               for caption in at.main.caption)


def test_a_search_of_all_modules_finds_names_in_each():
    at = reference_page()
    at.sidebar.radio(key="reference_module").set_value("All modules").run()
    assert not at.exception
    assert names(at) == [entry.name for module in ar.MODULES
                         for entry in ar.reference(module).entries]
    at.sidebar.text_input(key="reference_query").input("phosphate").run()
    found = set(names(at))
    assert "phosphate" in found
    assert any(name in rx.__all__ for name in found)


def test_a_search_marks_its_words_in_the_docstrings():
    at = reference_page()
    at.sidebar.text_input(key="reference_query").input("arrhenius").run()
    assert any(":orange-background[Arrhenius]" in markdown.value for markdown in at.main.markdown)


def test_a_link_opens_the_reference_at_a_name():
    at = AppTest.from_file(str(APP / "reference_page.py"), default_timeout=60)
    at.query_params["name"] = "phosphate"
    at.run()
    assert not at.exception
    assert at.sidebar.radio(key="reference_module").value == "reactions.common"
    opened = [re.match(r"`([^`]+)`", expander.label).group(1)
              for expander in at.expander if expander.proto.expanded]
    assert opened == ["phosphate"]


def test_the_symbol_table_links_its_names_to_the_reference():
    at = start()
    table = next(markdown.value for markdown in at.main.markdown if markdown.value.startswith("|"))
    links = re.findall(r"\]\(api-reference\?name=(\w+)\)", table)
    assert links and set(links) <= set(rx.__all__)


# ── the API reference, from pdoc ─────────────────────────────────────────────

@pytest.fixture(scope="module")
def package():
    return ar.reference("reactions")


def test_the_reference_has_the_public_names_in_order_under_known_headings(package):
    assert [entry.name for entry in package.entries] == list(rx.__all__)
    assert all(entry.group != ar.OTHER for entry in package.entries)


@pytest.mark.parametrize("module", list(ar.MODULES))
def test_signatures_drop_the_module_paths_of_the_package(module):
    for entry in ar.reference(module).entries:
        assert "reactions." not in entry.signature, entry.signature
        for member in entry.members:
            assert "reactions." not in member.signature, member.signature


@pytest.mark.parametrize("module", list(ar.MODULES))
def test_each_source_link_points_at_the_lines_that_define_the_name(module):
    for entry in ar.reference(module).entries:
        match = re.fullmatch(rf"{ar.REPOSITORY}/blob/main/(.+)#L(\d+)(?:-L(\d+))?", entry.source)
        assert match, (entry.name, entry.source)
        lines = (ar.ROOT / match.group(1)).read_text(encoding="utf-8").splitlines()
        start = int(match.group(2))
        end = int(match.group(3) or start)
        defines = re.compile(rf"(?:class|def)\s+{entry.name}\b|{entry.name}\s*(?::[^=]*)?=")
        assert any(defines.match(line) for line in lines[start - 1:end]), entry.name


def test_a_search_matches_names_headings_and_docstrings(package):
    found = {entry.name for _, entries in package.search("rate laws") for entry in entries}
    assert {"MichaelisMenten", "HillRate"} <= found
    assert package.search("") == [(heading, list(entries)) for heading, entries in package.groups]
    assert package.search("no such words anywhere") == []


def test_common_lists_its_buffers_and_not_its_helpers():
    common = {entry.name: entry for entry in ar.reference("reactions.common").entries}
    assert {"water", "phosphate", "SIT_EPSILON", "autoionization"} <= set(common)
    assert not any(name.startswith("_") for name in common)
    assert common["phosphate"].signature == "phosphate: Component"
    assert "`H2PO4-`" in common["phosphate"].docstring


def test_a_highlight_leaves_code_math_and_links_alone():
    text = "The rate of `rate_law` is $rate$, see [rate](https://x.org/rate) and Rate."
    assert ar.highlight(text, "rate") == (
        "The :orange-background[rate] of `rate_law` is $rate$, see [rate](https://x.org/rate) "
        "and :orange-background[Rate].")
    assert ar.highlight(text, "") == text
    assert ar.highlight(text, "a [b]") == text


# ── the buffers page ─────────────────────────────────────────────────────────

import buffers as bf

BUFFER_CHARTS = {"Fraction of each form by pH", "pH by titrant added", "Buffer capacity by pH"}


def buffers_page(query=None):
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60)
    at.run()
    # The address a visit to the page opens at.
    at.query_params.clear()
    for name, value in (query or {}).items():
        at.query_params[name] = value
    return at.switch_page("buffers_page.py").run()


def buffer_script(at):
    return at.main.code[0].value.strip()


def metrics(at):
    return {metric.label: metric.value for metric in at.main.metric}


@pytest.mark.parametrize("name", list(bf.BUFFERS))
def test_each_buffer_draws_its_three_charts(name):
    at = buffers_page()
    at.sidebar.selectbox(key="buffer_buffer").select(name).run()
    assert not at.exception and not at.error
    assert at.title[0].value == "Buffers"
    assert set(charts(at)) == BUFFER_CHARTS
    found = bf.run(bf.script(bf.Setup(buffer=name)))
    assert metrics(at)["pH as made up"] == f"{found.pH:.2f}"
    # Every chart says what it shows, in its caption too, and has its data as a table.
    assert all(shown for _, shown in described(at).values())
    assert len(data_tables(at)) == 3
    # The script on show is the one that drew the charts.
    assert buffer_script(at) == bf.script(bf.Setup(buffer=name)).strip()
    assert dict(at.query_params) == bf.to_query(bf.Setup(buffer=name))


def test_the_buffer_follows_the_sidebar():
    at = buffers_page()
    assert metrics(at)["pKa2 at 25 °C"] == "7.198"
    at.sidebar.slider(key="buffer_celsius").set_value(37.0).run()
    at.sidebar.number_input(key="buffer_salt").set_value(250.0).run()
    at.sidebar.selectbox(key="buffer_made_from").select(2).run()
    at.sidebar.selectbox(key="buffer_activity").select("sit").run()
    chosen = bf.Setup(made_from=2, salt=250.0, T=310.15, activity="sit")
    assert not at.exception
    assert buffer_script(at) == bf.script(chosen).strip()
    assert metrics(at)["pKa2 at 37 °C"] == f"{bf.pKas('phosphate', 310.15)[1]:.3f}"
    assert dict(at.query_params) == bf.to_query(chosen)
    # A Na2HPO4 buffer is titrated with NaOH; the visitor can turn to HCl.
    at.main.get("button_group")[0].set_value("HCl").run()
    assert "0.1 M HCl" in described(at)["pH by titrant added"][0]
    # The reset takes it all back.
    at.sidebar.button(key="buffer_reset").click().run()
    assert buffer_script(at) == bf.script(bf.Setup()).strip()


def test_another_buffer_starts_from_its_own_form():
    at = buffers_page()
    at.sidebar.selectbox(key="buffer_made_from").select(3).run()
    at.sidebar.selectbox(key="buffer_buffer").select("tris").run()
    assert not at.exception
    assert at.sidebar.selectbox(key="buffer_made_from").value == bf.BUFFERS["tris"].made_from


def test_the_buffers_page_opens_at_the_setup_its_address_names():
    query = {"buffer": "citrate", "from": "HCit-2", "celsius": "10", "total": "20"}
    at = buffers_page(query)
    assert not at.exception
    assert buffer_script(at) == bf.script(bf.from_query(query)).strip()


def test_the_buffer_outlasts_a_visit_to_another_page():
    at = buffers_page()
    at.sidebar.selectbox(key="buffer_buffer").select("mops").run()
    at.switch_page("reference_page.py").run()
    at.switch_page("buffers_page.py").run()
    assert at.sidebar.selectbox(key="buffer_buffer").value == "mops"


def test_a_bug_report_from_the_buffers_page_names_its_setup():
    at = buffers_page()
    at.sidebar.selectbox(key="buffer_buffer").select("hepes").run()
    context = at.session_state["report_context"]
    assert context["page"] == "Buffers"
    assert context["setup"].endswith("?buffer=hepes")


def test_a_failed_buffer_script_says_so(monkeypatch):
    def fails(code):
        raise rx.ConvergenceError("no convergence")

    monkeypatch.setattr(bf, "run", fails)
    at = buffers_page({"buffer": "acetate", "total": "123"})
    assert "The script failed: ConvergenceError: no convergence" in at.error[0].value
    assert not charts(at)


# ── the fit to data page ─────────────────────────────────────────────────────

import fit_data as fd


def fit_page():
    at = start()
    return at.switch_page("fit_page.py").run()


def test_the_fit_page_shows_the_sample_before_a_fit():
    at = fit_page()
    assert not at.exception and not at.error
    assert at.title[0].value == "Fit to data"
    assert set(charts(at)) == {"The measurements"}
    assert all(shown for _, shown in described(at).values())
    assert at.main.code[0].value.strip() == fd.script(fd.Setup(), fd.sample()).strip()
    assert at.session_state["report_context"]["changed"] == "the sample data"


def test_fitting_the_sample_finds_the_true_values():
    at = fit_page()
    at.button(key="fit_run").click().run()
    assert not at.exception and not at.error
    assert set(charts(at)) == {"The measurements and the fit", "Residuals"}
    assert all(shown for _, shown in described(at).values())
    table = at.main.dataframe[0].value
    assert list(table["Value"]) == [p.label + (" (kJ/mol)" if n == "Ea" else "")
                                    for n, p in fd.PARAMETERS.items()]
    assert (table["Off by (standard errors)"] < 2).all()
    # A change to the inputs asks for the fit again.
    at.number_input(key="fit_value_Ea").set_value(60.0).run()
    assert "press Fit to fit again" in at.info[0].value
    assert set(charts(at)) == {"The measurements"}


def test_ea_needs_runs_at_more_than_one_temperature():
    at = fit_page()
    at.radio(key="fit_source").set_value("upload").run()
    at.session_state["fit_kept"]["upload"] = ("one.csv", "t,c\n0,100\n600,60\n1200,40\n2400,25\n")
    at.run()
    assert at.checkbox(key="fit_on_Ea").disabled
    assert "initial={\"log10_kf\": -0.5, \"log10_K\": 0}" in at.main.code[0].value
    assert at.session_state["report_context"]["changed"] == "an uploaded file of 4 measurements"


def test_a_malformed_upload_says_what_is_wrong():
    at = fit_page()
    at.radio(key="fit_source").set_value("upload").run()
    assert "Upload a CSV" in at.info[0].value
    at.session_state["fit_kept"]["upload"] = ("bad.csv", "t,c\n0,1\n5,lots\n")
    at.run()
    assert not at.exception
    assert at.error[0].value == "bad.csv cannot be fitted: Row 3 has \"lots\" for c, which is not a number."
    assert not charts(at)


def test_a_fit_that_fails_says_so():
    at = fit_page()
    at.radio(key="fit_source").set_value("upload").run()
    # Two measurements cannot fix three values.
    at.session_state["fit_kept"]["upload"] = ("short.csv", "t,c,T\n600,60,25\n600,40,45\n")
    at.run()
    at.button(key="fit_run").click().run()
    assert not at.exception
    assert at.error[0].value.startswith(
        "The fit failed: ValueError: 3 values cannot be fitted to 2 measurements")


def test_nothing_to_fit_says_so():
    at = fit_page()
    for name in fd.PARAMETERS:
        at.checkbox(key=f"fit_on_{name}").uncheck().run()
    assert at.warning[0].value == "Pick at least one value to fit."


def test_the_fit_inputs_outlast_a_visit_to_another_page():
    at = fit_page()
    at.number_input(key="fit_start_A").set_value(50.0).run()
    at.number_input(key="fit_low_Ea").set_value(10.0).run()
    at.switch_page("buffers_page.py").run()
    at.switch_page("fit_page.py").run()
    assert at.number_input(key="fit_start_A").value == 50.0
    assert at.number_input(key="fit_low_Ea").value == 10.0
    assert '"Ea": (10, inf)' in at.main.code[0].value
