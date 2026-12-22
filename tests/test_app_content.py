"""The content of the documentation app, checked without Streamlit.

The app's model equations page turns a reaction setup into its equations, a symbol
table, a LaTeX document and a Python script, from model_equations.py. These
tests go through every setup the page offers: the equations are well formed, each
symbol names an argument or attribute of the package and, in a column, a field the
solver reads, and the scripts run. test_app.py drives the pages themselves, which
needs Streamlit.
"""

import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import pytest

import numpy as np
import reactions as rx

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import model_equations as me

#: The solver's reaction model, in a checkout of the package: CI installs one, while an
#: install from PyPI or Git leaves it out.
CPP = Path(rx.__file__).resolve().parent.parent / "cpp" / "src" / "ThermodynamicReaction.cpp"


@lru_cache(maxsize=None)
def setups():
    return tuple(me.all_options())


@lru_cache(maxsize=None)
def distinct_sections():
    return tuple(dict.fromkeys(section for options in setups() for section in me.sections(options)))


def distinct_symbols():
    return tuple(dict.fromkeys(symbol for section in distinct_sections() for symbol in section.symbols))


def covering():
    """Each setting, reaction and mode, with each other choice varied from there one at a time."""
    found = {}
    for setting in me.SETTINGS:
        for reaction in me.choices("reaction", me.Options(setting=setting)):
            for mode in me.MODES:
                base = me.normalise(me.Options(setting=setting, reaction=reaction, mode=mode))
                found[base] = None
                for name in me.OPTION_NAMES[3:]:
                    for value in me.choices(name, base) or ():
                        found[me.normalise(replace(base, **{name: value}))] = None
    return list(found)


def balanced(tex):
    """Whether the braces of tex pair up, and its \\left with \\right, \\bigl with \\bigr
    and each \\begin with its \\end."""
    depth = 0
    for brace in re.findall(r"\\[{}]|[{}]", tex):
        if brace in "{}":
            depth += 1 if brace == "{" else -1
            if depth < 0:
                return False
    return (depth == 0
            and tex.count(r"\left") == tex.count(r"\right")
            and tex.count(r"\bigl") == tex.count(r"\bigr")
            and re.findall(r"\\begin\{(\w+)\}", tex) == re.findall(r"\\end\{(\w+)\}", tex))


def inline_math(text):
    """The $...$ pieces of a text, which has to pair its dollars and its backticks."""
    assert text.count("$") % 2 == 0, text
    assert text.count("`") % 2 == 0, text
    return text.split("$")[1::2]


def solver_fields(symbol):
    return [name for name in symbol.field.split(", ") if name]


def resolve(reference):
    """The object a symbol's Python reference names, and the argument it names, if any."""
    name, _, argument = reference.partition(":")
    first, *attributes = name.split(".")
    found = getattr(rx, first)
    for attribute in attributes:
        found = getattr(found, attribute)
    return found, argument


# ── the choices ──────────────────────────────────────────────────────────────

def test_every_setup_is_distinct_and_normalised():
    found = setups()
    assert len(set(found)) == len(found)
    assert all(me.normalise(options) == options for options in found)
    assert {options.setting for options in found} == set(me.SETTINGS)
    assert {options.reaction for options in found} == set(me.REACTIONS)


@pytest.mark.parametrize("given, expected", [
    (dict(setting="liquid", reaction="enzymatic"), dict(reaction="thermodynamic")),
    (dict(setting="bound", mode="equil"), dict(mode="kinetic")),
    (dict(setting="cross_phase", mode="equil"), dict(mode="kinetic")),
    (dict(setting="liquid", ionic_strength="fixed"), dict(ionic_strength="ideal")),
    (dict(setting="bound", activity="sit"), dict(activity="davies")),
    (dict(setting="batch", sections=True, heat_exchange=True),
     dict(sections=False, heat_exchange=False)),
    (dict(reaction="mass_action", mode="equil", equilibrium_constant="polynomial"),
     dict(mode="kinetic", equilibrium_constant="vant_hoff")),
    (dict(reaction="enzymatic", activity="sit", permittivity=False),
     dict(activity="davies", permittivity=True)),
])
def test_a_choice_that_does_not_apply_goes_back_to_its_default(given, expected):
    options = me.normalise(me.Options(**given))
    assert {name: getattr(options, name) for name in expected} == expected


def test_the_column_settings_leave_out_what_the_bridge_refuses():
    K, kf = rx.EquilibriumConstant(4.0), rx.RateConstantFixed(1.0)

    def model(reaction, **kwargs):
        return rx.ReactionModel([rx.Component("A"), rx.Component("B")], [reaction], **kwargs)

    kinetic = rx.ThermodynamicReaction("A <-> B", mode="kinetic", equilibrium_constant=K,
                                       rate_constant=kf)
    with pytest.raises(NotImplementedError, match="IonicStrengthFixed"):
        rx.to_simulator_reaction(model(kinetic, ionic_strength=rx.IonicStrengthFixed(150.0)))
    equil = rx.ThermodynamicReaction("A <-> B", mode="equil", equilibrium_constant=K)
    with pytest.raises(ValueError, match="mode='equil'"):
        rx.to_simulator_reaction(model(equil), bound=["A", "B"])
    mass_action = rx.MassActionReaction("A <-> B", kf=kf, kr=rx.RateConstantFixed(0.25))
    with pytest.raises(ValueError, match="ActivityCoefficientIdeal"):
        rx.to_simulator_reaction(model(mass_action,
                                       activity_coefficient=rx.ActivityCoefficientDavies()))

    columns = [options for options in setups() if options.column]
    assert {options.reaction for options in columns} == {"thermodynamic", "mass_action"}
    assert {options.ionic_strength_model for options in columns} == {None, "ideal", "background"}
    assert all(options.kinetic for options in columns if options.setting != "liquid")
    assert all(options.activity_model == "ideal" for options in columns
               if options.reaction == "mass_action")


def test_a_mass_action_column_writes_the_constants_of_its_thermodynamic_twin():
    # The script makes kf and kr in concentrations from the k_f and K of its reaction, and
    # the bridge takes them back to activities, so the solver reads the constants that the
    # ThermodynamicReaction with that k_f and K gives it, for any orders of the reaction.
    twins = [options for options in setups() if options.column and options.reaction ==
             "mass_action" and options.rate_constant == "fixed" and not options.sections]
    assert {options.setting for options in twins} == set(me.COLUMN)
    for options in twins:
        twin = me.normalise(replace(options, reaction="thermodynamic", mode="kinetic",
                                    equilibrium_constant="fixed"))
        mass, thermodynamic = (me.run_script(me.python_script(o), main=False)[0]["group"]
                               for o in (options, twin))
        for name in ("THERMO_KFWD", "THERMO_KEQ"):
            np.testing.assert_allclose(mass[name], thermodynamic[name], rtol=1e-5, err_msg=name)


# ── the equations ────────────────────────────────────────────────────────────

def test_the_equations_are_well_formed():
    for section in distinct_sections():
        for equation in section.equations:
            assert balanced(equation), equation
        for text in (section.text, section.after):
            for piece in inline_math(text):
                assert balanced(piece), piece
    for symbol in distinct_symbols():
        assert balanced(symbol.tex) and balanced(symbol.unit), symbol
        for piece in inline_math(symbol.meaning):
            assert balanced(piece), piece


def test_each_symbol_names_an_argument_or_attribute_of_the_package():
    named = [symbol for symbol in distinct_symbols() if symbol.python]
    assert len(named) > 50
    for symbol in named:
        found, argument = resolve(symbol.python)
        if argument:
            assert argument in inspect.signature(found).parameters, symbol.python


@pytest.mark.skipif(not CPP.exists() and not os.environ.get("CI"),
                    reason="needs a checkout of thermodynamic-reactions, installed with pip -e")
def test_each_solver_field_is_one_the_solver_reads():
    source = CPP.read_text(encoding="utf-8")
    named = {name for symbol in distinct_symbols() for name in solver_fields(symbol)}
    assert len(named) > 15
    for name in named:
        assert f'"{name}"' in source, name


def test_a_column_script_writes_every_field_its_symbols_name():
    for options in (options for options in setups() if options.column):
        namespace, _, _ = me.run_script(me.python_script(options), main=False)
        written = me.solver_fields(namespace["group"])
        named = {name for symbol in me.symbols(options) for name in solver_fields(symbol)}
        assert named <= written, (options, named - written)


def test_the_symbol_table_has_a_row_for_each_symbol():
    for options in covering():
        table = me.symbol_table(options).splitlines()
        assert len(table) == 2 + len(me.symbols(options))
        columns = (5 if options.column else 4) + 1   # and Used in
        assert all(row.count(" | ") == columns - 1 for row in table[:1] + table[2:])


# ── the scripts ──────────────────────────────────────────────────────────────

def test_every_script_fits_in_100_columns():
    for options in setups():
        for line in me.python_script(options).splitlines():
            assert len(line) <= 100, (options, line)


def test_the_scripts_run_and_print_their_results():
    for options in covering():
        _, printed, _ = me.run_script(me.python_script(options))
        if options.column:
            assert printed.startswith("['"), options
            assert '"TYPE": "THERMODYNAMIC_REACTION"' in printed, options
        else:
            assert "mol/m³" in printed, options
        if options.setting == "energy_balance":
            assert re.search(r"T 29\d\.\d+ K", printed), (options, printed)


@pytest.mark.parametrize("activity", list(me.ACTIVITIES))
def test_a_kinetic_batch_comes_to_rest_where_the_equilibrium_script_does(activity):
    kinetic, _, _ = me.run_script(me.python_script(me.Options(activity=activity)))
    equil, _, _ = me.run_script(me.python_script(me.Options(activity=activity, mode="equil")))
    model, result = kinetic["model"], kinetic["result"]
    for name in ("HAc", "Ac-", "H+"):
        assert result.y[model.species_index[name], -1] == pytest.approx(equil["c"][name], rel=1e-6)


def test_a_script_reports_the_warnings_of_the_package():
    # Without a permittivity the activity model keeps its 25 °C coefficients, and says
    # so once the temperature programme takes the batch 20 K away from it
    options = me.Options(permittivity=False, programme=True)
    _, _, warnings = me.run_script(me.python_script(options))
    assert warnings and all(isinstance(message, str) for message in warnings)
    assert len(set(warnings)) == len(warnings)


# ── the LaTeX download ───────────────────────────────────────────────────────

def test_the_latex_is_ascii_but_for_a_few_letters():
    for options in covering():
        assert set(me.latex_document(options)) - set(map(chr, range(128))) <= set("°ü…")


def combined_latex():
    """One LaTeX document with every distinct section of every setup's document, and
    a single symbol table with every distinct row, so that one run compiles them all."""
    preamble = table_head = table_tail = ""
    chunks, rows = {}, {}
    for options in setups():
        head, body = me.latex_document(options).split(r"\maketitle", 1)
        preamble = head + r"\maketitle"
        first, *parts = body.rsplit(r"\end{document}", 1)[0].split(r"\section*{")
        chunks.setdefault(first, None)
        for part in (r"\section*{" + part for part in parts):
            if part.startswith(r"\section*{Symbols}"):
                start, rest = part.split("\\endhead\n", 1)
                table, end = rest.split(r"\bottomrule", 1)
                table_head, table_tail = start + "\\endhead\n", r"\bottomrule" + end
                rows.update(dict.fromkeys(table.splitlines()))
            else:
                chunks.setdefault(part, None)
    table = table_head + "\n".join(rows) + "\n" + table_tail
    return "\n".join([preamble, *chunks, table, r"\end{document}", ""])


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not found")
def test_every_part_of_the_latex_documents_compiles_within_the_margins(tmp_path):
    (tmp_path / "all.tex").write_text(combined_latex(), encoding="utf-8")
    result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "all.tex"],
                            cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-3000:]
    log = (tmp_path / "all.log").read_text(encoding="latin-1")
    assert re.findall(r"Overfull \\hbox.*", log) == []


# ── the setup in an address ──────────────────────────────────────────────────

def test_every_setup_comes_back_from_its_address():
    for options in setups():
        query = me.to_query(options)
        assert all(isinstance(value, str) for value in query.values())
        assert me.normalise(me.Options(**me.from_query(query))) == options


def test_the_default_setup_has_an_address_without_a_query():
    assert me.to_query(me.Options()) == {}


def test_an_address_names_only_the_choices_that_differ_from_the_defaults():
    options = me.normalise(me.Options(setting="liquid", sections=True))
    assert me.to_query(options) == {"setting": "liquid", "sections": "yes"}


def test_an_address_with_unknown_names_or_values_opens_what_it_can():
    assert me.from_query({"setting": "liquid", "mode": "sideways", "colour": "red",
                          "programme": "maybe", "sections": "no"}) == {"setting": "liquid",
                                                                       "sections": False}


def test_each_example_is_a_distinct_setup_the_page_offers():
    examples = list(me.EXAMPLES.values())
    assert all(me.normalise(options) == options for options in examples)
    assert len(set(examples)) == len(examples)
    assert me.Options() in examples


# ── the results of a batch run ───────────────────────────────────────────────

@pytest.mark.parametrize("name", [name for name, options in me.EXAMPLES.items()
                                  if not options.column])
def test_a_batch_run_gives_the_series_that_change(name):
    options = me.EXAMPLES[name]
    namespace, _, _ = me.run_script(me.python_script(options))
    found = me.series(namespace)
    assert found.concentrations and "H2O" not in found.concentrations
    assert all(len(values) == len(found.t) for values in found.concentrations.values())
    changes = options.programme or options.setting == "energy_balance"
    assert (found.temperature is not None) == changes


def test_a_column_script_gives_no_series():
    options = me.EXAMPLES["Column, a temperature per section"]
    namespace, _, _ = me.run_script(me.python_script(options), main=False)
    assert me.series(namespace) is None


# ── the conditions of a batch run ────────────────────────────────────────────

CHANGED = me.Conditions(concentration=50.0, salt=20.0, pH=6.0, t_end=5.0, T=310.15)


@pytest.mark.parametrize("name", [name for name, options in me.EXAMPLES.items()
                                  if not options.column])
def test_a_batch_script_runs_at_the_conditions_it_is_given(name):
    options = me.EXAMPLES[name]
    script = me.python_script(options, CHANGED)
    namespace, _, _ = me.run_script(script)
    result, model = namespace["result"], namespace["model"]
    assert result.t[-1] == pytest.approx(CHANGED.t_end)
    # An equilibrium reaction starts at equilibrium: what it conserves is the total
    pair = ("S", "P") if options.reaction == "enzymatic" else ("HAc", "Ac-")
    total = sum(result.y[model.species_index[name], 0] for name in pair)
    assert total == pytest.approx(CHANGED.concentration)
    assert result.y[model.species_index["Na+"], 0] == pytest.approx(CHANGED.salt)
    if options.kinetic:
        assert result.y[model.species_index["H+"], 0] == pytest.approx(10 ** (3 - CHANGED.pH))
    assert result["T"][0] == pytest.approx(CHANGED.T)


def test_the_default_conditions_give_the_default_script():
    for options in me.EXAMPLES.values():
        assert me.python_script(options) == me.python_script(options, me.conditions(options))


def test_a_temperature_programme_says_how_far_it_takes_the_run():
    options = me.Options(reaction="enzymatic", programme=True)
    assert "120 K over the run" in me.python_script(options)
    assert "10 K over the run" in me.python_script(options, replace(me.conditions(options),
                                                                    t_end=5.0))


@pytest.mark.parametrize("name", list(me.CONDITION_LIMITS))
def test_each_default_condition_lies_in_the_range_the_page_offers(name):
    low, high = me.CONDITION_LIMITS[name]
    for options in me.EXAMPLES.values():
        assert low <= getattr(me.conditions(options), name) <= high


def test_the_script_writes_the_proton_concentration_of_a_ph():
    assert me._proton_code(7.0) == "1e-4"
    assert me._proton_code(3.0) == "1e0"
    assert float(me._proton_code(7.5)) == pytest.approx(10 ** -4.5, rel=1e-3)


# ── the laws drawn next to the equations ─────────────────────────────────────

def test_a_setup_plots_the_laws_it_uses_under_their_sections():
    for options in covering():
        o = me.normalise(options)
        found = me.laws(o)
        assert set(found) <= {section.title for section in me.sections(o)}, o
        kinds = {law.title for law in found.values()}
        assert ("Activity coefficients by ionic strength" in kinds) == (o.activity_model != "ideal")
        assert ("Equilibrium constant by temperature" in kinds) == o.has_equilibrium_constant
        assert ("Rate constant by temperature" in kinds) == o.has_rate_constant


def test_the_sections_with_a_law_are_known_without_drawing_it():
    for options in me.all_options():
        assert me.law_sections(options) == list(me.laws(options)), options


def law(options, title, charge=1):
    """The chart of a setup's law with the given title."""
    return next(law for law in me.laws(options, charge).values() if law.title == title)


def curve(law, model):
    return {x: value for x, label, value in law.rows if label == model}


@pytest.mark.parametrize("form", list(me.EQUILIBRIUM_CONSTANTS))
def test_the_equilibrium_constant_drawn_is_the_one_the_script_builds(form):
    options = me.Options(equilibrium_constant=form)
    namespace, _, _ = me.run_script(me.python_script(options), main=False)
    drawn = law(options, "Equilibrium constant by temperature")
    assert drawn.chosen == me.EQUILIBRIUM_CONSTANTS[form]
    for x, value in curve(drawn, drawn.chosen).items():
        assert value == pytest.approx(namespace["K"].K(x + 273.15), rel=1e-12)
    # Every form is fitted to the same example, so they meet at 25 °C.
    for model in me.EQUILIBRIUM_CONSTANTS.values():
        assert curve(drawn, model)[25.0] == pytest.approx(me.ACID.K, rel=1e-2)


@pytest.mark.parametrize("reaction", ["thermodynamic", "mass_action"])
@pytest.mark.parametrize("form", list(me.RATE_CONSTANTS))
def test_the_rate_constant_drawn_is_the_one_the_script_builds(reaction, form):
    options = me.Options(reaction=reaction, rate_constant=form)
    namespace, _, _ = me.run_script(me.python_script(options), main=False)
    drawn = law(options, "Rate constant by temperature")
    assert drawn.chosen == me.RATE_CONSTANTS[form]
    for x, value in curve(drawn, drawn.chosen).items():
        assert value == pytest.approx(namespace["kf"].kf(x + 273.15), rel=1e-12)


def test_the_activity_coefficients_fall_with_ionic_strength_and_charge():
    options = me.Options(activity="debye_huckel")
    one = law(options, "Activity coefficients by ionic strength")
    two = law(options, "Activity coefficients by ionic strength", charge=2)
    assert one.chosen == "Extended Debye-Hückel" and one.limit == 0.1
    assert set(curve(one, "Ideal").values()) == {1.0}
    for model in ("Extended Debye-Hückel", "Davies", "SIT"):
        assert curve(one, model)[0.0] == 1.0
        assert curve(two, model)[0.1] < curve(one, model)[0.1] < 1.0
    # Davies at 0.5 mol/L for a monovalent ion, log γ = -0.509 (√I/(1+√I) - 0.3 I)
    root = 0.5 ** 0.5
    assert curve(one, "Davies")[0.5] == pytest.approx(10 ** (-0.509 * (root / (1 + root) - 0.15)))
    assert "+2" in two.y


# ── runs kept to compare ─────────────────────────────────────────────────────

def test_a_run_is_named_by_what_sets_it_apart():
    options = me.Options()
    example = me.conditions(options)
    assert me.run_label(options, example) == "The example"
    assert me.run_label(options, replace(example, pH=5.0, T=308.15)) == "pH 5, 35 °C"
    enzyme = me.Options(reaction="enzymatic", ph_dependent=True)
    assert me.run_label(enzyme, me.conditions(enzyme)) == "EnzymaticReaction, pH-dependent"
    sit = me.Options(activity="sit", permittivity=False)
    assert (me.run_label(sit, replace(me.conditions(sit), salt=500.0))
            == "SIT, no permittivity of water, NaCl 500 mol/m³")


def test_the_csv_of_several_runs_names_the_run_of_each_row():
    import csv
    one = me.Series(np.array([0.0, 1.0]), {"A": np.array([2.0, 1.0])}, None)
    two = me.Series(np.array([0.0, 2.0, 4.0]), {"B": np.array([0.0, 1.0, 1.5])},
                    np.array([298.15, 300.0, 301.0]))
    alone = list(csv.reader(me.results_csv({"This run": one}).splitlines()))
    assert alone == [["t / s", "A / (mol/m³)"], ["0.0", "2.0"], ["1.0", "1.0"]]
    rows = list(csv.reader(me.results_csv({"This run": one, "pH 5": two}).splitlines()))
    assert rows[0] == ["run", "t / s", "A / (mol/m³)", "B / (mol/m³)", "T / K"]
    assert rows[1] == ["This run", "0.0", "2.0", "", ""]
    assert rows[-1] == ["pH 5", "4.0", "", "1.5", "301.0"]
    assert len(rows) == 1 + 2 + 3


# ── a condition swept over a range ───────────────────────────────────────────

def test_a_sweep_spaces_its_values_evenly():
    assert me.sweep_values(4.0, 10.0, 4) == [4.0, 6.0, 8.0, 10.0]
    assert me.sweep_values(278.15, 338.15, 3) == [278.15, 308.15, 338.15]
    for name, (low, high) in me.SWEEP_RANGES.items():
        limit_low, limit_high = me.CONDITION_LIMITS[name]
        assert limit_low <= low < high <= limit_high, name


def test_the_species_of_a_reaction_come_from_its_equation():
    assert me.reaction_species(me.Options()) == ["HAc", "Ac-", "H+"]
    assert me.reaction_species(me.Options(reaction="enzymatic")) == ["S", "P"]
    assert me.reaction_species(me.Options(setting="cross_phase")) == ["Ca2+", "RNa", "R2Ca", "Na+"]


def test_each_point_of_a_sweep_changes_only_its_condition():
    options = me.Options()
    run = me.conditions(options)
    scripts = me.sweep_scripts(options, run, "salt", [0.0, 500.0])
    assert [value for value, _ in scripts] == [0.0, 500.0]
    assert scripts[1][1] == me.python_script(options, replace(run, salt=500.0))
    assert scripts[0][1] != scripts[1][1]


@pytest.mark.parametrize("options", [me.Options(), me.Options(mode="equil"),
                                     me.Options(reaction="enzymatic")],
                         ids=["simulated", "solved", "enzyme"])
def test_the_end_of_a_run_is_its_last_point_or_the_state_it_solved_for(options):
    names = me.reaction_species(options)
    namespace, _, _ = me.run_script(me.python_script(options))
    found = me.final_concentrations(namespace, names)
    assert list(found) == names and all(value >= 0 for value in found.values())
    if options.mode == "equil":
        assert found["HAc"] == pytest.approx(float(namespace["c"]["HAc"]))
    else:
        series = me.series(namespace)
        assert found[names[0]] == pytest.approx(series.concentrations[names[0]][-1])


def test_the_csv_of_a_sweep_has_a_row_for_each_value():
    import csv
    rows = [(4.0, {"S": 9.0, "P": 1.0}), (7.0, {"S": 0.5, "P": 9.5})]
    table = list(csv.reader(me.sweep_csv("pH at the start", rows).splitlines()))
    assert table == [["pH at the start", "S / (mol/m³)", "P / (mol/m³)"],
                     ["4.0", "9.0", "1.0"], ["7.0", "0.5", "9.5"]]
    assert me.sweep_csv("pH", []) == "pH\n"


# ── the script as a notebook ─────────────────────────────────────────────────

def code_cells(document):
    return ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]


def test_a_notebook_is_valid_nbformat():
    nbformat = pytest.importorskip("nbformat")
    for options in [me.Options(), me.Options(mode="equil"), me.Options(setting="liquid"),
                    me.Options(reaction="enzymatic", ph_dependent=True)]:
        nbformat.validate(nbformat.reads(me.notebook(options), as_version=4))


def test_a_notebook_holds_the_script_and_nothing_else():
    """Its code, put together, is the script's without the docstring and the main guard,
    for every setup: so it runs as the script does."""
    for options in covering():
        document = json.loads(me.notebook(options))
        code = code_cells(document)
        script = me.python_script(options)
        if "result = " in code[-2]:   # a simulation ends with a plot
            assert code[-1].startswith("import matplotlib.pyplot as plt"), options
            code = code[:-1]
        body, main = script.split('\nif __name__ == "__main__":\n')
        assert "\n\n".join(code[:-1]) in body.replace("\n\n\n", "\n\n"), options
        assert code[-1] == textwrap.dedent(main).strip(), options


@pytest.mark.parametrize("options", [me.Options(), me.Options(mode="equil"),
                                     me.Options(reaction="enzymatic", ph_dependent=True)],
                         ids=["simulated", "solved", "enzyme"])
def test_a_notebook_runs_top_to_bottom_to_the_results_of_its_script(options):
    run = replace(me.conditions(options), pH=6.0)
    code = [cell for cell in code_cells(json.loads(me.notebook(options, run)))
            if "matplotlib" not in cell]
    namespace = {}
    exec(compile("\n\n".join(code), "reaction_model.ipynb", "exec"), namespace)
    script, _, _ = me.run_script(me.python_script(options, run))
    names = me.reaction_species(options)
    assert (me.final_concentrations(namespace, names)
            == pytest.approx(me.final_concentrations(script, names), rel=1e-9))


def test_a_notebook_links_to_its_setup_and_says_what_it_needs():
    link = "https://example.org/app/?mode=equil"
    document = json.loads(me.notebook(me.Options(mode="equil"), link=link))
    intro = "".join(document["cells"][0]["source"])
    assert f"]({link})" in intro
    assert "pip install git+" in intro and "matplotlib" not in intro
    simulated = "".join(json.loads(me.notebook(me.Options()))["cells"][0]["source"])
    assert "matplotlib" in simulated and "](" not in simulated


# ── charts in words ──────────────────────────────────────────────────────────

def test_a_change_says_whether_a_quantity_rises_falls_or_stays():
    assert me.change("A", [1.0, 2.5], "mol/m³", "over 10 s") == "A rises from 1 to 2.5 mol/m³ over 10 s"
    assert me.change("A", [100.0, 98.31]) == "A falls from 100 to 98.3"
    assert me.change("A", [4.0, 4.0001]) == "A stays at 4"


def test_a_run_and_its_temperature_in_a_sentence():
    found = me.Series(np.array([0.0, 5.0, 10.0]),
                      {"HAc": np.array([100.0, 99.0, 98.3]), "Ac-": np.array([0.0, 1.0, 1.7])},
                      np.array([298.15, 308.15, 318.15]))
    assert (me.run_summary(found) == "HAc falls from 100 to 98.3 mol/m³; "
                                     "Ac- rises from 0 to 1.7 mol/m³, over 10 s.")
    assert me.temperature_summary(found) == "The temperature rises from 25 to 45 °C over 10 s."
    assert me.run_summary(replace(found, concentrations={})) == "No concentration changes over 10 s."


def test_a_sweep_in_a_sentence():
    rows = [(4.0, {"P": 1.0}), (7.0, {"P": 9.5}), (10.0, {"P": 0.6})]
    assert (me.sweep_summary("pH at the start", rows) ==
            "As pH at the start goes from 4 to 10: P ends highest, 9.5 mol/m³, at 7, and "
            "lowest, 0.6 mol/m³, at 10.")
    assert "at 288 K" in me.sweep_summary("Temperature at the start / K",
                                          [(288.15, {"P": 2.0}), (298.15, {"P": 1.0})])
    assert me.sweep_summary("pH", []) == "The sweep has no points."


def test_each_law_in_a_sentence_and_a_table():
    for options in covering():
        for drawn in me.laws(options).values():
            summary = me.law_summary(drawn)
            assert summary.startswith(f"{drawn.chosen}: the "), summary
            table = me.law_table(drawn)
            assert list(table)[0] == drawn.x
            assert set(table) - {drawn.x} == {model for _, model, _ in drawn.rows}
            assert len({len(column) for column in table.values()}) == 1
    davies = law(me.Options(), "Activity coefficients by ionic strength")
    assert me.law_summary(davies) == ("Davies: the activity coefficient of an ion of charge +1 "
                                      "falls from 1 to 0.791 as ionic strength goes from 0 to "
                                      "1 mol/L.")
    arrhenius = law(me.Options(), "Rate constant by temperature")
    assert "mol/(m³ s) as temperature goes from 5 to 65 °C" in me.law_summary(arrhenius)


# ── the constants of the reaction ────────────────────────────────────────────

def test_the_example_constants_give_the_example_script():
    for options in covering():
        assert me.python_script(options, constants=me.constants(options)) == me.python_script(options)


def test_a_setup_offers_the_constants_its_script_uses():
    for options in covering():
        example = me.constants(options)
        shown = me.shown_constants(options, example)
        assert me.from_shown(options, shown) == example, options
        script = me.python_script(options)
        for name, value in shown.items():
            field = me.CONSTANT_INPUTS[name]
            other = field.high if value != field.high else field.low
            changed = me.from_shown(options, shown | {name: other})
            assert me.python_script(options, constants=changed) != script, (options, name)
            assert field.low <= value <= field.high, (options, name)
    assert list(me.shown_constants(me.Options(), me.constants(me.Options()))) == ["pKa", "dH", "kf", "Ea"]
    enzyme = me.Options(reaction="enzymatic", rate_law="hill", ph_dependent=True)
    assert list(me.shown_constants(enzyme, me.constants(enzyme))) == ["Vmax", "Km", "n", "pKa1", "pKa2"]


def test_a_changed_pka_reaches_the_script_the_laws_and_the_label():
    options = me.Options()
    changed = me.from_shown(options, me.shown_constants(options, me.constants(options)) | {"pKa": 5.2})
    assert changed.K == pytest.approx(10 ** -5.2)
    script = me.python_script(options, constants=changed)
    assert "K(T_REF) = 10**-5.2" in script and "rx.pKa(5.2, dH=dH)" in script
    drawn = law(options, "Equilibrium constant by temperature")
    moved = next(law for law in me.laws(options, constants=changed).values()
                 if law.title == drawn.title)
    assert curve(moved, moved.chosen)[25.0] == pytest.approx(10 ** -5.2)
    assert me.run_label(options, me.conditions(options), changed) == "pKa 5.2"
    assert me.run_label(options, me.conditions(options), me.constants(options)) == "The example"
    assert "10**-5.2" in me.notebook(options, constants=changed)
    run = me.conditions(options)
    assert all("10**-5.2" in script for _, script in
               me.sweep_scripts(options, run, "pH", [5.0, 6.0], changed))


def test_a_faster_enzyme_converts_more():
    options = me.Options(reaction="enzymatic")
    example = me.constants(options)
    faster = replace(example, Vmax=2.0)
    names = me.reaction_species(options)
    slow, _, _ = me.run_script(me.python_script(options))
    fast, _, _ = me.run_script(me.python_script(options, constants=faster))
    assert "Vmax=2.0, Km=2.0" in me.python_script(options, constants=faster)
    assert (me.final_concentrations(fast, names)["P"]
            > me.final_concentrations(slow, names)["P"])


@pytest.mark.parametrize("options", [
    me.Options(), me.Options(mode="equil"), me.Options(reaction="mass_action"),
    me.Options(reaction="enzymatic", rate_law="hill", ph_dependent=True, setting="energy_balance"),
], ids=["kinetic", "equil", "mass_action", "enzyme"])
def test_a_run_finishes_with_each_constant_at_either_end_of_its_range(options):
    shown = me.shown_constants(options, me.constants(options))
    for name in shown:
        field = me.CONSTANT_INPUTS[name]
        for value in (field.low, field.high):
            constants = me.from_shown(options, shown | {name: value})
            me.run_script(me.python_script(options, constants=constants))


# ── equation numbers ─────────────────────────────────────────────────────────

def test_the_equations_of_a_setup_count_from_one_in_page_order():
    for options in covering():
        found = me.numbered(options)
        assert [section for section, _ in found] == me.sections(options)
        numbers = [n for section, ns in found for n in ns]
        assert numbers == list(range(1, len(numbers) + 1)), options
        assert all(len(ns) == len(section.equations) for section, ns in found)


def test_a_reference_to_another_equation_names_its_number():
    for options in covering():
        for section, _ in me.numbered(options):
            assert "[eq:" not in section.text + section.after, (options, section.title)
    options = me.Options(setting="energy_balance")
    found = dict((section.title, numbers) for section, numbers in me.numbered(options))
    balances = me.sections(options)[0]
    assert balances.after == ("The temperature follows the energy balance below, "
                              f"equation ({found['Energy balance'][0]}).")


def test_each_symbol_is_used_in_the_equations_of_the_sections_that_declare_it():
    for options in covering():
        where = me.used_in(options)
        assert set(where) == {symbol.tex for symbol in me.symbols(options)}
        for symbol in me.symbols(options):
            expected = sorted({n for section, numbers in me.numbered(options)
                               if symbol.tex in {s.tex for s in section.symbols}
                               for n in numbers})
            assert sorted(where[symbol.tex]) == expected, (options, symbol.tex)
            assert expected, (options, symbol.tex)


def test_equation_numbers_read_as_a_list_with_ranges():
    assert me.numbers_text([3]) == "(3)"
    assert me.numbers_text([1, 2]) == "(1), (2)"
    assert me.numbers_text([7, 1, 2, 3, 5]) == "(1)–(3), (5), (7)"
    assert me.tagged("a = b", 4) == r"a = b \tag{4}"


def test_the_latex_numbers_each_equation_as_the_page_does():
    for options in covering():
        document = me.latex_document(options)
        assert r"\begin{equation*}" not in document
        total = sum(len(section.equations) for section in me.sections(options))
        assert document.count(r"\begin{equation}") == total
        assert re.findall(r"\\label\{eq:(\d+)\}", document) == [str(n) for n in range(1, total + 1)]
        assert "& Used in" in document


# ── the unit concentrations show in ──────────────────────────────────────────

def test_a_concentration_converts_to_each_unit_and_back_exactly():
    assert me.in_unit(100.0, "mol/L") == 0.1 and me.from_unit(0.1, "mol/L") == 100.0
    assert me.in_unit(100.0, "mmol/L") == 100.0
    for unit in me.UNITS:
        for value in (0.001, 0.37, 100.0, 1999.9):
            assert me.from_unit(me.in_unit(value, unit), unit) == value, (unit, value)


def test_tables_csvs_and_summaries_follow_the_unit():
    import csv
    found = me.Series(np.array([0.0, 10.0]), {"HAc": np.array([100.0, 98.3])}, None)
    assert me.run_summary(found, "mol/L") == "HAc falls from 0.1 to 0.0983 mol/L, over 10 s."
    rows = list(csv.reader(me.results_csv({"This run": found}, "mol/L").splitlines()))
    assert rows[0] == ["t / s", "HAc / (mol/L)"] and float(rows[1][1]) == pytest.approx(0.1)
    swept = [(50.0, {"P": 9.0}), (100.0, {"P": 4.0})]
    shown = me.shown_sweep(swept, "mol/L", concentration=True)
    assert shown == [(0.05, {"P": 0.009}), (0.1, {"P": 0.004})]
    assert me.shown_sweep(swept, "mol/L", concentration=False)[0][0] == 50.0
    assert me.sweep_csv("Substrate / (mol/L)", shown, "mol/L").splitlines()[0] == \
        "Substrate / (mol/L),P / (mol/L)"
    assert "ends highest, 0.009 mol/L, at 0.05 mol/L" in me.sweep_summary(
        "Substrate / (mol/L)", shown, "mol/L")


def test_the_script_stays_in_mol_per_cubic_metre_and_says_so():
    options = me.Options()
    plain = me.python_script(options)
    noted = me.python_script(options, unit="mol/L")
    assert "showed concentrations in mol/L" in noted and "showed concentrations" not in plain
    # Only the docstring changes: the code is the same.
    assert noted.split('"""', 2)[2] == plain.split('"""', 2)[2]
    assert "showed concentrations in mol/L" in me.notebook(options, unit="mol/L")
    run = replace(me.conditions(options), salt=500.0)
    assert me.run_label(options, run, unit="mol/L") == "NaCl 0.5 mol/L"
