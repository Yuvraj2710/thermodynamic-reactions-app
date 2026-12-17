"""The model equations page: pick a reaction setup in the sidebar and read its equations.

The content comes from model_equations, which the tests check without Streamlit.

The package, pandas and Altair take a while to import in the browser, so the page
imports them where it first needs them, after it has shown its first equations.
"""

import io
import time
from dataclasses import asdict, fields
from typing import TYPE_CHECKING
from urllib.parse import urlencode

import streamlit as st

import model_equations as me

if TYPE_CHECKING:
    import pandas as pd

# The sidebar under its headings. The choices for an option depend only on those above it.
SIDEBAR = (
    ("Setting", ("setting", "programme", "heat_exchange", "sections")),
    ("Reaction", ("reaction", "mode", "rate_law", "ph_dependent")),
    ("Temperature dependence", ("equilibrium_constant", "rate_constant")),
    ("Activities", ("activity", "permittivity", "ionic_strength")),
)
LABELS = {
    "setting": "Where the reaction runs",
    "programme": "Temperature programme",
    "heat_exchange": "Heat exchange with the surroundings",
    "sections": "A temperature for each section",
    "reaction": "Reaction",
    "mode": "Mode",
    "rate_law": "Rate law",
    "ph_dependent": "Depends on pH",
    "equilibrium_constant": "Equilibrium constant",
    "rate_constant": "Rate constant",
    "activity": "Activity coefficients",
    "permittivity": "Follow the permittivity of water",
    "ionic_strength": "Ionic strength",
}
HELP = {
    "setting": "A batch is simulated by the package itself. In a column the solver carries "
               "the transport, and the package writes the reaction group it reads.",
    "programme": "Let the temperature rise during the run.",
    "heat_exchange": "Exchange heat with a bath or jacket, rather than run adiabatically.",
    "sections": "Give the column a temperature for each section of the simulation.",
    "reaction": "A column setting covers ThermodynamicReaction, the rate law the solver's "
                "reaction model has.",
    "mode": "A kinetic reaction runs at its rate; an equilibrium reaction holds its "
            "equilibrium at every moment. A reaction with bound states is kinetic only.",
    "ph_dependent": "Scale the rate by the active fraction of an enzyme with two ionisable "
                    "groups.",
    "permittivity": "Let the coefficients follow the permittivity of water with temperature, "
                    "rather than keep their values at 25 °C.",
    "ionic_strength": "A column takes no fixed ionic strength: the solver always adds the "
                      "composition to the background.",
}


def _remember(name: str) -> None:
    """Keep the visitor's choice, so that it comes back when a setting that rules it out goes."""
    st.session_state["setup"][name] = st.session_state[f"option_{name}"]


def _option(name: str, allowed: dict, values: dict):
    key = f"option_{name}"
    wanted = st.session_state["setup"].get(name, getattr(me.Options(), name))
    st.session_state[key] = wanted if wanted in allowed else next(iter(allowed))
    label = LABELS[name]
    if name == "rate_constant" and values["reaction"] == "mass_action":
        label = "Rate constants"
    common = dict(key=key, help=HELP.get(name), on_change=_remember, args=(name,))
    if allowed is me.BOOLEAN:
        return st.sidebar.toggle(label, **common)
    return st.sidebar.selectbox(label, list(allowed), format_func=allowed.get,
                                disabled=len(allowed) == 1, **common)


def _load_example() -> None:
    """Start from the example picked, and clear the pick: the menu names no setup the
    visitor has since changed."""
    st.session_state["setup"] = asdict(me.EXAMPLES[st.session_state["example"]])
    st.session_state["example"] = None


def _reset() -> None:
    st.session_state["setup"] = {}


def start_from() -> None:
    """The top of the sidebar: an example to start from, and a way back to the defaults."""
    st.sidebar.selectbox("Start from an example", list(me.EXAMPLES), index=None,
                         placeholder="Pick an example setup", key="example",
                         on_change=_load_example)
    current = me.normalise(me.Options(**st.session_state["setup"]))
    st.sidebar.button("Reset to defaults", icon=":material/restart_alt:", key="reset_setup",
                      on_click=_reset, disabled=current == me.Options(),
                      width="stretch")


def setup() -> me.Options:
    """The setup the sidebar picks, with an option shown only where it applies. A visit
    starts at the setup its address names, and the address follows the sidebar."""
    if "setup" not in st.session_state:
        st.session_state["setup"] = me.from_query(st.query_params.to_dict())
    start_from()
    defaults = me.Options()
    values: dict = {}
    for heading, names in SIDEBAR:
        shown = False
        for name in names:
            allowed = me.choices(name, me.Options(**values))
            if allowed is None:
                values[name] = getattr(defaults, name)
                continue
            if not shown:
                st.sidebar.subheader(heading)
                shown = True
            values[name] = _option(name, allowed, values)
    options = me.normalise(me.Options(**values))
    query = address_query(options)
    if st.query_params.to_dict() != query:
        st.query_params.from_dict(query)
    return options


def current_unit() -> str:
    """The unit concentrations show in: a visit starts at the one its address names,
    and keeps the visitor's choice from page to page."""
    if "unit_choice" not in st.session_state:
        asked = st.query_params.get("unit")
        st.session_state["unit_choice"] = asked if asked in me.UNITS else me.DEFAULT_UNIT
    return st.session_state["unit_choice"]


def address_query(options: me.Options) -> dict[str, str]:
    """The query of the page's address: the setup, and the unit unless it is the default."""
    query = me.to_query(options)
    if current_unit() != me.DEFAULT_UNIT:
        query["unit"] = current_unit()
    return query


def _concentration_keys() -> list[str]:
    """The session keys of every input that holds a concentration, in the unit shown."""
    return ([f"run_{kind}_{name}" for kind in ("acid", "enzyme") for name in me.CONCENTRATIONS]
            + [f"sweep_{name}_{end}" for name in me.CONCENTRATIONS for end in ("low", "high")])


def _change_unit() -> None:
    """Show the concentrations the inputs hold in the unit picked."""
    old, new = st.session_state["unit_choice"], st.session_state["unit"]
    for key in _concentration_keys():
        if key in st.session_state:
            st.session_state[key] = me.in_unit(me.from_unit(st.session_state[key], old), new)
    st.session_state["unit_choice"] = new


def unit_choice() -> None:
    """The unit the page shows concentrations in."""
    st.session_state["unit"] = current_unit()
    st.radio("Show concentrations in", list(me.UNITS), key="unit", horizontal=True,
             on_change=_change_unit,
             help="The inputs, charts, tables and CSVs follow the unit. The script stays "
                  "in mol/m³, the package's unit, which is the same as mmol/L.")


def page_link(options: me.Options) -> str:
    """The address of the page at this setup."""
    query = address_query(options)
    return (st.context.url or "") + (f"?{urlencode(query)}" if query else "")


def share(options: me.Options) -> None:
    """A link to the page at this setup, to copy."""
    link = page_link(options)
    with st.popover("Share this setup", icon=":material/link:"):
        st.caption("The address of the page follows the sidebar: this link opens it at "
                   "the setup it shows now.")
        st.code(link, language=None)


@st.cache_data(show_spinner=False)
def solver_group(script: str) -> dict:
    """The group a column script writes for the solver."""
    namespace, _, _ = me.run_script(script, main=False)
    return namespace["group"]


def failure(error: Exception) -> str:
    """What went wrong in a run, in a line: constants a visitor sets can make one the
    solver cannot finish."""
    return f"{type(error).__name__}: {error}"


@st.cache_data(show_spinner="Running the script…")
def run(script: str) -> tuple[str, list[str], "me.Series | None", "str | None"]:
    """What a batch script prints, the warnings the package gives on the way, the
    series of its run, and what went wrong if it failed."""
    try:
        namespace, printed, messages = me.run_script(script)
    except Exception as error:   # the visitor sees it, rather than a traceback
        return "", [], None, failure(error)
    return printed, messages, me.series(namespace), None


#: The conditions of a batch run the page lets a visitor change: label, format and step.
CONDITIONS = {
    "concentration": ("{} / (mol/m³)", "%g", 10.0),
    "salt": ("Sodium chloride / (mol/m³)", "%g", 10.0),
    "pH": ("pH at the start", "%.2f", 0.5),
    "t_end": ("Length of the run / s", "%g", 10.0),
    "T": ("Temperature at the start / K", "%.2f", 5.0),
}


#: The width of an input for a condition, in pixels: as many share a row as fit.
INPUT_WIDTH = 200


def _condition_keys(options: me.Options) -> dict[str, str]:
    """The session keys of the conditions: an acid and an enzyme keep their own."""
    kind = "enzyme" if options.reaction == "enzymatic" else "acid"
    return {field.name: f"run_{kind}_{field.name}" for field in fields(me.Conditions)}


def run_conditions(options: me.Options) -> "me.Conditions | None":
    """The conditions the visitor has set for the batch run, or None for a column."""
    if options.column:
        return None
    default = me.conditions(options)
    keys = _condition_keys(options)
    unit = current_unit()
    for name, key in keys.items():
        st.session_state.setdefault(key, _shown(name, getattr(default, name), unit))
    return me.Conditions(**{name: me.from_unit(st.session_state[key], unit)
                            if name in me.CONCENTRATIONS else st.session_state[key]
                            for name, key in keys.items()})


def _shown(name: str, value: float, unit: str) -> float:
    """A condition as its input shows it: a concentration in unit."""
    return me.in_unit(value, unit) if name in me.CONCENTRATIONS else value


def _labelled(name: str, substance: str, unit: str) -> str:
    """The label of a condition's input, with a concentration in unit."""
    return CONDITIONS[name][0].format(substance).replace("mol/m³", unit)


def _restore(options: me.Options) -> None:
    default = me.conditions(options)
    for name, key in _condition_keys(options).items():
        st.session_state[key] = _shown(name, getattr(default, name), current_unit())


def _constant_keys(options: me.Options) -> dict[str, str]:
    """The session keys of the constants a setup offers: the setups of one reaction
    share theirs, so a constant changed stays as the visitor changes the details."""
    kind = me.constant_kind(options)
    return {name: f"constant_{kind}_{name}"
            for name in me.shown_constants(options, me.constants(options))}


def run_constants(options: me.Options) -> me.Constants:
    """The constants the visitor has set for the reaction."""
    shown = me.shown_constants(options, me.constants(options))
    keys = _constant_keys(options)
    for name, key in keys.items():
        st.session_state.setdefault(key, shown[name])
    return me.from_shown(options, {name: st.session_state[key] for name, key in keys.items()})


def _restore_constants(options: me.Options) -> None:
    shown = me.shown_constants(options, me.constants(options))
    for name, key in _constant_keys(options).items():
        st.session_state[key] = shown[name]


def constant_inputs(options: me.Options, constants: me.Constants) -> None:
    """Inputs for the constants of the reaction, which the script, the law charts and
    the runs then follow."""
    example = me.constants(options)
    with st.expander("Constants of the reaction", icon=":material/science:",
                     expanded=constants != example):
        st.caption("The example's constants, to change for a reaction of your own. The "
                   "script, its downloads, the charts of the laws and the runs follow them.")
        with st.container(horizontal=True):
            for name, key in _constant_keys(options).items():
                field = me.CONSTANT_INPUTS[name]
                st.number_input(field.label, min_value=field.low, max_value=field.high,
                                step=field.step, format=field.format, key=key,
                                width=INPUT_WIDTH)
        st.button("Back to the example's constants", icon=":material/undo:",
                  key="restore_constants", on_click=_restore_constants, args=(options,),
                  disabled=constants == example)


def condition_inputs(options: me.Options, run: me.Conditions) -> None:
    """Inputs for the conditions of the batch run, which the script then runs at."""
    with st.expander("Conditions of the run", icon=":material/tune:",
                     expanded=run != me.conditions(options)):
        st.caption("The script, its download and Run it follow these values.")
        substance = "Substrate" if options.reaction == "enzymatic" else "Acetic acid"
        unit = current_unit()
        with st.container(horizontal=True):
            for name, key in _condition_keys(options).items():
                _, format, step = CONDITIONS[name]
                low, high = me.CONDITION_LIMITS[name]
                st.number_input(_labelled(name, substance, unit),
                                min_value=_shown(name, low, unit),
                                max_value=_shown(name, high, unit),
                                step=_shown(name, step, unit), format=format, key=key,
                                width=INPUT_WIDTH)
        st.button("Back to the example's values", icon=":material/undo:",
                  key="restore_conditions", on_click=_restore, args=(options,),
                  disabled=run == me.conditions(options))


def reference_link(name: str) -> "str | None":
    """The address of the API reference at a public name of the package."""
    import reactions as rx

    return f"api-reference?{urlencode({'name': name})}" if name in rx.__all__ else None


@st.cache_data(show_spinner=False)
def laws(options: me.Options, charge: int, constants: me.Constants) -> dict:
    """The charts of the laws of a setup, which take the package a moment to draw."""
    return me.laws(options, charge, constants)


#: The charges the activity coefficients can be drawn for.
CHARGES = (1, 2, 3)


def described(chart, summary: str, table: "pd.DataFrame") -> None:
    """A chart with what it shows in words, for those who cannot see it: its summary as
    the description a screen reader reads and as a caption, and its data as a table."""
    st.altair_chart(chart.properties(description=summary), width="stretch")
    st.caption(summary)
    with st.expander("Show the data", icon=":material/table:"):
        st.dataframe(table, hide_index=True, width="stretch")


def _runs_summary(runs: dict, summary) -> str:
    """A summary of each run, named by its label when there are several."""
    if len(runs) == 1:
        return summary(next(iter(runs.values())))
    return " ".join(f"{label}: {summary(found)}" for label, found in runs.items())


def law_chart(law: me.Law) -> None:
    """A chart of a constitutive law: the setup's model over the faint others."""
    import altair as alt
    import pandas as pd

    data = pd.DataFrame(law.rows, columns=["x", "model", "value"])
    chosen = alt.datum.model == law.chosen
    scale = alt.Scale(type="log") if law.log_y else alt.Scale(zero=False)
    lines = alt.Chart(data).mark_line().encode(
        x=alt.X("x:Q", title=law.x),
        y=alt.Y("value:Q", title=law.y, scale=scale),
        color=alt.Color("model:N", title=None, legend=alt.Legend(orient="bottom")),
        opacity=alt.condition(chosen, alt.value(1.0), alt.value(0.35)),
        strokeWidth=alt.condition(chosen, alt.value(3.0), alt.value(1.5)),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("x:Q", title=law.x),
                 alt.Tooltip("value:Q", title=law.y, format=".4g")],
    )
    if law.limit is not None and law.limit <= data["x"].max():
        rule = alt.Chart(pd.DataFrame({"x": [law.limit]})).mark_rule(strokeDash=[4, 4]).encode(
            x="x:Q")
        lines = lines + rule
    described(lines.properties(title=law.title), me.law_summary(law),
              pd.DataFrame(me.law_table(law)))
    st.caption(law.caption)


def _ran(script: str) -> None:
    st.session_state["ran"] = script


#: The most runs a visitor can keep, each drawn with a dash pattern of its own.
MOST_KEPT = 6
#: The label of the run on show among the kept ones.
THIS_RUN = "This run"
#: Dash patterns: the run on show solid, the kept ones each dashed in its own way.
DASHES = [[1, 0], [6, 3], [2, 2], [8, 3, 2, 3], [12, 4], [4, 4, 1, 4], [1, 3]]


def kept_runs() -> list:
    """The runs a visitor has kept to compare, each a label, its script and its series."""
    return st.session_state.setdefault("kept_runs", [])


def _keep(label: str, script: str, found: "me.Series") -> None:
    kept = kept_runs()
    labels = {run["label"] for run in kept}
    unique, number = label, 2
    while unique in labels:
        unique, number = f"{label} ({number})", number + 1
    kept.append({"label": unique, "script": script, "series": found})


def _remove(index: int) -> None:
    del kept_runs()[index]


def _clear() -> None:
    kept_runs().clear()


def _long(runs: dict, unit: str) -> "pd.DataFrame":
    """The concentrations of runs by label, a row to a point, in unit."""
    import pandas as pd

    factor = me.UNITS[unit]
    return pd.DataFrame([(label, t, name, value * factor)
                         for label, found in runs.items()
                         for name, values in found.concentrations.items()
                         for t, value in zip(found.t, values)],
                        columns=["run", "t", "species", "c"])


def run_charts(runs: dict) -> None:
    """Charts over time of the runs by label: the run on show solid, those kept dashed."""
    import altair as alt
    import pandas as pd

    labels = list(runs)
    dash = alt.StrokeDash("run:N", title=None, sort=labels,
                          scale=alt.Scale(domain=labels, range=DASHES[:len(labels)]),
                          legend=alt.Legend(orient="bottom") if len(labels) > 1 else None)
    log = st.toggle("Logarithmic concentration axis", key="log_axis",
                    help="Species far apart in concentration show on one chart.")
    unit = current_unit()
    csv = me.results_csv(runs, unit)
    described(
        alt.Chart(_long(runs, unit), title="Concentrations").mark_line().encode(
            x=alt.X("t:Q", title="t / s"),
            y=alt.Y("c:Q", title=f"c / ({unit})",
                    scale=alt.Scale(type="log" if log else "linear")),
            color=alt.Color("species:N", title=None),
            strokeDash=dash, detail="run:N",
            tooltip=["run", "species", alt.Tooltip("t:Q", format=".3g"),
                     alt.Tooltip("c:Q", format=".4g")]),
        _runs_summary(runs, lambda found: me.run_summary(found, unit)),
        pd.read_csv(io.StringIO(csv)))
    heated = {label: found for label, found in runs.items() if found.temperature is not None}
    if heated:
        temperatures = pd.DataFrame([(label, t, T) for label, found in heated.items()
                                     for t, T in zip(found.t, found.temperature)],
                                    columns=["run", "t", "T"])
        described(
            alt.Chart(temperatures, title="Temperature").mark_line().encode(
                x=alt.X("t:Q", title="t / s"),
                y=alt.Y("T:Q", title="T / K", scale=alt.Scale(zero=False)),
                strokeDash=dash, detail="run:N",
                tooltip=["run", alt.Tooltip("t:Q", format=".3g"),
                         alt.Tooltip("T:Q", format=".6g")]),
            _runs_summary(heated, me.temperature_summary),
            temperatures.rename(columns={"t": "t / s", "T": "T / K"}))
    st.download_button("The results as CSV", csv,
                       file_name="reaction_model_results.csv", mime="text/csv",
                       icon=":material/download:", key="download_csv")


def show_kept() -> None:
    """The runs kept to compare, each with a button that takes it off the charts."""
    kept = kept_runs()
    with st.container(border=True):
        st.markdown(f"**Kept to compare** ({len(kept)} of at most {MOST_KEPT}), drawn dashed:")
        for index, run in enumerate(kept):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(run["label"])
                st.button("Remove", key=f"remove_run_{index}", icon=":material/close:",
                          on_click=_remove, args=(index,), type="tertiary")
        st.button("Clear the kept runs", key="clear_runs", icon=":material/delete_sweep:",
                  on_click=_clear)


def show_run(script: "str | None", label: str) -> None:
    """The results of the batch run on show, if any, with the runs kept to compare:
    charts over time, the printout and the warnings.

    The run stays through the reruns a widget on the page makes, until the setup changes;
    the kept runs stay until the visitor removes them."""
    runs = {}
    printed, found = None, None
    if script is not None:
        printed, messages, found, error = run(script)
        if error is not None:
            st.error(f"The run failed: {error}. Try other constants or conditions.",
                     icon=":material/error:")
            printed = None
        for message in messages:
            st.warning(message, icon=":material/warning:")
        if found is not None and found.concentrations:
            kept = kept_runs()
            is_kept = any(run["script"] == script for run in kept)
            st.button("Keep this run to compare", key="keep_run", icon=":material/push_pin:",
                      on_click=_keep, args=(label, script, found),
                      disabled=is_kept or len(kept) >= MOST_KEPT,
                      help="Keep its curves on the charts, dashed, while you change the "
                           "setup or the conditions.")
            if not is_kept:   # a kept run is drawn once, as the kept one
                runs[THIS_RUN] = found
    runs |= {run["label"]: run["series"] for run in kept_runs()}
    if runs:
        run_charts(runs)
    if kept_runs():
        show_kept()
    if printed is not None:
        with st.expander("What the script prints", expanded=found is None):
            st.code(printed, language=None)


@st.cache_data(show_spinner=False)
def finals(script: str, names: tuple[str, ...]) -> "dict | None":
    """The concentrations of the named species at the end of a batch script's run, or
    None if the run failed."""
    try:
        namespace, _, _ = me.run_script(script)
    except Exception:
        return None
    return me.final_concentrations(namespace, list(names))


def _swept(key: tuple, rows: list, failed: list) -> None:
    st.session_state["swept"] = {"key": key, "rows": rows, "failed": failed}


def sweep(options: me.Options, run: me.Conditions, constants: me.Constants) -> None:
    """Run the batch at each value of a condition over a range, and plot where it ends."""
    import altair as alt
    import pandas as pd

    with st.expander("Sweep a condition", icon=":material/linear_scale:"):
        st.caption("Run the script once for each value of one condition, the others as "
                   "set above, and plot the concentrations at the end of each run.")
        substance = "Substrate" if options.reaction == "enzymatic" else "Acetic acid"
        unit = current_unit()
        name = st.selectbox("Condition", list(CONDITIONS), key="sweep_name",
                            format_func=lambda n: _labelled(n, substance, unit))
        _, format, step = CONDITIONS[name]
        low_limit, high_limit = (_shown(name, limit, unit) for limit in me.CONDITION_LIMITS[name])
        # The ends start at the condition's range; a change of unit rescales what they hold.
        for end, value in zip(("low", "high"), me.SWEEP_RANGES[name]):
            st.session_state.setdefault(f"sweep_{name}_{end}", _shown(name, value, unit))
        with st.container(horizontal=True):
            low = st.number_input("From", low_limit, high_limit, step=_shown(name, step, unit),
                                  format=format, key=f"sweep_{name}_low", width=INPUT_WIDTH)
            high = st.number_input("To", low_limit, high_limit, step=_shown(name, step, unit),
                                   format=format, key=f"sweep_{name}_high", width=INPUT_WIDTH)
            points = st.number_input("Points", 2, me.MOST_POINTS, 7, key="sweep_points",
                                     width=INPUT_WIDTH)
        concentration = name in me.CONCENTRATIONS
        shown_values = me.sweep_values(low, high, int(points))
        values = ([me.from_unit(value, unit) for value in shown_values] if concentration
                  else shown_values)
        names = tuple(me.reaction_species(options))
        key = (me.python_script(options, run, constants), name, tuple(values))
        if st.button("Run the sweep", key="run_sweep", icon=":material/play_arrow:",
                     disabled=not low < high,
                     help=None if low < high else "Make the range run from low to high."):
            bar = st.progress(0.0, text="Running the sweep…")
            rows, failed = [], []
            scripts = me.sweep_scripts(options, run, name, values, constants)
            for done, (value, script) in enumerate(scripts, 1):
                found = finals(script, names)
                if found is None:
                    failed.append(value)
                else:
                    rows.append((value, found))
                bar.progress(done / len(scripts), text=f"Run {done} of {len(scripts)}")
            bar.empty()
            _swept(key, rows, failed)
        swept = st.session_state.get("swept")
        if swept is None or swept["key"] != key:
            return
        if swept["failed"]:
            st.warning(f"{len(swept['failed'])} of {len(values)} runs failed, at "
                       + ", ".join(f"{value:g}" for value in swept["failed"])
                       + ": the chart leaves them out.", icon=":material/warning:")
        if not swept["rows"]:
            return
        column = _labelled(name, substance, unit)
        rows = me.shown_sweep(swept["rows"], unit, concentration)
        long = pd.DataFrame([(value, species, c) for value, found in rows
                             for species, c in found.items()],
                            columns=["x", "species", "c"])
        log = st.toggle("Logarithmic concentration axis", key="sweep_log")
        csv = me.sweep_csv(column, rows, unit)
        described(
            alt.Chart(long, title="At the end of each run").mark_line(point=True).encode(
                x=alt.X("x:Q", title=column, scale=alt.Scale(zero=False)),
                y=alt.Y("c:Q", title=f"c / ({unit})",
                        scale=alt.Scale(type="log" if log else "linear")),
                color=alt.Color("species:N", title=None),
                tooltip=["species", alt.Tooltip("x:Q", title=column, format=".4g"),
                         alt.Tooltip("c:Q", format=".4g")]),
            me.sweep_summary(column, rows, unit), pd.read_csv(io.StringIO(csv)))
        st.download_button("The sweep as CSV", csv,
                           file_name="reaction_model_sweep.csv", mime="text/csv",
                           icon=":material/download:", key="download_sweep")


def _dismiss() -> None:
    st.session_state["intro_dismissed"] = True


options = setup()
conditions = run_conditions(options)
constants = run_constants(options)
unit = current_unit()
# The script a run runs, the same in every unit; the one shown and downloaded notes the
# unit the page shows, unless it is the package's own.
script = me.python_script(options, conditions, constants)
shown_script = me.python_script(options, conditions, constants, unit)
label = me.run_label(options, conditions, constants, unit) if conditions is not None else None
st.session_state["report_context"] = {
    "page": "Model equations", "setup": page_link(options),
    "changed": None if label in (None, "The example") else label,
}

st.title("Model equations")
st.caption("Pick a setup in the sidebar. The page sets out the equations the package solves "
           "for it, the symbols with the arguments that give them, and a script that builds "
           "the model.")
st.markdown(me.summary(options))


# A visitor who comes to the page as it opens, rather than by a link to a setup, may be
# new to it: point the way to the getting started page, until dismissed.
if not st.query_params and not st.session_state.get("intro_dismissed"):
    with st.container(border=True, horizontal=True, vertical_alignment="center"):
        st.markdown("New here? The getting started page explains the package and the app, "
                    "and opens the example setups.")
        st.page_link("getting_started_page.py", label="Getting started",
                     icon=":material/school:")
        st.button("Dismiss", key="dismiss_intro", icon=":material/close:", type="tertiary",
                  on_click=_dismiss)

# What a visitor takes away, at the top rather than at the end of a long page. A row
# that wraps, rather than columns, which squash on a narrow screen.
with st.container(horizontal=True, vertical_alignment="center"):
    share(options)
    st.download_button("Equations as LaTeX", me.latex_document(options),
                       file_name="reaction_model.tex", mime="application/x-tex",
                       icon=":material/download:", key="download_tex")
    st.download_button("The script", shown_script, file_name="reaction_model.py",
                       mime="text/x-python", icon=":material/download:", key="download_py")
    st.download_button("The notebook", me.notebook(options, conditions, page_link(options) or None,
                                                   constants, unit),
                       file_name="reaction_model.ipynb", mime="application/x-ipynb+json",
                       icon=":material/download:", key="download_ipynb",
                       help="The script as a Jupyter notebook, a cell to each step, with a "
                            "plot of the run.")

equations_tab, symbols_tab, python_tab = st.tabs([
    ":material/function: Equations", ":material/table: Symbols",
    ":material/code: The model in Python"])

with equations_tab:
    with st.container(horizontal=True, gap="medium"):
        describe = st.toggle("Show equation description", value=True, key="show_description")
        show_assumptions = st.toggle("Show model assumptions", value=False,
                                     key="show_assumptions")
        show_source = st.toggle("Show LaTeX source", value=False, key="show_source",
                                help="Put the LaTeX of each equation under it, to copy.")
        show_laws = st.toggle("Plot the laws", value=True, key="show_laws",
                              help="Under the activity coefficients and the constants, a chart "
                                   "of how they change, with the other models to compare.")

    if show_assumptions:
        st.subheader("Assumptions")
        st.markdown("\n".join(f"- {text}" for text in me.assumptions(options)))

    charge = st.session_state.get("law_charge") or 1
    law_sections = me.law_sections(options) if show_laws else []
    found_laws = {}
    for section, numbers in me.numbered(options):
        st.subheader(section.title)
        if describe and section.text:
            st.markdown(section.text)
        for equation, number in zip(section.equations, numbers):
            st.latex(me.tagged(equation, number))
            if show_source:
                st.code(equation, language="latex")
        if describe and section.after:
            st.markdown(section.after)
        if section.title in law_sections and not found_laws:
            # The first chart takes the package, pandas and Altair, which take seconds to
            # import in the browser. stlite sends the page on only when the script pauses,
            # and turns this sleep into one: the visitor reads the equations so far, and
            # can use the sidebar, while they load.
            if me.IN_BROWSER:
                time.sleep(0.05)
            found_laws = laws(options, charge, constants)
        law = found_laws.get(section.title)
        if law is not None:
            if law.section.startswith("Activity coefficients"):
                st.segmented_control("Charge of the ion", CHARGES, default=1, key="law_charge",
                                     format_func=lambda z: f"{z:+d}")
            law_chart(law)

    found = me.references(options)
    if found:
        st.subheader("References")
        st.markdown("\n".join(f"{number}. {text}" for number, text in enumerate(found, 1)))

with symbols_tab:
    st.caption("Each symbol of the equations, with the argument of the package that gives "
               "it: a name links to its entry in the API reference.")
    st.markdown(me.symbol_table(options, link=reference_link))

with python_tab:
    unit_choice()
    constant_inputs(options, constants)
    if conditions is not None:
        condition_inputs(options, conditions)
    st.code(shown_script, language="python")
    if options.column:
        st.markdown("The group `to_simulator_reaction` writes, which the solver reads:")
        st.json(solver_group(script))
    else:
        st.button("Run it", key="run_script", icon=":material/play_arrow:", on_click=_ran,
                  args=(script,))
        show_run(script if st.session_state.get("ran") == script else None,
                 label)
        sweep(options, conditions, constants)
