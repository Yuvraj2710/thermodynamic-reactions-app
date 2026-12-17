"""The buffers page: a buffer of reactions.common, its speciation, titration curve and
buffer capacity, and the script that works them out.

The content comes from buffers, which the tests check without Streamlit.
"""

from dataclasses import asdict
from urllib.parse import urlencode

import altair as alt
import pandas as pd
import streamlit as st

import buffers as bf
from charts import described

#: Where the session keeps the setup, which outlasts the widgets.
SETUP = "buffer_setup"

#: The colour of the pKa marks, mid-way between the light and the dark theme's text.
GREY = "#808495"


def reference(name: str) -> str:
    """A function of the package, linked to its entry in the API reference."""
    return f"[`rx.{name}`](api-reference?{urlencode({'name': name})})"


def _remember(name: str) -> None:
    """Keep the visitor's choice in the session, where it outlasts a visit to another
    page, which clears the widgets' own state."""
    value = st.session_state[f"buffer_{name}"]
    if name == "celsius":
        st.session_state[SETUP]["T"] = round(value + 273.15, 6)
    else:
        st.session_state[SETUP][name] = value
    if name == "buffer":
        # Another buffer has other forms: start from its own, as the titrant goes with it.
        st.session_state[SETUP]["made_from"] = None
        st.session_state[SETUP]["titrant"] = None
    if name == "made_from":
        st.session_state[SETUP]["titrant"] = None


def _reset() -> None:
    st.session_state[SETUP] = asdict(bf.Setup())


def _seed(name: str, value) -> str:
    key = f"buffer_{name}"
    st.session_state[key] = value
    return key


def setup() -> bf.Setup:
    """The setup the sidebar picks. A visit starts at the setup its address names, and
    the address follows the sidebar."""
    if SETUP not in st.session_state:
        st.session_state[SETUP] = asdict(bf.from_query(st.query_params.to_dict()))
    current = bf.Setup(**st.session_state[SETUP])
    sidebar = st.sidebar
    sidebar.button("Reset to defaults", icon=":material/restart_alt:", key="buffer_reset",
                   on_click=_reset, disabled=current == bf.Setup(), width="stretch")
    sidebar.subheader("Buffer")
    b = bf.BUFFERS[current.buffer]
    sidebar.selectbox("Buffer", list(bf.BUFFERS), key=_seed("buffer", current.buffer),
                      format_func=lambda key: bf.BUFFERS[key].name,
                      on_change=_remember, args=("buffer",),
                      help="The buffers of reactions.common, with the published pKa, "
                           "ΔH° and ΔCp° of each step.")
    sidebar.selectbox("Made up from", range(len(b.forms)), key=_seed("made_from", current.form),
                      format_func=lambda i: f"{b.salts[i][0].upper()}{b.salts[i][1:]} ({b.forms[i]})",
                      on_change=_remember, args=("made_from",),
                      help="The form of the buffer dissolved, with Na+ or Cl- to balance its "
                           "charge.")
    sidebar.number_input("Buffer concentration (mmol/L)", *bf.TOTAL, step=5.0,
                         key=_seed("total", current.total), on_change=_remember,
                         args=("total",), help="The total of the buffer's forms.")
    sidebar.subheader("Solution")
    sidebar.number_input("NaCl (mmol/L)", *bf.SALT, step=10.0,
                         key=_seed("salt", current.salt), on_change=_remember, args=("salt",),
                         help="Salt raises the ionic strength, which lowers the activity "
                              "coefficients and moves the apparent pKa.")
    sidebar.slider("Temperature (°C)", *bf.CELSIUS, step=1.0,
                   key=_seed("celsius", round(current.T - 273.15, 6)), on_change=_remember,
                   args=("celsius",),
                   help="The pKa of each step follows the temperature through its ΔH° and "
                        "ΔCp°, near the 25 °C they are given at.")
    sidebar.selectbox("Activity coefficients", list(bf.ACTIVITIES),
                      key=_seed("activity", current.activity),
                      format_func=lambda key: bf.ACTIVITIES[key][0], on_change=_remember,
                      args=("activity",))
    query = bf.to_query(current)
    if st.query_params.to_dict() != query:
        st.query_params.from_dict(query)
    return current


def page_link(chosen: bf.Setup) -> str:
    query = bf.to_query(chosen)
    return (st.context.url or "") + (f"?{urlencode(query)}" if query else "")


@st.cache_data(show_spinner=False)
def run(code: str) -> "tuple[bf.Results | None, str | None]":
    """What the script works out, or why it failed."""
    try:
        return bf.run(code), None
    except Exception as error:   # a solve that does not converge, at an extreme setup
        return None, f"{type(error).__name__}: {error}"


def speciation_chart(chosen: bf.Setup, found: bf.Results) -> None:
    data = pd.DataFrame(bf.speciation_rows(found), columns=["pH", "form", "model", "fraction"])
    lines = alt.Chart(data).mark_line().encode(
        x=alt.X("pH:Q", title="pH", scale=alt.Scale(domain=list(bf.pH_range(chosen.buffer)))),
        y=alt.Y("fraction:Q", title="Fraction of the buffer", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("form:N", title=None, sort=found.forms,
                        legend=alt.Legend(orient="bottom")),
        strokeDash=alt.StrokeDash("model:N", title=None, sort=["With activities", "Ideal"],
                                  scale=alt.Scale(range=[[1, 0], [4, 4]]),
                                  legend=alt.Legend(orient="top")),
        tooltip=["form", "model", alt.Tooltip("pH:Q", format=".2f"),
                 alt.Tooltip("fraction:Q", format=".3f")],
    )
    marks = pd.DataFrame({"pH": found.pKas,
                          "label": [f"pKa {p:.2f}" for p in found.pKas]})
    # A grey that reads on the light and on the dark theme.
    rules = alt.Chart(marks).mark_rule(strokeDash=[2, 2], color=GREY).encode(x="pH:Q")
    labels = alt.Chart(marks).mark_text(align="left", dx=4, dy=-4, baseline="bottom",
                                        color=GREY).encode(
        x="pH:Q", y=alt.value(0), text="label:N")
    described((lines + rules + labels).properties(title="Fraction of each form by pH"),
              bf.speciation_summary(chosen, found), data)
    st.caption(f"The ideal curves come from {reference('speciation_fractions')} with the "
               f"pKa at the temperature; those with activities from "
               f"{reference('solve_equilibrium_sweep')}, which holds the activity of H+ at "
               f"each pH.")


def titration_chart(chosen: bf.Setup, found: bf.Results) -> None:
    data = pd.DataFrame(bf.titration_rows(found), columns=["volume", "pH"])
    line = alt.Chart(data).mark_line(point=alt.OverlayMarkDef(size=12)).encode(
        x=alt.X("volume:Q", title=f"0.1 M {chosen.titrated_with} added / mL"),
        y=alt.Y("pH:Q", title="pH", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("volume:Q", title="mL", format=".3g"),
                 alt.Tooltip("pH:Q", format=".2f")],
    )
    described(line.properties(title="pH by titrant added"), bf.titration_summary(chosen, found),
              data.rename(columns={"volume": "Titrant / mL"}))
    st.caption(f"From {reference('titration_curve')}: each mixture is brought to "
               f"equilibrium on its own, diluted by the titrant.")


def capacity_chart(chosen: bf.Setup, found: bf.Results) -> None:
    b = bf.BUFFERS[chosen.buffer]
    data = pd.DataFrame(bf.capacity_rows(found, b.component), columns=["pH", "part", "beta"])
    # Water's own capacity grows tenfold a pH unit towards either end: the axis stops at
    # twice the buffer's peak, which keeps the buffer's own curve readable.
    top = 2.0 * float(found.capacity[b.component].max())
    lines = alt.Chart(data).mark_line(clip=True).encode(
        x=alt.X("pH:Q", title="pH", scale=alt.Scale(domain=list(bf.pH_range(chosen.buffer)))),
        y=alt.Y("beta:Q", title="β / (mmol/L per pH)", scale=alt.Scale(domain=[0, top])),
        color=alt.Color("part:N", title=None, sort=[b.name, "Water", "Total"],
                        legend=alt.Legend(orient="bottom")),
        tooltip=["part", alt.Tooltip("pH:Q", format=".2f"),
                 alt.Tooltip("beta:Q", title="β", format=".3g")],
    )
    described(lines.properties(title="Buffer capacity by pH"), bf.capacity_summary(chosen, found),
              data.rename(columns={"beta": "β / (mmol/L per pH)"}))
    st.caption(f"From {reference('buffer_capacity')}: the base it takes to raise the pH by "
               f"one unit, the buffer's share and that of free H+ and OH-.")


def _titrant() -> None:
    st.session_state[SETUP]["titrant"] = st.session_state["buffer_titrant"]


chosen = setup()
code = bf.script(chosen)
st.session_state["report_context"] = {"page": "Buffers", "setup": page_link(chosen),
                                      "changed": None}

st.title("Buffers")
st.caption("The buffers the package ships in reactions.common, with published thermodynamic "
           "data: how a buffer divides between its forms, how it takes up acid or base, and "
           "how its pKa moves with temperature and salt. Pick one in the sidebar.")

found, error = run(code)
if error is not None:
    st.error(f"The script failed: {error}. Try a lower concentration of buffer or salt.",
             icon=":material/error:")
    st.code(code, language="python")
    st.stop()

b = bf.BUFFERS[chosen.buffer]
celsius = f"{chosen.T - 273.15:g} °C"
with st.container(horizontal=True):
    st.metric("pH as made up", f"{found.pH:.2f}", border=True,
              help=f"From {b.salts[chosen.form]} and NaCl, by rx.equilibrium_pH.")
    for number, (step, pKa) in enumerate(zip(b.steps, found.pKas), 1):
        name = "pKa" if len(b.steps) == 1 else f"pKa{number}"
        moved = round(pKa - step.pKa, 3)
        st.metric(f"{name} at {celsius}", f"{pKa:.3f}", delta=f"{moved:+.3f}" if moved else None,
                  delta_color="off", border=True,
                  help=f"{step.pKa:g} at 25 °C, with ΔH° = {step.dH / 1e3:g} kJ/mol and "
                       f"ΔCp° = {step.dCp:g} J/(mol K). The change from 25 °C is under it.")

st.subheader("Speciation")
speciation_chart(chosen, found)

st.subheader("Titration")
st.segmented_control("Titrate with", list(bf.TITRANTS), key=_seed("titrant", chosen.titrated_with),
                     on_change=_titrant, required=True,
                     help=f"{bf.SAMPLE_VOLUME:g} mL of the buffer with 0.1 M titrant.")
titration_chart(chosen, found)

st.subheader("Buffer capacity")
capacity_chart(chosen, found)

st.subheader("The script")
st.caption("It makes the model and works out everything above, in the package's mol/m³.")
st.download_button("The script", code, file_name=f"{chosen.buffer}_buffer.py",
                   mime="text/x-python", icon=":material/download:", key="buffer_download")
st.code(code, language="python")
