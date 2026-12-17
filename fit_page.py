"""The fit to data page: fit the constants of A <-> B to measured concentrations, the
sample's or the visitor's own, and get the script that makes the fit.

The content comes from fit_data, which the tests check without Streamlit.
"""

from urllib.parse import urlencode

import altair as alt
import pandas as pd
import streamlit as st

import fit_data as fd
from charts import described

#: Where the session keeps the inputs, which outlast the widgets, and the fit.
KEPT = "fit_kept"
RESULT = "fit_result"


def reference(name: str) -> str:
    """A function of the package, linked to its entry in the API reference."""
    return f"[`rx.{name}`](api-reference?{urlencode({'name': name})})"


def _keep(key: str) -> None:
    st.session_state[KEPT][key] = st.session_state[key]


def kept(key: str, default):
    """A widget's key and state, seeded from what the session kept: a visit to another
    page clears a widget's own state."""
    st.session_state[key] = st.session_state[KEPT].get(key, default)
    return {"key": key, "on_change": _keep, "args": (key,)}


def _uploaded() -> None:
    file = st.session_state["fit_upload"]
    if file is None:
        st.session_state[KEPT].pop("upload", None)
    else:
        st.session_state[KEPT]["upload"] = (file.name, file.getvalue().decode("utf-8",
                                                                              "replace"))


@st.cache_data(show_spinner=False)
def sample_data() -> fd.Data:
    return fd.sample()


def measurements() -> "tuple[fd.Data | None, str]":
    """The measurements to fit, and what they are; None with a message where a file
    cannot be read."""
    source = st.radio("Measurements", ["sample", "upload"], horizontal=True,
                      format_func={"sample": "The sample data",
                                   "upload": "Your own, from a CSV"}.get,
                      **kept("fit_source", "sample"))
    if source == "sample":
        data = sample_data()
        st.caption(f"Made by the model at known values, k_f = 1 mol/(m³ s) and K = 4 at "
                   f"25 °C and Ea = 50 kJ/mol, as runs at 25 and 45 °C from "
                   f"{fd.SAMPLE_START:g} mmol/L of A, measured every 5 minutes with noise of "
                   f"{fd.NOISE:g} mmol/L added. The fit should find those values again.")
        st.download_button("The sample as CSV", fd.write_csv(data), file_name="sample_fit.csv",
                           mime="text/csv", icon=":material/download:", key="fit_sample_csv")
        return data, "the sample data"
    st.file_uploader("A CSV of measurements", type=["csv", "txt"], key="fit_upload",
                     on_change=_uploaded,
                     help="Columns t (s) and c (mmol/L), and T (°C) for runs at more than "
                          "one temperature, with their names in the first row. Download "
                          "the sample to see one.")
    upload = st.session_state[KEPT].get("upload")
    if upload is None:
        st.info("Upload a CSV with columns t (in s) and c (in mmol/L), and T (in °C) for "
                "runs at more than one temperature; or fit the sample data.",
                icon=":material/upload_file:")
        return None, "no data yet"
    name, text = upload
    if st.session_state.get("fit_upload") is None:
        st.caption(f"Fitting {name}, uploaded before.")
    try:
        data = fd.read_csv(text)
    except fd.DataError as error:
        st.error(f"{name} cannot be fitted: {error}", icon=":material/error:")
        return None, "an uploaded file that cannot be read"
    return data, f"an uploaded file of {len(data.t)} measurements"


def choices(data: fd.Data) -> fd.Setup:
    """How to fit, from the inputs."""
    with st.container(horizontal=True):
        species = st.selectbox("The column c measures", fd.SPECIES, **kept("fit_species", "A"),
                               format_func=lambda s: f"{s}, in mmol/L")
        start_A = st.number_input("A at the start (mmol/L)", 0.0, 10000.0, step=10.0,
                                  **kept("fit_start_A", fd.SAMPLE_START))
        start_B = st.number_input("B at the start (mmol/L)", 0.0, 10000.0, step=10.0,
                                  **kept("fit_start_B", 0.0))
    one_temperature = len(data.temperatures) == 1
    st.markdown("**The values to fit**, from where the fit starts. A value not fitted is "
                "held where it is set.")
    fitted, values, bounds = [], {}, {}
    for name, p in fd.PARAMETERS.items():
        with st.container(horizontal=True, vertical_alignment="bottom"):
            can = not (name == "Ea" and one_temperature)
            on = st.checkbox(f"Fit {p.label}", **kept(f"fit_on_{name}", True), disabled=not can,
                             help=p.help if can else "The data has runs at one temperature "
                             "only, which cannot tell Ea apart from k_f.")
            label = f"{p.label} ({p.unit})" if p.unit else p.label
            values[name] = st.number_input(label, p.low, p.high, step=0.1 if name != "Ea" else 5.0,
                                           **kept(f"fit_value_{name}", p.start))
            low = st.number_input("Lower bound", p.low, p.high, value=None, placeholder="none",
                                  **kept(f"fit_low_{name}", None))
            high = st.number_input("Upper bound", p.low, p.high, value=None, placeholder="none",
                                   **kept(f"fit_high_{name}", None))
        if on and can:
            fitted.append(name)
            if low is not None or high is not None:
                bounds[name] = (low if low is not None else -float("inf"),
                                high if high is not None else float("inf"))
    sigma = st.number_input("Uncertainty of each measurement (mmol/L)", 0.0, 1000.0,
                            value=None, placeholder="from the scatter about the fit",
                            **kept("fit_sigma", None),
                            help="The standard uncertainty of a measurement, if known. "
                                 "Without it, the scatter of the residuals stands in for it.")
    return fd.Setup(species=species, start_A=start_A, start_B=start_B, fitted=tuple(fitted),
                    values=values, bounds=bounds, sigma=sigma or None)


def data_chart(data: fd.Data, species: str, curves: "list | None" = None, summary: str = "") -> None:
    points = pd.DataFrame({"t": data.t, "c": data.c,
                           "run": [f"{T:g} °C" for T in data.celsius]})
    runs = [f"{T:g} °C" for T in data.temperatures]
    colour = alt.Color("run:N", title=None, sort=runs, legend=alt.Legend(orient="bottom"))
    chart = alt.Chart(points).mark_point(filled=True, size=30).encode(
        x=alt.X("t:Q", title="t / s"), y=alt.Y("c:Q", title=f"{species} / (mmol/L)"),
        color=colour, tooltip=["run", alt.Tooltip("t:Q", format=".4g"),
                               alt.Tooltip("c:Q", format=".4g")])
    title = "The measurements"
    if curves is not None:
        lines = alt.Chart(pd.DataFrame(curves, columns=["t", "run", "c"])).mark_line().encode(
            x="t:Q", y="c:Q", color=colour)
        chart = chart + lines
        title = "The measurements and the fit"
    else:
        listed = runs[0] if len(runs) == 1 else ", ".join(runs[:-1]) + " and " + runs[-1]
        summary = (f"The measured concentration of {species} against time, "
                   f"{len(data.t)} measurements at {listed}.")
    described(chart.properties(title=title), summary,
              points.rename(columns={"t": "t / s", "c": f"{species} / (mmol/L)", "run": "Run"}))


def residual_chart(data: fd.Data, found: fd.Fitted) -> None:
    table = pd.DataFrame({"t": data.t, "residual": found.residuals,
                          "run": [f"{T:g} °C" for T in data.celsius]})
    runs = [f"{T:g} °C" for T in data.temperatures]
    points = alt.Chart(table).mark_point(filled=True, size=30).encode(
        x=alt.X("t:Q", title="t / s"),
        y=alt.Y("residual:Q", title="Fitted − measured / (mmol/L)"),
        color=alt.Color("run:N", title=None, sort=runs, legend=alt.Legend(orient="bottom")),
        tooltip=["run", alt.Tooltip("t:Q", format=".4g"),
                 alt.Tooltip("residual:Q", format=".3g")])
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#808495").encode(y="y:Q")
    described((zero + points).properties(title="Residuals"), fd.residual_summary(found),
              table.rename(columns={"t": "t / s", "residual": "Residual / (mmol/L)",
                                    "run": "Run"}))


def results(setup: fd.Setup, data: fd.Data, found: fd.Fitted, sample: bool) -> None:
    st.subheader("The fit")
    with st.container(horizontal=True):
        for name in found.names:
            p = fd.PARAMETERS[name]
            st.metric(p.label + (f" ({p.unit})" if name == "Ea" else ""),
                      f"{found.values[name]:.4g}", border=True,
                      help=fd.value_text(name, found.values[name], found.errors[name]))
    table = pd.DataFrame(fd.results_table(setup, found, sample))
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={name: st.column_config.NumberColumn(format="%.4g")
                                for name in table.columns if name != "Value"})
    st.caption(" ".join(fd.value_text(n, found.values[n], found.errors[n]).join(
        [f"{fd.PARAMETERS[n].label}: ", "."]) for n in found.names))
    if sample:
        st.caption("For the sample data, the last column says how many standard errors the "
                   "fit is from the true value: within two, as it should be, the fit finds "
                   "them again.")
    data_chart(data, setup.species, fd.curve_rows(data, found),
               fd.fit_summary(data, found, setup.species))
    residual_chart(data, found)


st.session_state.setdefault(KEPT, {})

st.title("Fit to data")
st.caption("Fit the constants of a reaction to measured concentrations, with the package's "
           f"{reference('fit')}: the batch is simulated with {reference('simulate')} at each "
           "temperature, and the constants moved until it matches the measurements best.")
st.markdown("The reaction is **A ⇌ B** in a batch, a ThermodynamicReaction with K by van 't "
            "Hoff and k_f by Arrhenius. The fit finds k_f and K at 25 °C, as their "
            "logarithms, and the activation energy Ea; the reaction enthalpy, "
            f"{fd.DH / 1e3:g} kJ/mol, is taken as known.")

data, what = measurements()
st.session_state["report_context"] = {"page": "Fit to data", "setup": None, "changed": what}
if data is None:
    st.stop()

setup = choices(data)
if not setup.fitted:
    st.warning("Pick at least one value to fit.", icon=":material/warning:")
    st.stop()
code = fd.script(setup, data)

with st.container(horizontal=True):
    pressed = st.button("Fit", type="primary", icon=":material/insights:", key="fit_run")
    st.download_button("The script", code, file_name="fit.py", mime="text/x-python",
                       icon=":material/download:", key="fit_download")

if pressed:
    with st.spinner("Fitting: each step simulates every run…"):
        try:
            st.session_state[RESULT] = (code, fd.fit(code), None)
        except Exception as error:   # data the model cannot fit, or a fit that stalls
            st.session_state[RESULT] = (code, None, f"{type(error).__name__}: {error}")

done = st.session_state.get(RESULT)
if done is not None and done[0] == code:
    _, found, error = done
    if error is not None:
        st.error(f"The fit failed: {error}", icon=":material/error:")
        data_chart(data, setup.species)
    else:
        results(setup, data, found, what == "the sample data")
else:
    if done is not None:
        st.info("The inputs changed since the last fit: press Fit to fit again.",
                icon=":material/refresh:")
    data_chart(data, setup.species)

with st.expander("The script", icon=":material/code:"):
    st.code(code, language="python")
