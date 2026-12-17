"""The getting started page: what the package models, how the app is laid out, and
the example setups, each a click away on the model equations page."""

from dataclasses import asdict

import streamlit as st

import model_equations as me

REPOSITORY = "https://github.com/Yuvraj2710/thermodynamic-reactions"
README = f"{REPOSITORY}#readme"

#: The width of the card of an example, in pixels: as many share a row as fit.
CARD_WIDTH = 320

st.title("Getting started")
st.markdown(
    "**thermodynamic-reactions** is a Python package for reaction source terms that are "
    "thermodynamically consistent, for chromatography and reactor models. A reversible "
    "reaction is given by its equilibrium constant $K(T)$ and its forward rate constant "
    "$k_f(T)$; the backward constant $k_r = k_f / K$ is always derived from them, so the "
    "kinetics cannot drift away from the equilibrium. Rates are written in activities, "
    "$a = \\gamma\\, c / c_{\\mathrm{ref}}$, so the salt and the temperature of the solution "
    "enter through the activity coefficients $\\gamma$.")

st.header("How this app works")
st.markdown(
    "Pick a setup in the sidebar of the **Model equations** page, and it sets out the "
    "equations the package solves for it. A setup is three choices, then the details "
    "they leave open:")
st.markdown(
    "- **Where the reaction runs.** In a *batch* the package simulates the reaction "
    "itself, at a set temperature, along a temperature programme, or with an energy "
    "balance. In a *column* a chromatography solver carries the transport, and the "
    "package writes the reaction group the solver reads: in the liquid, among bound "
    "states, or between the two.\n"
    "- **The reaction.** A *ThermodynamicReaction* has an equilibrium constant and a rate "
    "constant in activities. A *MassActionReaction* has forward and reverse constants in "
    "concentrations. An *EnzymaticReaction* runs one way at a Michaelis-Menten or Hill "
    "rate, which can depend on pH.\n"
    "- **The mode** of a ThermodynamicReaction. A *kinetic* reaction runs at its rate; an "
    "*equilibrium* reaction holds its equilibrium at every moment.\n"
    "- **The details**: how the constants change with temperature, the activity "
    "coefficients, and the ionic strength.")

st.header("Reading the equations")
st.markdown(
    "The **Equations** tab goes from the balances down to the constants in them: the mass "
    "balance, the rate law, the activities, and how each constant depends on temperature, "
    "with a chart of each law beside its equation. The **Symbols** tab lists every symbol "
    "with its unit and the argument of the package that gives it; a name links to its "
    "entry in the **API reference**. The equations download as LaTeX.")

st.header("Running the model")
st.markdown(
    "**The model in Python** tab has a script that builds the model of the setup, to "
    "download as a script or as a Jupyter notebook. For a batch the page runs it: change "
    "the conditions, press **Run it**, and plot the concentrations over time. Keep a run to "
    "compare it with the next, or sweep one condition over a range to see where each run "
    "ends.")

st.header("Buffers")
st.markdown(
    "The **Buffers** page takes a buffer the package ships, with its published pKa, "
    "enthalpy and heat capacity: acetate, phosphate, citrate, Tris, HEPES or MOPS. It "
    "draws how the buffer divides between its forms, its titration curve and its buffer "
    "capacity, at the temperature and salt picked, and gives the script that works them "
    "out.")

st.header("Fit to data")
st.markdown(
    "The **Fit to data** page fits the rate constant, the equilibrium constant and the "
    "activation energy of a reaction to measured concentrations by least squares, with "
    "their uncertainties. Try it on the sample data, made by the model with noise added, "
    "or upload your own as a CSV, and download the script that makes the fit.")

st.header("Start from an example")
st.caption("Each opens the model equations page at its setup.")


def _open(options: me.Options) -> None:
    st.session_state["setup"] = asdict(options)


with st.container(horizontal=True):
    for number, (name, options) in enumerate(me.EXAMPLES.items()):
        with st.container(border=True, width=CARD_WIDTH):
            st.markdown(f"**{name}**")
            st.caption(me.summary(options))
            if st.button("Open", key=f"open_example_{number}", icon=":material/arrow_forward:",
                         on_click=_open, args=(options,)):
                st.switch_page("equations_page.py")

st.header("More")
st.markdown(
    f"The package's [README]({README}) explains the model and walks through worked "
    f"examples, and its [repository]({REPOSITORY}) has the source. Install it with:")
st.code("pip install thermodynamic-reactions", language="sh")
