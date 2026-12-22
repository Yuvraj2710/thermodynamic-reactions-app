"""The equations behind a reaction setup, for the documentation app.

Nothing here imports Streamlit, so the tests check it on its own. A visitor's
choices are an Options, and sections() turns them into the equations, each with
the symbols it uses. latex_document() and python_script() turn them into the two
downloads. Each symbol names the Python argument it is given as and, in a column,
the solver field the bridge writes it to. The tests check that both exist.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import re
import sys
import textwrap
import threading
import warnings
from dataclasses import dataclass, fields, replace
from typing import Callable, Iterator, Optional

import numpy as np

R = 8.314462618  # J/(mol K), the gas constant the package uses
T_REF = 298.15   # K

#: Whether the app runs in the browser, on Pyodide, as the site has it.
IN_BROWSER = sys.platform == "emscripten"

SETTINGS = {
    "batch": "Batch at a set temperature",
    "energy_balance": "Batch with an energy balance",
    "liquid": "Column: in the liquid",
    "bound": "Column: among bound states",
    "cross_phase": "Column: between liquid and bound states",
}
COLUMN = ("liquid", "bound", "cross_phase")
REACTIONS = {
    "thermodynamic": "ThermodynamicReaction",
    "mass_action": "MassActionReaction",
    "enzymatic": "EnzymaticReaction",
}
MODES = {"kinetic": "Kinetic", "equil": "Equilibrium"}
RATE_LAWS = {"michaelis_menten": "Michaelis-Menten", "hill": "Hill"}
EQUILIBRIUM_CONSTANTS = {
    "fixed": "Fixed",
    "vant_hoff": "Van't Hoff",
    "vant_hoff_cp": "Van't Hoff with heat capacity",
    "polynomial": "Polynomial in T",
    "tabulated": "Tabulated",
}
RATE_CONSTANTS = {
    "fixed": "Fixed",
    "arrhenius": "Arrhenius",
    "polynomial": "Polynomial in T",
    "tabulated": "Tabulated",
}
ACTIVITIES = {
    "ideal": "Ideal",
    "debye_huckel": "Extended Debye-Hückel",
    "davies": "Davies",
    "sit": "SIT",
}
IONIC_STRENGTHS = {
    "ideal": "From the composition",
    "background": "Composition plus a background",
    "fixed": "Fixed",
}
BOOLEAN = {False: "No", True: "Yes"}


@dataclass(frozen=True)
class Options:
    """A reaction setup as the visitor picks it. Choices that do not apply are ignored."""

    setting: str = "batch"
    reaction: str = "thermodynamic"
    mode: str = "kinetic"
    rate_law: str = "michaelis_menten"
    ph_dependent: bool = False
    equilibrium_constant: str = "vant_hoff"
    rate_constant: str = "arrhenius"
    activity: str = "davies"
    permittivity: bool = True
    ionic_strength: str = "ideal"
    programme: bool = False
    heat_exchange: bool = False
    sections: bool = False

    @property
    def column(self) -> bool:
        return self.setting in COLUMN

    @property
    def kinetic(self) -> bool:
        return self.reaction != "thermodynamic" or self.mode == "kinetic"

    @property
    def has_equilibrium_constant(self) -> bool:
        return self.reaction == "thermodynamic"

    @property
    def has_rate_constant(self) -> bool:
        return self.reaction == "mass_action" or (
            self.reaction == "thermodynamic" and self.mode == "kinetic")

    @property
    def uses_activities(self) -> bool:
        return self.reaction == "thermodynamic" or (
            self.reaction == "enzymatic" and self.ph_dependent)

    @property
    def activity_model(self) -> str:
        """The activity model in effect: bound states alone are always ideal."""
        if not self.uses_activities or self.setting == "bound":
            return "ideal"
        return self.activity

    @property
    def ionic_strength_model(self) -> Optional[str]:
        """The ionic strength model, or None where no activity coefficient needs one."""
        return None if self.activity_model == "ideal" else self.ionic_strength


OPTION_NAMES = tuple(f.name for f in fields(Options))

#: Setups to start from, each a common use of the package, by what the sidebar shows.
EXAMPLES = {
    "Weak acid, kinetic, in a batch": Options(),
    "Weak acid at equilibrium, heated": Options(mode="equil", programme=True),
    "Batch with heat exchange": Options(setting="energy_balance", heat_exchange=True),
    "Enzyme with a pH optimum": Options(reaction="enzymatic", ph_dependent=True),
    "Mass action with fixed constants": Options(reaction="mass_action",
                                                rate_constant="fixed"),
    "Column, a temperature per section": Options(setting="liquid", sections=True),
    "Ion exchange between liquid and bound": Options(setting="cross_phase"),
}


def _only(choices: dict, *keys) -> dict:
    return {key: choices[key] for key in keys}


def choices(name: str, options: Options) -> Optional[dict]:
    """The choices for one option, given the options before it, or None where it does not apply.

    A column setting offers ThermodynamicReaction and MassActionReaction, the two the
    bridge writes to the solver's reaction model. It offers neither the equilibrium mode
    for a reaction with bound states nor a fixed ionic strength, which the bridge refuses.
    A MassActionReaction takes no activity coefficients in any setting, which is what the
    bridge requires of it in the liquid.
    """
    if name == "setting":
        return SETTINGS
    if name == "reaction":
        return _only(REACTIONS, "thermodynamic", "mass_action") if options.column else REACTIONS
    if name == "mode":
        if options.reaction != "thermodynamic":
            return None
        return _only(MODES, "kinetic") if options.setting in ("bound", "cross_phase") else MODES
    if name in ("rate_law", "ph_dependent"):
        if options.reaction != "enzymatic":
            return None
        return RATE_LAWS if name == "rate_law" else BOOLEAN
    if name == "equilibrium_constant":
        return EQUILIBRIUM_CONSTANTS if options.has_equilibrium_constant else None
    if name == "rate_constant":
        return RATE_CONSTANTS if options.has_rate_constant else None
    if name == "activity":
        return ACTIVITIES if options.uses_activities and options.setting != "bound" else None
    if name == "permittivity":
        return BOOLEAN if options.activity_model != "ideal" else None
    if name == "ionic_strength":
        if options.activity_model == "ideal":
            return None
        return _only(IONIC_STRENGTHS, "ideal", "background") if options.column else IONIC_STRENGTHS
    if name == "programme":
        return BOOLEAN if options.setting == "batch" else None
    if name == "heat_exchange":
        return BOOLEAN if options.setting == "energy_balance" else None
    if name == "sections":
        return BOOLEAN if options.column else None
    raise ValueError(f"No option is called {name!r}")


def normalise(options: Options) -> Options:
    """options with each choice that does not apply at its default, and the others allowed.

    A choice the options before it rule out falls back to the first one they allow.
    """
    defaults = Options()
    values: dict = {}
    for name in OPTION_NAMES:
        allowed = choices(name, replace(defaults, **values))
        value = getattr(options, name)
        if allowed is None:
            value = getattr(defaults, name)
        elif value not in allowed:
            value = next(iter(allowed))
        values[name] = value
    return Options(**values)


# ── the setup in an address ──────────────────────────────────────────────────

#: Every value each option can take, in any setup.
_ALL_VALUES = {
    "setting": SETTINGS, "reaction": REACTIONS, "mode": MODES, "rate_law": RATE_LAWS,
    "equilibrium_constant": EQUILIBRIUM_CONSTANTS, "rate_constant": RATE_CONSTANTS,
    "activity": ACTIVITIES, "ionic_strength": IONIC_STRENGTHS,
}
_TRUE, _FALSE = "yes", "no"


def to_query(options: Options) -> dict[str, str]:
    """The query parameters of an address that opens at options: the choices that
    differ from the defaults, so that the default setup has an address without any."""
    options, defaults = normalise(options), Options()
    query = {}
    for name in OPTION_NAMES:
        value = getattr(options, name)
        if value != getattr(defaults, name):
            query[name] = (_TRUE if value else _FALSE) if isinstance(value, bool) else value
    return query


def from_query(query: dict[str, str]) -> dict:
    """The choices query parameters name, leaving out what names no choice: a link
    from an older version of the page, or a mistyped one, opens what it can."""
    found = {}
    for name in OPTION_NAMES:
        value = query.get(name)
        if value is None:
            continue
        if isinstance(getattr(Options(), name), bool):
            if value in (_TRUE, _FALSE):
                found[name] = value == _TRUE
        elif value in _ALL_VALUES[name]:
            found[name] = value
    return found


def all_options() -> Iterator[Options]:
    """Every distinct setup the choices allow."""
    defaults = Options()

    def extend(values: dict, index: int) -> Iterator[Options]:
        if index == len(OPTION_NAMES):
            yield Options(**values)
            return
        name = OPTION_NAMES[index]
        allowed = choices(name, replace(defaults, **values))
        for value in (allowed if allowed is not None else [getattr(defaults, name)]):
            yield from extend({**values, name: value}, index + 1)

    yield from extend({}, 0)


# ── equations ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Symbol:
    """A symbol of the equations and where its value comes from.

    python is "Name:argument" for an argument of a class or function, or a dotted
    name for an attribute, method or object; field names the solver fields it is
    written to, separated by commas.
    """

    tex: str
    meaning: str
    unit: str = ""
    python: str = ""
    field: str = ""


@dataclass(frozen=True)
class Section:
    """A group of equations, with the text around them and the symbols they use."""

    title: str
    text: str
    equations: tuple[str, ...]
    symbols: tuple[Symbol, ...] = ()
    after: str = ""


U_C = r"\mathrm{mol\,m^{-3}}"
U_RATE = r"\mathrm{mol\,m^{-3}\,s^{-1}}"
U_K = r"\mathrm{K}"
U_H = r"\mathrm{J\,mol^{-1}}"
U_S = r"\mathrm{J\,mol^{-1}\,K^{-1}}"

SYMBOL_R = Symbol("R", "gas constant, 8.314462618", U_S)
SYMBOL_K = Symbol(r"K_j", "equilibrium constant of reaction $j$", "",
                  "ThermodynamicReaction:equilibrium_constant", "THERMO_KEQ")
SYMBOL_Q = Symbol(r"Q_j", r"reaction quotient, $\prod_i a_i^{\nu_{ij}}$")
SYMBOL_A = Symbol(r"a_i", "activity of species $i$")
SYMBOL_T = Symbol("T", "temperature", U_K, "simulate:T")
SYMBOL_L = Symbol("L", "conserved totals: its rows span the left null space of $S = (\\nu_{ij})$",
                  "", "ReactionModel.check_conservation")


def _reaction_class(o: Options) -> str:
    return REACTIONS[o.reaction]


def _phase_fields(o: Options, liquid: str) -> str:
    """The solver fields of a matrix with a liquid and a bound-state part, as the setting uses them."""
    return {"liquid": liquid, "bound": liquid + "_SOLID",
            "cross_phase": f"{liquid}, {liquid}_SOLID"}.get(o.setting, "")


def _stoichiometry_symbols(o: Options) -> tuple[Symbol, ...]:
    cls = _reaction_class(o)
    symbols = [Symbol(r"\nu_{ij}", "stoichiometric coefficient of species $i$ in reaction $j$",
                      "", f"{cls}:stoichiometry", _phase_fields(o, "THERMO_STOICHIOMETRY"))]
    if o.reaction != "enzymatic":
        fwd, bwd = (("MassActionReaction:exponent_fwd", "MassActionReaction:exponent_bwd")
                    if o.reaction == "mass_action" else ("", ""))
        symbols += [
            Symbol(r"e^{\mathrm{f}}_{ij}", "forward exponent", "", fwd,
                   _phase_fields(o, "THERMO_EXPONENTS_FWD")),
            Symbol(r"e^{\mathrm{b}}_{ij}", "backward exponent", "", bwd,
                   _phase_fields(o, "THERMO_EXPONENTS_BWD")),
        ]
    return tuple(symbols)


def _rate_symbol(o: Options) -> Symbol:
    return Symbol(r"\varphi_j", "rate of reaction $j$", U_RATE, f"{_reaction_class(o)}.flux")


def _temperature_text(o: Options) -> str:
    if o.programme:
        return ("The temperature follows a programme $T(t)$, given to `simulate` as a function "
                "`T=`, and every constant that depends on temperature follows it.")
    return "The temperature is a constant $T$, given to `simulate` as `T=`."


def _batch_balances(o: Options) -> Section:
    held = Symbol(r"\hat{c}_k", "concentration of a prescribed species", U_C, "simulate:prescribed")
    common = (Symbol("c_i", "concentration of species $i$; at the start, `c0`", U_C, "simulate:c0"),
              Symbol("t", "time", r"\mathrm{s}", "simulate:t_span"))
    prescribed = r"c_k(t) = \hat{c}_k(t) \quad \text{for each prescribed species } k"
    energy = o.setting == "energy_balance"
    after = ("The temperature follows the energy balance below, [eq:Energy balance]." if energy
             else _temperature_text(o))
    if o.kinetic:
        return Section(
            "Mass balances",
            "A well-mixed batch of constant volume holds $N$ species and $M$ reactions. Each "
            "species that is not prescribed changes at the net rate of the reactions it takes "
            "part in. `simulate` integrates the balances.",
            (r"\frac{\mathrm{d}c_i}{\mathrm{d}t} = \sum_{j=1}^{M} \nu_{ij}\,\varphi_j(\mathbf{c}, T),"
             r" \qquad i = 1, \dots, N",
             prescribed),
            common + (_rate_symbol(o), held) + (() if energy else (SYMBOL_T,)),
            after,
        )
    return Section(
        "Mass balances",
        "A well-mixed batch of constant volume holds $N$ species and $M$ reactions. An "
        "equilibrium reaction has no rate law of its own: it shifts at whatever rate $r_j$ "
        "keeps its equilibrium condition satisfied, so the balances are differential-"
        "algebraic. The composition stays on the equilibrium and keeps the totals the "
        "reactions conserve. `simulate` integrates them, and `solve_equilibrium` finds the "
        "equilibrium at one temperature.",
        (r"\frac{\mathrm{d}c_i}{\mathrm{d}t} = \sum_{j=1}^{M} \nu_{ij}\, r_j, \qquad "
         r"0 = \ln Q_j(\mathbf{a}) - \ln K_j(T)",
         r"L\,\mathbf{c}(t) = L\,\mathbf{c}(0), \qquad L\,S = 0",
         prescribed),
        common + (Symbol("r_j", "rate at which equilibrium reaction $j$ shifts", U_RATE),
                  SYMBOL_L, held) + (() if energy else (SYMBOL_T,)),
        after,
    )


def _column_balances(o: Options) -> Section:
    if o.setting == "liquid":
        if o.kinetic:
            equations = (r"r_i = \sum_{j=1}^{M} \nu_{ij}\,\varphi_j(\mathbf{c})",)
            text = ("The column solver carries the transport, and the reaction adds a source "
                    "term $r_i$ to the mass balance of the liquid its group belongs to: a "
                    "`liquid_reaction_XXX` group of the unit for its bulk liquid, or of a "
                    "particle type for the liquid in its pores.")
            symbols = (Symbol("r_i", "source term of species $i$", U_RATE),
                       Symbol("c_i", "concentration of species $i$ in the liquid", U_C))
        else:
            equations = (r"0 = \ln Q_j(\mathbf{a}) - \ln K_j",)
            text = ("The column solver carries the transport. With `IS_KINETIC` set to 0 the "
                    "reaction is an algebraic constraint on the liquid of its group, which the "
                    "solver imposes through its conserved-moiety reformulation; it works in the "
                    "liquid only.")
            symbols = (Symbol("c_i", "concentration of species $i$ in the liquid", U_C),)
        return Section("Source term in the column", text, equations, symbols)

    bound_state = Symbol("q_k", "concentration of bound state $k$, per solid volume", U_C)
    bound_coefficient = Symbol(r"\nu^{\mathrm{s}}_{kj}",
                               "stoichiometric coefficient of bound state $k$ in reaction $j$",
                               "", f"{_reaction_class(o)}:stoichiometry",
                               "THERMO_STOICHIOMETRY_SOLID")
    if o.setting == "bound":
        return Section(
            "Source term in the column",
            "The reaction runs among the bound states of a particle type, in a "
            "`solid_reaction_XXX` group, and adds to the balance of each bound state. Both "
            "sides of the balance are in the solid, so no volume ratio enters.",
            (r"r^{\mathrm{s}}_k = \sum_{j=1}^{M} \nu^{\mathrm{s}}_{kj}\,\varphi_j(\mathbf{q})",),
            (Symbol(r"r^{\mathrm{s}}_k", "source term of bound state $k$", U_RATE),
             bound_state, bound_coefficient),
        )
    return Section(
        "Source term in the column",
        "The reaction runs between the liquid in the pores of a particle type and its bound "
        "states, in a `cross_phase_reaction_XXX` group. Its rate is per liquid volume and a "
        "bound state is held per solid volume, so the bound rows carry the phase ratio "
        "$\\beta$: the moles the liquid gives up are those the bound states take up.",
        (r"r_i = \sum_{j=1}^{M} \nu_{ij}\,\varphi_j(\mathbf{c}, \mathbf{q}), \qquad "
         r"r^{\mathrm{s}}_k = \beta \sum_{j=1}^{M} \nu^{\mathrm{s}}_{kj}\,\varphi_j(\mathbf{c}, \mathbf{q})",
         r"\beta = \frac{V^{\mathrm{l}}}{V^{\mathrm{s}}} = \frac{\varepsilon_{\mathrm{p}}}{1 - \varepsilon_{\mathrm{p}}}"),
        (Symbol("r_i", "source term of species $i$ in the liquid", U_RATE),
         Symbol(r"r^{\mathrm{s}}_k", "source term of bound state $k$", U_RATE),
         Symbol("c_i", "concentration of species $i$ in the pore liquid", U_C),
         bound_state, bound_coefficient,
         Symbol(r"\beta", "phase ratio, liquid volume per solid volume", "",
                "to_simulator_reaction:phase_ratio", "THERMO_PHASE_RATIO"),
         Symbol(r"\varepsilon_{\mathrm{p}}", "particle porosity")),
        "In a stirred tank whose particles are in rapid equilibrium with its liquid, "
        "$\\beta = V^{\\mathrm{l}} / (V^{\\mathrm{s}} d_j)$ instead, for as long as the liquid "
        "volume stays where it started.",
    )


def _column_temperature(o: Options) -> Section:
    temperature = Symbol("T", "operating temperature", U_K, "to_simulator_reaction:T",
                         "THERMO_TEMPERATURE")
    if o.reaction == "mass_action":
        names = [r"k_{f,j}", r"k_{r,j}"]
    else:
        names = [r"K_j", r"k_{f,j}"] if o.kinetic else [r"K_j"]
    constants = r" \text{ and } ".join(names)
    if o.sections:
        return Section(
            "Temperature",
            "The solver has no energy balance, so the temperature is a setting. With one "
            "temperature for each section of the simulation, `to_simulator_reaction` evaluates "
            f"${constants}$ at each and writes the values section by section; the simulation "
            "needs as many sections as there are temperatures.",
            (r", \qquad ".join(rf"{n}^{{(s)}} = {n}\bigl(T^{{(s)}}\bigr)" for n in names)
             + r", \qquad s = 1, \dots, n_{\mathrm{sec}}",),
            (replace(temperature, tex="T^{(s)}", meaning="temperature of section $s$"),),
        )
    return Section(
        "Temperature",
        "The solver has no energy balance, so the temperature is a setting: "
        f"`to_simulator_reaction` evaluates ${constants}$ at it and writes them as numbers.",
        (r", \qquad ".join(f"{n} = {n}(T)" for n in names),),
        (temperature,),
    )


def _energy_balance(o: Options) -> Section:
    exchange = r" + \frac{UA}{V}\,\bigl(T_{\mathrm{s}} - T\bigr)" if o.heat_exchange else ""
    equations = [
        r"\rho C_p\,\frac{\mathrm{d}T}{\mathrm{d}t} = -\sum_{j=1}^{M} \Delta_{\mathrm{r}} H_j(T)\, r_j"
        + exchange,
        r"\rho C_p = \sum_{k \in \text{solvents}} x_k\,\frac{\rho_k}{M_k}\,C_{p,k}",
    ]
    symbols = [
        Symbol(r"\rho C_p", "heat capacity per volume", r"\mathrm{J\,m^{-3}\,K^{-1}}",
               "ReactionModel.volumetric_heat_capacity"),
        Symbol("x_k", "volume fraction of solvent $k$", "", "simulate:solvent_composition"),
        Symbol(r"C_{p,k}", "molar heat capacity of solvent $k$", U_S, "Solvent:heat_capacity"),
        Symbol(r"\rho_k", "density of solvent $k$", r"\mathrm{kg\,m^{-3}}", "Solvent:density"),
        Symbol("M_k", "molar mass of solvent $k$", r"\mathrm{kg\,mol^{-1}}", "Solvent:molar_mass"),
        Symbol(r"T(0)", "starting temperature", U_K, "simulate:T"),
    ]
    text = ("Temperature becomes a state of the batch, starting from `T`. The solvents give "
            "the heat capacity, dilute solutes none, and each reaction gives off its "
            "reaction enthalpy as it runs.")
    if o.kinetic:
        equations.append(r"r_j = \varphi_j(\mathbf{c}, T)")
        symbols.append(Symbol("r_j", "rate of reaction $j$", U_RATE))
    else:
        equations.append(
            r"\frac{\partial g_j}{\partial \mathbf{c}} \cdot \frac{\mathrm{d}\mathbf{c}}{\mathrm{d}t}"
            r" + \frac{\partial g_j}{\partial T}\,\frac{\mathrm{d}T}{\mathrm{d}t} = 0, \qquad "
            r"g_j = \ln Q_j(\mathbf{a}) - \ln K_j(T)")
        text += (" An equilibrium reaction shifts as the temperature moves its constraint, at the "
                 "rate $r_j$ that keeps $g_j = 0$, and the heat of that shift counts: it acts as a "
                 "heat capacity of its own.")
    if o.reaction == "thermodynamic":
        equations.append(r"\Delta_{\mathrm{r}} H_j(T) = R\,T^2\,\frac{\mathrm{d}\ln K_j}{\mathrm{d}T}")
        symbols += [Symbol(r"\Delta_{\mathrm{r}} H_j", "reaction enthalpy", U_H,
                           "ThermodynamicReaction.reaction_enthalpy"), SYMBOL_R]
    elif o.reaction == "mass_action":
        equations.append(r"\Delta_{\mathrm{r}} H_j(T) = R\,T^2\,\frac{\mathrm{d}}{\mathrm{d}T}"
                         r"\ln\frac{k_{f,j}(T)}{k_{r,j}(T)}")
        text += (" A mass-action reaction takes its enthalpy from the temperature dependence of "
                 "$k_f/k_r$, unless it is given as `enthalpy=`.")
        symbols += [Symbol(r"\Delta_{\mathrm{r}} H_j", "reaction enthalpy", U_H,
                           "MassActionReaction:enthalpy"), SYMBOL_R]
    else:
        text += (" A rate law carries no thermodynamics, so the reaction enthalpy is given as "
                 "`enthalpy=`.")
        symbols.append(Symbol(r"\Delta_{\mathrm{r}} H_j", "reaction enthalpy", U_H,
                              "EnzymaticReaction:enthalpy"))
    if o.heat_exchange:
        symbols += [Symbol("UA/V", "heat exchanged per volume and kelvin of difference",
                           r"\mathrm{W\,m^{-3}\,K^{-1}}", "simulate:heat_transfer"),
                    Symbol(r"T_{\mathrm{s}}", "temperature of the bath or jacket", U_K,
                           "simulate:T_surroundings")]
        after = ("`simulate(..., solvent_composition=...)` turns the balance on, `heat_transfer` "
                 "gives $UA/V$, and `T_surroundings` gives $T_{\\mathrm{s}}$, a number or a "
                 "programme, which defaults to the starting temperature.")
    else:
        after = ("`simulate(..., solvent_composition=...)` turns the balance on. Without "
                 "`heat_transfer` the batch is adiabatic.")
    return Section("Energy balance", text, tuple(equations), tuple(symbols), after)


def _rate_law(o: Options) -> Section:
    exponents = (r"e^{\mathrm{f}}_{ij} = \max(-\nu_{ij}, 0), \qquad "
                 r"e^{\mathrm{b}}_{ij} = \max(\nu_{ij}, 0)")
    if o.reaction == "thermodynamic" and o.kinetic:
        return Section(
            "Reaction rate",
            "Mass action in activities. The backward rate constant is not a parameter of its "
            "own: it is $k_{f,j}/K_j$, so the rate vanishes exactly where the reaction quotient "
            "$Q_j$ reaches $K_j$, and detailed balance holds by construction.",
            (r"\varphi_j = k_{f,j}(T) \prod_{i} a_i^{\,e^{\mathrm{f}}_{ij}} - "
             r"\frac{k_{f,j}(T)}{K_j(T)} \prod_{i} a_i^{\,e^{\mathrm{b}}_{ij}}",
             r"Q_j = \prod_{i} a_i^{\,\nu_{ij}}",
             exponents),
            (_rate_symbol(o),
             Symbol(r"k_{f,j}", "forward rate constant", U_RATE,
                    "ThermodynamicReaction:rate_constant", "THERMO_KFWD" if o.column else ""),
             replace(SYMBOL_K, field=SYMBOL_K.field if o.column else ""), SYMBOL_Q, SYMBOL_A)
            + _stoichiometry_symbols(o),
            "The reaction string, such as `\"HAc <-> Ac- + H+\"`, gives the stoichiometric "
            "coefficients $\\nu_{ij}$: negative for the reactants, positive for the products. "
            "`mode=\"kinetic\"` takes both constants.",
        )
    if o.reaction == "thermodynamic":
        return Section(
            "Equilibrium condition",
            "An equilibrium reaction has no rate law: it holds its reaction quotient at the "
            "equilibrium constant at every moment. `mode=\"equil\"` takes only the "
            "equilibrium constant.",
            (r"\ln Q_j(\mathbf{a}) = \sum_{i} \nu_{ij} \ln a_i = \ln K_j(T)",),
            (replace(SYMBOL_K, field=SYMBOL_K.field if o.column else ""), SYMBOL_Q, SYMBOL_A)
            + _stoichiometry_symbols(o)[:1],
            "The reaction string, such as `\"HAc <-> Ac- + H+\"`, gives the stoichiometric "
            "coefficients $\\nu_{ij}$: negative for the reactants, positive for the products."
            + (" The solver reads `IS_KINETIC` 0 for it, and `THERMO_KFWD` cancels out of the "
               "constraint." if o.column else ""),
        )
    if o.reaction == "mass_action":
        text = ("Mass action in concentrations, with forward and backward rate constants of their "
                "own. Nothing ties $k_{f,j}/k_{r,j}$ to an equilibrium constant, and activities do "
                "not enter. A reaction written with `->` runs one way, without the backward term.")
        equations = [r"\varphi_j = k_{f,j}(T) \prod_{i} c_i^{\,e^{\mathrm{f}}_{ij}} - "
                     r"k_{r,j}(T) \prod_{i} c_i^{\,e^{\mathrm{b}}_{ij}}",
                     exponents]
        symbols = [_rate_symbol(o),
                   Symbol(r"k_{f,j}", "forward rate constant, in "
                          "$\\mathrm{(mol\\,m^{-3})^{1-n}\\,s^{-1}}$ for a forward order $n$", "",
                          "MassActionReaction:kf"),
                   Symbol(r"k_{r,j}", "backward rate constant", "", "MassActionReaction:kr")]
        if o.column:
            text += (" The solver's reaction model takes the rate in activities instead, "
                     "$a_i = c_i / c^{\\circ}_i$ with unit coefficients, with a forward constant "
                     "$k^{\\mathrm{s}}_{f,j}$ and a backward one "
                     "$k^{\\mathrm{s}}_{f,j} / K^{\\mathrm{s}}_j$. `to_simulator_reaction` writes "
                     "them so that the rate stays the same, and refuses a MassActionReaction on "
                     "the liquid under an activity model other than `ActivityCoefficientIdeal`, "
                     "whose coefficients would change it.")
            equations += [
                r"k^{\mathrm{s}}_{f,j} = k_{f,j}(T) \prod_{i} "
                r"\bigl(c^{\circ}_i\bigr)^{e^{\mathrm{f}}_{ij}}",
                r"K^{\mathrm{s}}_j = \frac{k_{f,j}(T)}{k_{r,j}(T)} \prod_{i} "
                r"\bigl(c^{\circ}_i\bigr)^{e^{\mathrm{f}}_{ij} - e^{\mathrm{b}}_{ij}}",
            ]
            symbols += [
                Symbol(r"k^{\mathrm{s}}_{f,j}", "forward rate constant the solver reads", U_RATE,
                       "", "THERMO_KFWD"),
                Symbol(r"K^{\mathrm{s}}_j", "equilibrium constant the solver reads", "", "",
                       "THERMO_KEQ"),
                Symbol(r"c^{\circ}_i", "reference concentration of species $i$", U_C,
                       "Species.c_ref", _phase_fields(o, "THERMO_CREF")),
            ]
        return Section(
            "Reaction rate", text, tuple(equations), tuple(symbols) + _stoichiometry_symbols(o),
            "The exponents default to these; `exponent_fwd` and `exponent_bwd` give others.",
        )
    base = (r"v = \frac{V_{\max}\, c_S}{K_m + c_S}" if o.rate_law == "michaelis_menten"
            else r"v = \frac{V_{\max}\, c_S^{\,n}}{K_m^{\,n} + c_S^{\,n}}")
    law = "MichaelisMenten" if o.rate_law == "michaelis_menten" else "HillRate"
    symbols = [_rate_symbol(o),
               Symbol("v", "rate of the rate law", U_RATE, "EnzymaticReaction:rate"),
               Symbol(r"V_{\max}", "maximum rate", U_RATE, f"{law}:Vmax"),
               Symbol("K_m", "substrate concentration at half the maximum rate", U_C, f"{law}:Km"),
               Symbol("c_S", "concentration of the substrate", U_C, f"{law}:substrate")]
    if o.rate_law == "hill":
        symbols.append(Symbol("n", "Hill coefficient", "", "HillRate:n"))
    symbols += _stoichiometry_symbols(o)
    text = ("A saturation rate law sets the rate from the concentration $c_S$ of the substrate. "
            "The reaction runs until the substrate is used up, and has no equilibrium.")
    if not o.ph_dependent:
        return Section("Reaction rate", text, (r"\varphi_j = v", base), tuple(symbols))
    symbols += [
        Symbol(r"f", "active fraction of the enzyme", "", "BellModulator.factor"),
        Symbol(r"\mathrm{p}K_{a1}", "lower pKa of the enzyme", "", "BellModulator:pKa1"),
        Symbol(r"\mathrm{p}K_{a2}", "upper pKa of the enzyme", "", "BellModulator:pKa2"),
        Symbol(r"a_{\mathrm{H^+}}", "activity of the proton species", "",
               "BellModulator:proton_species"),
    ]
    return Section(
        "Reaction rate",
        text + " `ModulatedRate` scales it by the active fraction $f$ of an enzyme with two "
        "ionisable groups, from `BellModulator`: the enzyme works only in its intermediate "
        "protonation state, so $f$ peaks between the two pKa values.",
        (r"\varphi_j = f(\mathrm{pH})\, v", base,
         r"f(\mathrm{pH}) = \frac{1}{1 + 10^{\,\mathrm{p}K_{a1} - \mathrm{pH}} + "
         r"10^{\,\mathrm{pH} - \mathrm{p}K_{a2}}}, \qquad \mathrm{pH} = -\log_{10} a_{\mathrm{H^+}}"),
        tuple(symbols),
    )


def _activities(o: Options) -> Section:
    gamma = Symbol(r"\gamma_i", "activity coefficient of species $i$", "",
                   "ReactionModel:activity_coefficient",
                   "THERMO_ACTIVITY_MODEL" if o.column else "")
    reference = Symbol(r"c^{\circ}_i", "reference concentration of species $i$", U_C,
                       "Species.c_ref", "THERMO_CREF" if o.column else "")
    liquid = r"a_i = \gamma_i\,\frac{c_i}{c^{\circ}_i}"
    ideal = (r"\gamma_i = 1",) if o.activity_model == "ideal" else ()
    q_reference = Symbol(r"q^{\circ}_k", "reference concentration of bound state $k$", U_C,
                         "Species.c_ref", "THERMO_CREF_SOLID")
    bound_state = Symbol("q_k", "concentration of bound state $k$, per solid volume", U_C)
    if o.setting == "bound":
        return Section(
            "Activities",
            "A bound state has an ideal activity, referred to $q^{\\circ}_k$, and no charge.",
            (r"a_k = \frac{q_k}{q^{\circ}_k}",),
            (SYMBOL_A, bound_state, q_reference),
            "`to_simulator_reaction` writes each bound species' `c_ref` as $q^{\\circ}_k$.",
        )
    if o.setting == "cross_phase":
        return Section(
            "Activities",
            "Rates are written in activities. A species in the liquid is referred to "
            "1 mol/L and corrected by its activity coefficient; a bound state has an ideal "
            "activity and no charge.",
            (liquid + r", \qquad c^{\circ}_i = 1000\ \mathrm{mol\,m^{-3}}",
             r"a_k = \frac{q_k}{q^{\circ}_k}, \qquad q^{\circ}_k = \beta\, c^{\circ}_k") + ideal,
            (SYMBOL_A, gamma, reference, bound_state, q_reference),
            "The Python model holds a bound species per liquid volume, as a batch of both "
            "phases has to for its balances to close, so the bridge writes "
            "$q^{\\circ}_k = \\beta\\,c^{\\circ}_k$.",
        )
    if o.column:
        return Section(
            "Activities",
            "Rates and equilibrium conditions are written in activities: concentrations "
            "referred to 1 mol/L and corrected by an activity coefficient.",
            (liquid + r", \qquad c^{\circ}_i = 1000\ \mathrm{mol\,m^{-3}}",) + ideal,
            (SYMBOL_A, gamma, reference),
        )
    return Section(
        "Activities",
        "Rates and equilibrium conditions are written in activities: concentrations referred "
        "to a standard and corrected by an activity coefficient. A solute is referred to "
        "1 mol/L, the Henry convention, and a solvent to its pure concentration, the Raoult "
        "convention, so pure water has unit activity.",
        (liquid,
         r"c^{\circ}_i = \begin{cases} 1000\ \mathrm{mol\,m^{-3}} & \text{solute} \\ "
         r"\rho_i / M_i & \text{solvent} \end{cases}") + ideal,
        (SYMBOL_A, gamma, reference,
         Symbol(r"\rho_i", "density of solvent $i$", r"\mathrm{kg\,m^{-3}}", "Solvent:density"),
         Symbol("M_i", "molar mass of solvent $i$", r"\mathrm{kg\,mol^{-1}}", "Solvent:molar_mass")),
    )


def _activity_coefficients(o: Options) -> Section:
    model = o.activity_model
    column = o.column
    cls = {"debye_huckel": "ActivityCoefficientDebyeHuckel", "davies": "ActivityCoefficientDavies",
           "sit": "ActivityCoefficientSIT"}[model]
    a_dh = Symbol(r"A_{\mathrm{DH}}", "Debye-Hückel coefficient", r"\mathrm{L^{1/2}\,mol^{-1/2}}",
                  f"{cls}:A", "THERMO_DH_A" if column else "")
    charge = Symbol("z_i", "charge number of species $i$", "", "Component:charge",
                    "THERMO_CHARGE" if column else "")
    reduced = Symbol(r"\tilde{I}", "ionic strength in mol/L", r"\mathrm{mol\,L^{-1}}")
    scaled = r"\tilde{I} = \frac{I}{1000\ \mathrm{mol\,m^{-3}}}"
    if model == "debye_huckel":
        return Section(
            "Activity coefficients: extended Debye-Hückel",
            "Valid to an ionic strength of about 0.1 mol/L.",
            (r"\log_{10}\gamma_i = -A_{\mathrm{DH}}\, z_i^2\, "
             r"\frac{\sqrt{\tilde{I}}}{1 + B\,\mathring{a}\,\sqrt{\tilde{I}}}", scaled),
            (a_dh,
             Symbol("B", "Debye-Hückel coefficient", r"\mathrm{m^{-1}}", f"{cls}:B",
                    "THERMO_DH_B" if column else ""),
             Symbol(r"\mathring{a}", "effective ion diameter", r"\mathrm{m}", f"{cls}:a_ion",
                    "THERMO_DH_A_ION" if column else ""),
             charge, reduced),
        )
    if model == "davies":
        return Section(
            "Activity coefficients: Davies",
            "Valid to an ionic strength of about 0.5 mol/L.",
            (r"\log_{10}\gamma_i = -A_{\mathrm{DH}}\, z_i^2 \left(\frac{\sqrt{\tilde{I}}}"
             r"{1 + \sqrt{\tilde{I}}} - 0.3\,\tilde{I}\right)", scaled),
            (a_dh, charge, reduced),
        )
    return Section(
        "Activity coefficients: specific ion interaction theory (SIT)",
        "Valid to an ionic strength of about 3.5 mol/L. A Debye-Hückel term with "
        "$B\\mathring{a} = 1.5$ and a sum of interactions with the ions of opposite charge. "
        "The sum runs over the species of the model, so the ions of a salt medium count only "
        "as species of it; a background ionic strength enters $D$ alone.",
        (r"\log_{10}\gamma_i = -z_i^2\, D + \sum_{k} \varepsilon(i,k)\, m_k, \qquad "
         r"D = \frac{A_{\mathrm{DH}}\,\sqrt{\tilde{I}}}{1 + B\mathring{a}\,\sqrt{\tilde{I}}}",
         r"m_k = \frac{c_k}{1000\ \mathrm{mol\,m^{-3}}}\ \mathrm{mol\,kg^{-1}}, \qquad " + scaled),
        (a_dh,
         Symbol(r"\varepsilon(i,k)", "interaction coefficient of species $i$ and $k$",
                r"\mathrm{kg\,mol^{-1}}", f"{cls}:epsilon", "THERMO_SIT_EPSILON" if column else ""),
         Symbol(r"B\mathring{a}", "Debye-Hückel term's $B$ times ion size",
                r"\mathrm{kg^{1/2}\,mol^{-1/2}}", f"{cls}:Ba", "THERMO_SIT_BA" if column else ""),
         Symbol("m_k", "molality of species $k$, from its concentration", r"\mathrm{mol\,kg^{-1}}"),
         charge, reduced),
        "Concentrations stand in for molalities: molality is the higher by 2 % in 1 mol/L NaCl "
        "and by 6 % in 3 mol/L. `common.SIT_EPSILON` has the values for the ions of the common "
        "buffers with Na+, K+ and Cl-.",
    )


def _permittivity(o: Options) -> Section:
    model = o.activity_model
    cls = {"debye_huckel": "ActivityCoefficientDebyeHuckel", "davies": "ActivityCoefficientDavies",
           "sit": "ActivityCoefficientSIT"}[model]
    ratio = r"\left(\frac{\varepsilon_{r,25}\cdot 298.15\ \mathrm{K}}{\varepsilon_r(T)\,T}\right)"
    if not o.permittivity:
        equations = [r"A_{\mathrm{DH}} = 0.509\ \mathrm{L^{1/2}\,mol^{-1/2}}"]
        if model == "debye_huckel":
            equations.append(r"B = 3.28 \times 10^{9}\ \mathrm{m^{-1}}")
        return Section(
            "Temperature and the solvent",
            "Without a permittivity the coefficients keep their values for water at "
            "$25\\,{}^{\\circ}\\mathrm{C}$ at every temperature, and the model warns when it runs "
            "more than 5 K away from that.",
            tuple(equations),
        )
    equations = [r"A_{\mathrm{DH}}(T) = A_{\mathrm{DH},25}\," + ratio + r"^{3/2}"]
    if model == "debye_huckel":
        equations.append(r"B(T) = B_{25}\," + ratio + r"^{1/2}")
    equations.append(r"\varepsilon_r(T) = 87.740 - 0.40008\,\vartheta + 9.398 \times 10^{-4}\,"
                     r"\vartheta^2 - 1.410 \times 10^{-6}\,\vartheta^3, \qquad "
                     r"\vartheta = T/\mathrm{K} - 273.15")
    source = ("A model with no `epsilon_r` of its own takes the permittivity of the model's "
              "single solvent, as `common.water` carries it." if not o.column else
              "A column model has no solvent species, so the permittivity is given to the "
              "activity model as `epsilon_r`, and the bridge writes the coefficients at the "
              "temperature of each section.")
    kept = (" $B\\mathring{a}$ and $\\varepsilon(i,k)$ keep their values at "
            "$25\\,{}^{\\circ}\\mathrm{C}$." if model == "sit" else "")
    return Section(
        "Temperature and the solvent",
        "The coefficients follow the relative permittivity $\\varepsilon_r$ of the solvent, "
        "here water's. " + source + kept,
        tuple(equations),
        (Symbol(r"\varepsilon_r", "relative permittivity of the solvent", "",
                f"{cls}:epsilon_r" if o.column else "Solvent:relative_permittivity"),
         Symbol(r"\varepsilon_{r,25}", "relative permittivity of water at 25 °C, 78.30"),
         Symbol(r"\vartheta", "temperature in degrees Celsius")),
        "$A_{\\mathrm{DH},25} = 0.509$ is the default `A`, which belongs to water at "
        "$25\\,{}^{\\circ}\\mathrm{C}$, so results at that temperature are unchanged.",
    )


def _ionic_strength(o: Options) -> Section:
    symbols = [Symbol("I", "ionic strength", U_C, "ReactionModel:ionic_strength")]
    if o.ionic_strength_model == "ideal":
        equations = (r"I = \frac{1}{2} \sum_{i} z_i^2\, c_i",)
        text = "From the charges of the species."
    elif o.ionic_strength_model == "background":
        equations = (r"I = I_{\mathrm{bg}} + \frac{1}{2} \sum_{i} z_i^2\, c_i",)
        text = ("From the charges of the species, on top of a background for the ions the "
                "model does not track.")
        symbols.append(Symbol(r"I_{\mathrm{bg}}", "background ionic strength", U_C,
                              "IonicStrengthBackground:I_bg",
                              "THERMO_IONIC_STRENGTH_BG" if o.column else ""))
    else:
        equations = (r"I = I_{\mathrm{fix}}",)
        text = "Held at a set value, whatever the composition."
        symbols.append(Symbol(r"I_{\mathrm{fix}}", "fixed ionic strength", U_C, "IonicStrengthFixed:I"))
    after = ("The solver always adds the composition to `THERMO_IONIC_STRENGTH_BG`, so a "
             "column takes no fixed ionic strength." if o.column else "")
    return Section("Ionic strength", text, equations, tuple(symbols), after)


def _equilibrium_constant(o: Options) -> Section:
    form = o.equilibrium_constant
    enthalpy = Symbol(r"\Delta_{\mathrm{r}} H^{\circ}_j", "standard reaction enthalpy", U_H)
    entropy = Symbol(r"\Delta_{\mathrm{r}} S^{\circ}_j", "standard reaction entropy", U_S)
    reference = Symbol(r"T_{\mathrm{ref}}", "reference temperature", U_K)
    pka = Symbol(r"\mathrm{p}K_{a,j}", "pKa at the reference temperature", "", "pKa:value")
    if form == "fixed":
        return Section(
            "Equilibrium constant",
            "The same at every temperature: `EquilibriumConstant(K_eq)`, or `pKa(value)` for "
            "an acid.",
            (r"K_j(T) = K_j", r"K_j = 10^{-\mathrm{p}K_{a,j}}"),
            (replace(SYMBOL_K, python="EquilibriumConstant:K_eq"), pka),
        )
    if form == "vant_hoff":
        cls = "EquilibriumConstantVantHoff"
        return Section(
            "Equilibrium constant: van't Hoff",
            "A constant reaction enthalpy and entropy. `pKa(value, dH)` builds the same from a "
            "pKa at $T_{\\mathrm{ref}}$, with "
            "$\\Delta_{\\mathrm{r}} S^{\\circ}_j = \\Delta_{\\mathrm{r}} H^{\\circ}_j / T_{\\mathrm{ref}}"
            " - R \\ln 10\\;\\mathrm{p}K_{a,j}$.",
            (r"\ln K_j(T) = -\frac{\Delta_{\mathrm{r}} H^{\circ}_j}{R\,T} + "
             r"\frac{\Delta_{\mathrm{r}} S^{\circ}_j}{R}",
             r"\ln K_j(T) = -\ln 10\;\mathrm{p}K_{a,j} - \frac{\Delta_{\mathrm{r}} H^{\circ}_j}{R}"
             r"\left(\frac{1}{T} - \frac{1}{T_{\mathrm{ref}}}\right)"),
            (replace(enthalpy, python=f"{cls}:dH"), replace(entropy, python=f"{cls}:dS"),
             replace(reference, python="pKa:T_ref"), pka, SYMBOL_R),
        )
    if form == "vant_hoff_cp":
        cls = "EquilibriumConstantVantHoffCp"
        return Section(
            "Equilibrium constant: van't Hoff with heat capacity",
            "Kirchhoff's correction: the reaction enthalpy and entropy change with temperature "
            "at the reaction heat capacity. `pKa(value, dH, dCp=...)` builds the same from a pKa "
            "at $T_{\\mathrm{ref}}$, as `common` does for its buffers.",
            (r"\Delta_{\mathrm{r}} H^{\circ}_j(T) = \Delta_{\mathrm{r}} H^{\circ}_{j} + "
             r"\Delta_{\mathrm{r}} C^{\circ}_{p,j}\,(T - T_{\mathrm{ref}}), \qquad "
             r"\Delta_{\mathrm{r}} S^{\circ}_j(T) = \Delta_{\mathrm{r}} S^{\circ}_{j} + "
             r"\Delta_{\mathrm{r}} C^{\circ}_{p,j} \ln\frac{T}{T_{\mathrm{ref}}}",
             r"\ln K_j(T) = -\frac{\Delta_{\mathrm{r}} H^{\circ}_j(T)}{R\,T} + "
             r"\frac{\Delta_{\mathrm{r}} S^{\circ}_j(T)}{R}"),
            (replace(enthalpy, meaning="standard reaction enthalpy at $T_{\\mathrm{ref}}$",
                     python=f"{cls}:dH"),
             replace(entropy, meaning="standard reaction entropy at $T_{\\mathrm{ref}}$",
                     python=f"{cls}:dS"),
             Symbol(r"\Delta_{\mathrm{r}} C^{\circ}_{p,j}", "standard reaction heat capacity", U_S,
                    f"{cls}:dCp"),
             replace(reference, python=f"{cls}:T_ref"), SYMBOL_R),
        )
    if form == "polynomial":
        return Section(
            "Equilibrium constant: polynomial",
            "The logarithm of the constant as a polynomial in temperature, coefficients in "
            "ascending order.",
            (r"\ln K_j(T) = \sum_{k=0}^{n} \alpha_k\, T^k",),
            (Symbol(r"\alpha_k", "coefficient of $T^k$", r"\mathrm{K^{-k}}",
                    "EquilibriumConstantPolynomial:coeffs"),),
        )
    return Section(
        "Equilibrium constant: tabulated",
        "Interpolated linearly between tabulated values; outside the table it stays at the "
        "values at its ends.",
        (r"K_j(T) = K_n + \frac{K_{n+1} - K_n}{T_{n+1} - T_n}\,(T - T_n), \qquad "
         r"T_n \le T \le T_{n+1}",),
        (Symbol("T_n", "tabulated temperatures, increasing", U_K, "EquilibriumConstantTabulated:T_data"),
         Symbol("K_n", "tabulated equilibrium constants", "", "EquilibriumConstantTabulated:K_data")),
    )


def _rate_constant(o: Options) -> Section:
    form = o.rate_constant
    both = o.reaction == "mass_action"
    title = "Rate constants" if both else "Rate constant"
    unit = ("Both are in concentration units, and $k_{r,j}$ takes the same forms as $k_{f,j}$, "
            "independently of it." if both else
            "$k_{f,j}$ is in $\\mathrm{mol\\,m^{-3}\\,s^{-1}}$, since activities have no unit.")
    if form == "fixed":
        return Section(title, "The same at every temperature. " + unit,
                       (r"k_{f,j}(T) = k_{f,j}",),
                       (Symbol(r"k_{f,j}", "forward rate constant", "", "RateConstantFixed:kf_value"),))
    if form == "arrhenius":
        return Section(
            f"{title}: Arrhenius",
            "An activation energy. " + unit,
            (r"k_{f,j}(T) = A_j \exp\left(-\frac{E_{a,j}}{R\,T}\right)",),
            (Symbol("A_j", "pre-exponential factor, in the unit of $k_{f,j}$", "",
                    "RateConstantArrhenius:A"),
             Symbol(r"E_{a,j}", "activation energy", U_H, "RateConstantArrhenius:Ea"), SYMBOL_R),
        )
    if form == "polynomial":
        return Section(
            f"{title}: polynomial",
            "The logarithm of the constant as a polynomial in temperature, coefficients in "
            "ascending order. " + unit,
            (r"\ln k_{f,j}(T) = \sum_{k=0}^{n} b_k\, T^k",),
            (Symbol("b_k", "coefficient of $T^k$", r"\mathrm{K^{-k}}", "RateConstantPolynomial:coeffs"),),
        )
    return Section(
        f"{title}: tabulated",
        "Interpolated linearly between tabulated values; outside the table it stays at the "
        "values at its ends. " + unit,
        (r"k_{f,j}(T) = k_n + \frac{k_{n+1} - k_n}{T_{n+1} - T_n}\,(T - T_n), \qquad "
         r"T_n \le T \le T_{n+1}",),
        (Symbol("T_n", "tabulated temperatures, increasing", U_K, "RateConstantTabulated:T_data"),
         Symbol("k_n", "tabulated rate constants", "", "RateConstantTabulated:kf_data")),
    )


def _state_of_rest(o: Options) -> Section:
    totals = r"L\,\mathbf{c} = L\,\mathbf{c}^{0}"
    start = Symbol(r"\mathbf{c}^{0}", "composition at the start", U_C, "solve_equilibrium:c0")
    text = ("`solve_equilibrium` finds the composition at which every net rate vanishes, by "
            "Newton's method on $\\ln c$, keeping the totals the reactions conserve.")
    if o.reaction == "thermodynamic":
        return Section(
            "State of rest",
            text + (" A kinetic reaction comes to rest where its forward and backward rates "
                    "balance, which is its equilibrium." if o.kinetic else ""),
            (r"\ln Q_j(\mathbf{a}) = \ln K_j(T), \quad j = 1, \dots, M, \qquad " + totals,),
            (start, SYMBOL_L),
        )
    return Section(
        "State of rest",
        text + " A reaction that runs one way has none.",
        (r"\sum_{i} \bigl(e^{\mathrm{b}}_{ij} - e^{\mathrm{f}}_{ij}\bigr) \ln c_i = "
         r"\ln\frac{k_{f,j}(T)}{k_{r,j}(T)}, \qquad " + totals,),
        (start, SYMBOL_L),
    )


def sections(options: Options) -> list[Section]:
    """The equations of a setup, from the balances down to the constants in them."""
    o = normalise(options)
    found = [_column_balances(o) if o.column else _batch_balances(o)]
    if o.column:
        found.append(_column_temperature(o))
    if o.setting == "energy_balance":
        found.append(_energy_balance(o))
    found.append(_rate_law(o))
    if o.uses_activities or o.setting in ("bound", "cross_phase"):
        found.append(_activities(o))
    if o.activity_model != "ideal":
        found += [_activity_coefficients(o), _permittivity(o), _ionic_strength(o)]
    if o.has_equilibrium_constant:
        found.append(_equilibrium_constant(o))
    if o.has_rate_constant:
        found.append(_rate_constant(o))
    if not o.column and o.reaction != "enzymatic":
        found.append(_state_of_rest(o))
    return _referred(found)


#: A reference in a section's text to the first equation of another section, by title.
_REFERENCE = re.compile(r"\[eq:([^\]]+)\]")


def _first_numbers(found: list[Section]) -> dict[str, int]:
    """The number of the first equation of each section, by title."""
    first, number = {}, 1
    for section in found:
        first[section.title] = number
        number += len(section.equations)
    return first


def _referred(found: list[Section]) -> list[Section]:
    """The sections with each reference to another section's equation as its number."""
    first = _first_numbers(found)

    def number(match: re.Match) -> str:
        return f"equation ({first[match.group(1)]})"
    return [replace(section, text=_REFERENCE.sub(number, section.text),
                    after=_REFERENCE.sub(number, section.after)) for section in found]


def numbered(options: Options) -> list[tuple[Section, list[int]]]:
    """The sections of a setup, each with the numbers of its equations: they count from
    1 in the order of the page."""
    found = sections(options)
    first = _first_numbers(found)
    return [(section, list(range(first[section.title], first[section.title] + len(section.equations))))
            for section in found]


def tagged(equation: str, number: int) -> str:
    """An equation with its number, as KaTeX and LaTeX's amsmath show it."""
    return rf"{equation} \tag{{{number}}}"


def used_in(options: Options) -> dict[str, list[int]]:
    """The numbers of the equations each symbol is used in, by its TeX: those of the
    sections that declare it."""
    found: dict[str, list[int]] = {}
    for section, numbers in numbered(options):
        for symbol in section.symbols:
            found.setdefault(symbol.tex, [])
            found[symbol.tex] += [n for n in numbers if n not in found[symbol.tex]]
    return found


def numbers_text(numbers: list[int]) -> str:
    """Equation numbers as a list, with a run of three or more as a range: (1), (3)–(5)."""
    runs: list[list[int]] = []
    for number in sorted(numbers):
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    return ", ".join(f"({run[0]})–({run[-1]})" if len(run) > 2
                     else ", ".join(f"({n})" for n in run) for run in runs)


def symbols(options: Options) -> list[Symbol]:
    """The symbols of a setup's equations, each once, in the order they first appear."""
    seen: dict[str, Symbol] = {}
    for section in sections(options):
        for symbol in section.symbols:
            seen.setdefault(symbol.tex, symbol)
    return list(seen.values())


def python_name(reference: str) -> str:
    """How a symbol's Python reference reads: Name(argument=…) or a dotted name."""
    if ":" in reference:
        name, argument = reference.split(":")
        return f"{name}({argument}=…)"
    return reference


def reference_name(reference: str) -> str:
    """The public name of the package a symbol's Python reference starts from."""
    return re.split(r"[:.]", reference, maxsplit=1)[0]


def symbol_table(options: Options, link: Optional[Callable[[str], Optional[str]]] = None) -> str:
    """The symbols as a Markdown table, with the solver fields in a column setting.

    link gives the address that documents a public name of the package, or None; with
    it, each Python reference links there."""
    o = normalise(options)
    head = ["Symbol", "Meaning", "Unit", "Python"] + (["Solver field"] if o.column else []) + ["Used in"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    where = used_in(o)
    for symbol in symbols(o):
        python = f"`{python_name(symbol.python)}`" if symbol.python else ""
        address = link(reference_name(symbol.python)) if symbol.python and link else None
        if address:
            python = f"[{python}]({address})"
        cells = [f"${symbol.tex}$", symbol.meaning, f"${symbol.unit}$" if symbol.unit else "–",
                 python]
        if o.column:
            cells.append(", ".join(f"`{name}`" for name in symbol.field.split(", ") if name))
        cells.append(numbers_text(where[symbol.tex]))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


_WHERE = {
    "batch": "in a batch at a set temperature",
    "energy_balance": "in a batch with an energy balance",
    "liquid": "in the liquid of a column",
    "bound": "among the bound states of a column's particles",
    "cross_phase": "between the liquid and the bound states of a column's particles",
}
_K_FORMS = {
    "fixed": "a fixed K",
    "vant_hoff": "K(T) by van't Hoff",
    "vant_hoff_cp": "K(T) by van't Hoff with a heat capacity",
    "polynomial": "ln K(T) a polynomial in T",
    "tabulated": "K(T) from a table",
}
# For k_f alone, and for the k_f and k_r of mass action
_RATE_FORMS = {
    "fixed": ("a fixed k_f", "fixed k_f and k_r"),
    "arrhenius": ("k_f(T) by Arrhenius", "k_f(T) and k_r(T) by Arrhenius"),
    "polynomial": ("ln k_f(T) a polynomial in T", "ln k_f(T) and ln k_r(T) polynomials in T"),
    "tabulated": ("k_f(T) from a table", "k_f(T) and k_r(T) from tables"),
}
_ACTIVITY_PHRASES = {
    "debye_huckel": "extended Debye-Hückel activity coefficients",
    "davies": "Davies activity coefficients",
    "sit": "SIT activity coefficients",
}
_IONIC_PHRASES = {
    "ideal": "the ionic strength from the composition",
    "background": "the ionic strength from the composition plus a background",
    "fixed": "a fixed ionic strength",
}


def _and(phrases: list[str]) -> str:
    return phrases[0] if len(phrases) == 1 else ", ".join(phrases[:-1]) + " and " + phrases[-1]


def summary(options: Options) -> str:
    """One sentence that names the setup."""
    o = normalise(options)
    if o.reaction == "thermodynamic":
        head = f"A ThermodynamicReaction in {MODES[o.mode].lower()} mode"
    elif o.reaction == "mass_action":
        head = "A MassActionReaction"
    else:
        head = f"An EnzymaticReaction with a {RATE_LAWS[o.rate_law]} rate law"
        head += " that depends on pH" if o.ph_dependent else ""
    head += " " + _WHERE[o.setting]
    if o.programme:
        head = head.replace("at a set temperature", "following a temperature programme")
    if o.heat_exchange:
        head += " that exchanges heat with its surroundings"
    if o.sections:
        head += ", a temperature for each section"
    details = []
    if o.has_equilibrium_constant:
        details.append(_K_FORMS[o.equilibrium_constant])
    if o.has_rate_constant:
        details.append(_RATE_FORMS[o.rate_constant][o.reaction == "mass_action"])
    if o.activity_model != "ideal":
        details.append(_ACTIVITY_PHRASES[o.activity_model]
                       + (" that follow the permittivity of water" if o.permittivity
                          else " at their 25 °C values"))
        details.append(_IONIC_PHRASES[o.ionic_strength_model])
    elif o.uses_activities or o.setting in ("bound", "cross_phase"):
        details.append("ideal activities")
    return head + (", with " + _and(details) if details else "") + "."


def assumptions(options: Options) -> list[str]:
    """What the equations of a setup take for granted."""
    o = normalise(options)
    found = ["Concentrations are in mol/m³ throughout."]
    if o.column:
        found.append("The solver carries transport and has no energy balance: the temperature "
                     "is a setting, and $K$ and $k_f$ are evaluated at it before the run.")
    else:
        found.append("The batch is well mixed and keeps its volume.")
    if o.setting == "energy_balance":
        found.append("The solvents give the heat capacity, and dilute solutes add none to it.")
    if o.reaction == "thermodynamic" and o.kinetic:
        found.append("Detailed balance holds by construction, since $k_r = k_f/K$.")
    if o.reaction == "mass_action":
        found.append("Nothing ties $k_f/k_r$ to an equilibrium constant.")
    if o.reaction == "enzymatic":
        found.append("The rate law is in concentrations and does not run backwards.")
    if o.setting in ("bound", "cross_phase"):
        found.append("Bound states have ideal activities and no charge, and take no part in "
                     "the ionic strength, which is that of the liquid.")
    if o.column and not o.kinetic:
        found.append("Rapid equilibrium works in the liquid only.")
    limit = {"debye_huckel": "0.1", "davies": "0.5", "sit": "3.5"}.get(o.activity_model)
    if limit:
        found.append(f"The activity model holds to an ionic strength of about {limit} mol/L.")
    if o.activity_model == "sit":
        found.append("Concentrations stand in for molalities.")
    return found


REFERENCES = {
    "debye_huckel": "P. Debye and E. Hückel, Zur Theorie der Elektrolyte, "
                    "Physikalische Zeitschrift 24, 185 (1923).",
    "davies": "C. W. Davies, Ion Association, Butterworths, London (1962).",
    "sit": "I. Grenthe, F. Mompean, K. Spahiu and H. Wanner, Guidelines for the extrapolation "
           "to zero ionic strength, TDB-2, OECD Nuclear Energy Agency (2013).",
    "permittivity": "C. G. Malmberg and A. A. Maryott, Dielectric constant of water from "
                    "0 to 100 °C, Journal of Research of the National Bureau of Standards 56, 1 "
                    "(1956).",
    "michaelis_menten": "L. Michaelis and M. L. Menten, Die Kinetik der Invertinwirkung, "
                        "Biochemische Zeitschrift 49, 333 (1913).",
    "hill": "A. V. Hill, The possible effects of the aggregation of the molecules of "
            "haemoglobin on its dissociation curves, Journal of Physiology 40, iv (1910).",
}


def references(options: Options) -> list[str]:
    """The sources of the models in a setup's equations."""
    o = normalise(options)
    keys = []
    if o.activity_model != "ideal":
        keys.append(o.activity_model)
        if o.permittivity:
            keys.append("permittivity")
    if o.reaction == "enzymatic":
        keys.append(o.rate_law)
    return [REFERENCES[key] for key in keys]


# ── the LaTeX download ───────────────────────────────────────────────────────

_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
                "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                "$": r"\$"}


def _tex_escape(text: str) -> str:
    return "".join(_TEX_SPECIAL.get(char, char) for char in text)


def _tex_code(text: str) -> str:
    """Code in typewriter type, which may break after a bracket or a dot."""
    return r"\texttt{" + re.sub(r"([(.])", r"\1\\allowbreak{}", _tex_escape(text)) + "}"


def _tex_text(markdown: str) -> str:
    """Text with `code` and $math$ as LaTeX: code in typewriter type, math left as it is."""
    out = []
    for n, part in enumerate(markdown.split("`")):
        if n % 2:
            out.append(r"\texttt{" + _tex_escape(part) + "}")
            continue
        for m, piece in enumerate(part.split("$")):
            out.append("$" + piece + "$" if m % 2 else _tex_escape(piece))
    return "".join(out)


def latex_document(options: Options) -> str:
    """The equations of a setup as a LaTeX document of its own."""
    o = normalise(options)
    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{array,longtable,booktabs}",
        r"\usepackage[margin=2.5cm]{geometry}",
        r"\usepackage{parskip}",
        r"\title{Model equations}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        "",
        _tex_text(summary(o)),
        "",
    ]
    for section, numbers in numbered(o):
        lines += [r"\section*{" + _tex_escape(section.title) + "}", ""]
        if section.text:
            lines += [_tex_text(section.text), ""]
        for equation, number in zip(section.equations, numbers):
            lines += [r"\begin{equation}", equation, rf"\label{{eq:{number}}}", r"\end{equation}"]
        if section.after:
            lines += ["", _tex_text(section.after)]
        lines.append("")
    # The meanings and the Python names wrap, so that the table fits between the margins
    lines += [r"\section*{Symbols}", r"\begingroup\small",
              r"\begin{longtable}{@{}l >{\raggedright\arraybackslash}p{3.4cm} l "
              r">{\raggedright\arraybackslash}p{5.8cm} >{\raggedright\arraybackslash}p{1.6cm}@{}}",
              r"\toprule", r"Symbol & Meaning & Unit & Python & Used in \\", r"\midrule",
              r"\endhead"]
    where = used_in(o)
    for symbol in symbols(o):
        unit = f"${symbol.unit}$" if symbol.unit else "--"
        python = _tex_code(python_name(symbol.python)) if symbol.python else ""
        used = numbers_text(where[symbol.tex]).replace("–", "--")
        lines.append(f"${symbol.tex}$ & {_tex_text(symbol.meaning)} & {unit} & {python} & "
                     f"{used} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}", r"\endgroup", ""]
    found = references(o)
    if found:
        lines += [r"\section*{References}", r"\begin{enumerate}"]
        lines += [r"\item " + _tex_text(text) for text in found]
        lines += [r"\end{enumerate}", ""]
    lines.append(r"\end{document}")
    return "\n".join(lines) + "\n"


# ── the Python download ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Example:
    """The reaction a script builds, with its constants at T_REF."""

    equation: str
    K: float          # equilibrium constant at T_REF
    K_code: str       # the same as the script writes it
    dH: float         # J/mol
    dCp: float        # J/(mol K)
    kf: float         # forward rate constant at T_REF, mol/(m3 s), of the activity form
    Ea: float         # J/mol

    def ln_K(self, T: float) -> float:
        """ln K(T) by van't Hoff with heat capacity, which the other forms are fitted to."""
        dH = self.dH + self.dCp * (T - T_REF)
        dS = self.dH / T_REF + R * math.log(self.K) + self.dCp * math.log(T / T_REF)
        return -dH / (R * T) + dS / R

    def k_f(self, T: float) -> float:
        """k_f(T) by Arrhenius, which the other forms are fitted to."""
        return self.kf * math.exp(-self.Ea / R * (1.0 / T - 1.0 / T_REF))


# Acetic acid, with the pKa, enthalpy and heat capacity reactions.common has for it
ACID = _Example("HAc <-> Ac- + H+", 10**-4.756, "10**-4.756", -0.41e3, -142.0, 50.0, 40e3)
# Two bound states of a particle, such as two conformations of an adsorbed protein
SITES = _Example("B1 <-> B2", 2.5, "2.5", -10e3, -50.0, 50.0, 40e3)
# Calcium taking the place of sodium on an ion exchanger
EXCHANGE = _Example("Ca2+ + 2 RNa <-> R2Ca + 2 Na+", 4.0, "4.0", -5e3, -20.0, 1e3, 40e3)

FIT_TEMPERATURES = np.linspace(278.15, 338.15, 13)              # 5 to 65 °C
TABLE_TEMPERATURES = [278.15, 288.15, 298.15, 308.15, 318.15, 328.15]
SECTION_TEMPERATURES = [288.15, 308.15]
C_STANDARD = 1000.0    # mol/m3


def _num(value: float, digits: int = 6) -> str:
    text = f"{value:.{digits}g}"
    return text if any(c in text for c in ".en") else text + ".0"


@dataclass(frozen=True)
class Constants:
    """The constants of the reaction a script builds, which the page lets a visitor change.

    K, dH, dCp, kf and Ea are those of a reversible reaction at T_REF, in the units of
    _Example; Vmax, Km, n, pKa1 and pKa2 those of an enzyme, with dH its enthalpy."""

    K: float
    dH: float      # J/mol
    dCp: float     # J/(mol K)
    kf: float      # mol/(m³ s), of the activity form
    Ea: float      # J/mol
    Vmax: float = 0.5   # mol/(m³ s)
    Km: float = 2.0     # mol/m³
    n: float = 2.0
    pKa1: float = 5.5
    pKa2: float = 8.5


#: The enthalpy of the enzyme's reaction, in a batch with an energy balance.
ENZYME_ENTHALPY = -20e3


def _base_example(o: Options) -> _Example:
    return {"bound": SITES, "cross_phase": EXCHANGE}.get(o.setting, ACID)


def constants(options: Options) -> Constants:
    """The constants a setup's script uses, unless the visitor changes them."""
    o = normalise(options)
    if o.reaction == "enzymatic":
        return Constants(K=1.0, dH=ENZYME_ENTHALPY, dCp=0.0, kf=0.0, Ea=0.0)
    ex = _base_example(o)
    return Constants(ex.K, ex.dH, ex.dCp, ex.kf, ex.Ea)


@dataclass(frozen=True)
class ConstantInput:
    """How the page offers a constant: its label, its range and step in the unit shown,
    and how a run's label names a changed value."""

    label: str
    low: float
    high: float
    step: float
    format: str
    text: str


#: The inputs for the constants, by name. An acid's K shows as its pKa, and the
#: enthalpies and activation energy in kJ/mol.
CONSTANT_INPUTS = {
    "pKa": ConstantInput("pKa at 25 °C", 0.0, 14.0, 0.1, "%.3f", "pKa {:g}"),
    "K": ConstantInput("K at 25 °C", 1e-6, 1e6, 0.5, "%g", "K {:g}"),
    "dH": ConstantInput("ΔH / (kJ/mol)", -200.0, 200.0, 1.0, "%g", "ΔH {:g} kJ/mol"),
    "dCp": ConstantInput("ΔCp / (J/(mol K))", -1000.0, 1000.0, 10.0, "%g", "ΔCp {:g} J/(mol K)"),
    "kf": ConstantInput("k_f at 25 °C / (mol/(m³ s))", 1e-6, 1e6, 5.0, "%g",
                        "k_f {:g} mol/(m³ s)"),
    "Ea": ConstantInput("Ea / (kJ/mol)", 0.0, 200.0, 5.0, "%g", "Ea {:g} kJ/mol"),
    "Vmax": ConstantInput("Vmax / (mol/(m³ s))", 1e-4, 100.0, 0.1, "%g", "Vmax {:g} mol/(m³ s)"),
    "Km": ConstantInput("Km / (mol/m³)", 1e-3, 1000.0, 0.5, "%g", "Km {:g} mol/m³"),
    "n": ConstantInput("Hill coefficient n", 0.5, 4.0, 0.5, "%g", "n {:g}"),
    "pKa1": ConstantInput("Lower pKa of the enzyme", 2.0, 12.0, 0.5, "%g", "pKa1 {:g}"),
    "pKa2": ConstantInput("Upper pKa of the enzyme", 2.0, 12.0, 0.5, "%g", "pKa2 {:g}"),
}
#: The field of Constants each input sets, and the factor from the field to the input.
_CONSTANT_FIELDS = {"pKa": ("K", None), "K": ("K", 1.0), "dH": ("dH", 1e-3), "dCp": ("dCp", 1.0),
                    "kf": ("kf", 1.0), "Ea": ("Ea", 1e-3), "Vmax": ("Vmax", 1.0),
                    "Km": ("Km", 1.0), "n": ("n", 1.0), "pKa1": ("pKa1", 1.0),
                    "pKa2": ("pKa2", 1.0)}


def _input_names(o: Options) -> list[str]:
    """The inputs of the constants a setup's script uses: changing any of them changes
    the script, and changing any other does not."""
    default = constants(o)
    script = python_script(o, constants=default)
    found = []
    for name, (field, _) in _CONSTANT_FIELDS.items():
        if (name == "pKa") != (_base_example(o) is ACID) and field == "K":
            continue
        value = getattr(default, field)
        changed = replace(default, **{field: value * 1.37 + 0.11})
        if python_script(o, constants=changed) != script:
            found.append(name)
    return found


def shown_constants(options: Options, c: Constants) -> dict[str, float]:
    """The values of the inputs a setup offers for its constants, in the units shown."""
    o = normalise(options)
    shown = {}
    for name in _input_names(o):
        field, factor = _CONSTANT_FIELDS[name]
        value = getattr(c, field)
        shown[name] = float(f"{-math.log10(value) if factor is None else value * factor:.10g}")
    return shown


def from_shown(options: Options, shown: dict[str, float]) -> Constants:
    """The constants the inputs give, in the units of Constants; what they do not set
    keeps the value of constants()."""
    o = normalise(options)
    example = constants(o)
    example_shown = shown_constants(o, example)
    values = {}
    for name, value in shown.items():
        if value == example_shown.get(name):
            continue   # the input rounds what it shows: one left alone keeps the exact value
        field, factor = _CONSTANT_FIELDS[name]
        values[field] = 10.0 ** -value if factor is None else value / factor
    return replace(example, **values)


def constant_kind(options: Options) -> str:
    """The reaction whose constants a setup offers: setups of one share them."""
    o = normalise(options)
    if o.reaction == "enzymatic":
        return "enzyme"
    return {SITES.equation: "sites", EXCHANGE.equation: "exchange"}.get(
        _base_example(o).equation, "acid")


#: constants(), for the functions whose argument of that name hides it.
_example_constants = constants


def _pKa_text(ex: _Example) -> str:
    """The pKa of an acid's example, as the script writes it."""
    return ex.K_code.removeprefix("10**-")


def _example(o: Options, c: Optional[Constants] = None) -> _Example:
    """The reaction of a setup's script, with the constants c."""
    base = _base_example(o)
    if c is None or (c.K, c.dH, c.dCp, c.kf, c.Ea) == (base.K, base.dH, base.dCp, base.kf, base.Ea):
        return base
    if base is ACID:
        code = f"10**-{_num(-math.log10(c.K))}"
    else:
        code = _num(c.K)
    return _Example(base.equation, c.K, code, c.dH, c.dCp, c.kf, c.Ea)


def _is_acid(ex: _Example) -> bool:
    return ex.equation == ACID.equation


_SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _orders(equation: str) -> tuple[int, int]:
    """The forward and backward orders of a reaction such as "Ca2+ + 2 RNa <-> R2Ca + 2 Na+"."""
    def order(side: str) -> int:
        return sum(int(term.split()[0]) if term.split()[0].isdigit() else 1
                   for term in side.split(" + "))
    left, right = re.split(r" <?-> ", equation)
    return order(left), order(right)


def _c_power(n: int) -> str:
    """c° to the power n, as a script's comment writes it."""
    return "c°" + (str(n).translate(_SUPERSCRIPTS) if n > 1 else "")


def _order_unit(n: int) -> str:
    """The unit of a mass-action rate constant of order n, with concentrations in mol/m³."""
    if n == 1:
        return "1/s"
    moles = "mol" + (str(n - 1).translate(_SUPERSCRIPTS) if n > 2 else "")
    return f"m{str(3 * (n - 1)).translate(_SUPERSCRIPTS)}/({moles} s)"


def _polynomial(values) -> list[str]:
    """Coefficients of a quadratic in T through values at FIT_TEMPERATURES, in ascending order."""
    return [_num(c, 10) for c in np.polyfit(FIT_TEMPERATURES, values, 2)[::-1]]


def _equilibrium_constant_code(o: Options, ex: _Example) -> list[str]:
    form = o.equilibrium_constant
    if form == "fixed":
        line = f"K = rx.EquilibriumConstant({ex.K_code})"
        return [line + (f"  # or rx.pKa({_pKa_text(ex)})" if _is_acid(ex) else "")]
    if form in ("vant_hoff", "vant_hoff_cp"):
        lines = [f"dH = {_num(ex.dH)}  # J/mol, reaction enthalpy at T_REF",
                 f"dS = dH / T_REF + R * math.log({ex.K_code})  # J/(mol K), so that K(T_REF) = {ex.K_code}"]
        if form == "vant_hoff":
            same = [f"# rx.pKa({_pKa_text(ex)}, dH=dH) builds the same"] if _is_acid(ex) else []
            return lines + same + ["K = rx.EquilibriumConstantVantHoff(dH=dH, dS=dS, T_ref=T_REF)"]
        return lines + [f"dCp = {_num(ex.dCp)}  # J/(mol K), reaction heat capacity",
                        "K = rx.EquilibriumConstantVantHoffCp(dH=dH, dS=dS, dCp=dCp, T_ref=T_REF)"]
    if form == "polynomial":
        coefficients = _polynomial([ex.ln_K(T) for T in FIT_TEMPERATURES])
        return ["# ln K = a0 + a1 T + a2 T^2, fitted from 5 to 65 °C",
                f"K = rx.EquilibriumConstantPolynomial([{', '.join(coefficients)}])"]
    values = [_num(math.exp(ex.ln_K(T)), 5) for T in TABLE_TEMPERATURES]
    return ["K = rx.EquilibriumConstantTabulated(",
            f"    T_data=[{', '.join(_num(T) for T in TABLE_TEMPERATURES)}],",
            f"    K_data=[{', '.join(values)}],",
            ")"]


def _rate_constant_code(o: Options, name: str, k, Ea: float, unit: str) -> list[str]:
    """The script lines that make rate constant `name`, which is k(T) at every temperature."""
    form = o.rate_constant
    if form == "fixed":
        return [f"{name} = rx.RateConstantFixed({_num(k(T_REF))})  # {unit}"]
    if form == "arrhenius":
        A = k(T_REF) * math.exp(Ea / (R * T_REF))
        return [f"{name} = rx.RateConstantArrhenius(A={_num(A)}, Ea={_num(Ea)})"
                f"  # {unit} at 25 °C: {_num(k(T_REF), 4)}"]
    if form == "polynomial":
        coefficients = _polynomial([math.log(k(T)) for T in FIT_TEMPERATURES])
        return [f"# ln {name} = b0 + b1 T + b2 T^2 in {unit}, fitted from 5 to 65 °C",
                f"{name} = rx.RateConstantPolynomial([{', '.join(coefficients)}])"]
    return [f"{name} = rx.RateConstantTabulated(  # {unit}",
            f"    T_data=[{', '.join(_num(T) for T in TABLE_TEMPERATURES)}],",
            f"    kf_data=[{', '.join(_num(k(T), 5) for T in TABLE_TEMPERATURES)}],",
            ")"]


def _activity_code(o: Options) -> list[str]:
    model = o.activity_model
    argument = "epsilon_r=water_relative_permittivity" if o.column and o.permittivity else ""
    if model == "ideal":
        made = "rx.ActivityCoefficientIdeal()"
    elif model == "debye_huckel":
        made = f"rx.ActivityCoefficientDebyeHuckel({argument})"
    elif model == "davies":
        made = f"rx.ActivityCoefficientDavies({argument})"
    else:
        made = "rx.ActivityCoefficientSIT(common.SIT_EPSILON" + (f", {argument})" if argument else ")")
    ionic = {
        None: "rx.IonicStrengthIdeal()",
        "ideal": "rx.IonicStrengthIdeal()",
        "background": "rx.IonicStrengthBackground(I_bg=50.0)  # mol/m³",
        "fixed": "rx.IonicStrengthFixed(I=150.0)  # mol/m³",
    }[o.ionic_strength_model]
    return [f"activity = {made}", f"ionic_strength = {ionic}"]


def _water_code(o: Options) -> list[str]:
    if o.activity_model != "ideal" and not o.permittivity:
        return ["# Water without a permittivity, so the activity model keeps its 25 °C coefficients",
                'water = rx.Component("water", species=[rx.Solvent("H2O", heat_capacity=75.33)])']
    if o.activity_model != "ideal":
        return ["water = common.water  # its permittivity sets the activity coefficients' temperature"]
    return ["water = common.water"]


def _reaction_code(o: Options, ex: _Example, c: Optional[Constants] = None) -> list[str]:
    if o.reaction == "enzymatic":
        c = c or constants(o)
        vmax = f"Vmax={_num(c.Vmax)}, Km={_num(c.Km)}"
        law = (f'rx.MichaelisMenten({vmax}, substrate="S")' if o.rate_law == "michaelis_menten"
               else f'rx.HillRate({vmax}, n={_num(c.n)}, substrate="S")')
        lines = [f"rate = {law}  # Vmax in mol/(m³ s), Km in mol/m³"]
        if o.ph_dependent:
            lines.append(f"rate = rx.ModulatedRate(rate, rx.BellModulator(pKa1={_num(c.pKa1)}, "
                         f"pKa2={_num(c.pKa2)}))")
        dH = "-20e3" if c.dH == ENZYME_ENTHALPY else _num(c.dH)
        enthalpy = f", enthalpy={dH}" if o.setting == "energy_balance" else ""
        return lines + [f'reaction = rx.EnzymaticReaction("S -> P", rate{enthalpy})'
                        + ("  # J/mol" if enthalpy else "")]
    if o.reaction == "mass_action":
        n_f, n_b = _orders(ex.equation)
        lines = [f"# Mass action in concentrations: kf = k_f / {_c_power(n_f)} and "
                 f"kr = k_f / (K {_c_power(n_b)}) at T_REF"]
        lines += _rate_constant_code(o, "kf", lambda T: ex.k_f(T) / C_STANDARD**n_f, ex.Ea,
                                     _order_unit(n_f))
        lines += _rate_constant_code(o, "kr",
                                     lambda T: ex.k_f(T) / (math.exp(ex.ln_K(T)) * C_STANDARD**n_b),
                                     ex.Ea - ex.dH, _order_unit(n_b))
        enthalpy = (", enthalpy=dH" if o.setting == "energy_balance" and o.rate_constant == "fixed"
                    else "")
        if enthalpy:
            lines.append(f"dH = {_num(ex.dH)}  # J/mol: fixed constants carry no enthalpy")
        return lines + [f'reaction = rx.MassActionReaction("{ex.equation}", kf=kf, kr=kr{enthalpy})']
    lines = _equilibrium_constant_code(o, ex)
    if o.kinetic:
        lines += _rate_constant_code(o, "kf", ex.k_f, ex.Ea, "mol/(m³ s)")
        return lines + [f'reaction = rx.ThermodynamicReaction("{ex.equation}", mode="kinetic",',
                        "                                  equilibrium_constant=K, rate_constant=kf)"]
    return lines + [f'reaction = rx.ThermodynamicReaction("{ex.equation}", mode="equil",',
                    "                                  equilibrium_constant=K)"]


def _model_code(o: Options) -> list[str]:
    activities = o.uses_activities and o.setting != "bound"
    arguments = ["    reactions=[reaction],"]
    if activities:
        arguments += ["    activity_coefficient=activity,", "    ionic_strength=ionic_strength,"]
    salt = ['rx.Component("Na+", charge=+1)', 'rx.Component("Cl-", charge=-1)']
    if o.setting == "bound":
        components = ['rx.Component("B1")', 'rx.Component("B2")']
    elif o.setting == "cross_phase":
        components = ['rx.Component("Na+", charge=+1)', 'rx.Component("Ca2+", charge=+2)',
                      'rx.Component("Cl-", charge=-1)', 'rx.Component("RNa")', 'rx.Component("R2Ca")']
    elif o.setting == "liquid":
        components = ["common.H_plus", "common.acetic_acid"] + salt
    elif o.reaction == "enzymatic":
        components = ["water", "common.H_plus", 'rx.Component("S")', 'rx.Component("P")'] + salt
    else:
        components = ["water", "common.H_plus", "common.acetic_acid"] + salt
    return (["model = rx.ReactionModel("]
            + _wrap("    components=[", components, "],") + arguments + [")"])


def _wrap(prefix: str, items: list[str], suffix: str, width: int = 88) -> list[str]:
    """prefix, the items separated by commas and suffix, over as many lines as width needs."""
    lines, line = [], prefix
    for n, item in enumerate(items):
        piece = item + (suffix if n == len(items) - 1 else ",")
        if line != prefix and len(line) + 1 + len(piece) > width:
            lines.append(line)
            line = " " * len(prefix) + piece
        else:
            line += ("" if line == prefix else " ") + piece
    return lines + [line]


@dataclass(frozen=True)
class Conditions:
    """The conditions a batch script runs at, which the page lets a visitor change."""

    concentration: float  # mol/m³ of acetic acid, or of the substrate of an enzyme
    salt: float           # mol/m³ of sodium chloride
    pH: float             # at the start
    t_end: float          # s, the length of the run
    T: float = T_REF      # K, the temperature the run starts at


#: The range the page offers for each condition: a run stays one the package solves.
CONDITION_LIMITS = {
    "concentration": (1e-3, 2000.0), "salt": (0.0, 2000.0), "pH": (2.0, 12.0),
    "t_end": (0.1, 3600.0), "T": (273.15, 363.15),
}


#: The units the page can show concentrations in, with the factor from mol/m³, the
#: package's unit: 1 mol/m³ is 1 mmol/L and 0.001 mol/L.
UNITS = {"mol/m³": 1.0, "mmol/L": 1.0, "mol/L": 1e-3}
DEFAULT_UNIT = "mol/m³"
#: The conditions that are concentrations, which follow the unit shown.
CONCENTRATIONS = ("concentration", "salt")


def in_unit(value: float, unit: str) -> float:
    """A concentration in mol/m³, in `unit`, to twelve figures: 0.1 mol/L is 100 mol/m³,
    not 100.00000000000001."""
    return float(f"{value * UNITS[unit]:.12g}")


def from_unit(value: float, unit: str) -> float:
    """A concentration in `unit`, in mol/m³, to twelve figures."""
    return float(f"{value / UNITS[unit]:.12g}")


def conditions(options: Options) -> Conditions:
    """The conditions the script of a batch setup runs at, unless the visitor changes them."""
    if normalise(options).reaction == "enzymatic":
        return Conditions(concentration=10.0, salt=100.0, pH=7.0, t_end=60.0)
    return Conditions(concentration=100.0, salt=100.0, pH=7.0, t_end=10.0)


def _proton_code(pH: float) -> str:
    """The concentration of H+ at a pH, in mol/m³, as the script writes it."""
    exponent = 3.0 - pH
    return f"1e{exponent:g}" if exponent == int(exponent) else _num(10.0 ** exponent, 4)


def _main_code(o: Options, run: Conditions) -> list[str]:
    if o.column:
        bound = {"bound": ', bound=["B1", "B2"]',
                 "cross_phase": ', bound=["RNa", "R2Ca"], phase_ratio=3.0'}.get(o.setting, "")
        T = f"[{', '.join(_num(T) for T in SECTION_TEMPERATURES)}]" if o.sections else "T_REF"
        where = {
            "liquid": ['config["model"]["unit_001"]["NREAC_LIQUID"] = 1',
                       'config["model"]["unit_001"]["liquid_reaction_000"] = group'],
            "bound": ['particle = config["model"]["unit_001"]["particle_type_000"]',
                      'particle["NREAC_SOLID"] = 1', 'particle["solid_reaction_000"] = group'],
            "cross_phase": ['particle = config["model"]["unit_001"]["particle_type_000"]',
                            'particle["NREAC_CROSS_PHASE"] = 1',
                            'particle["cross_phase_reaction_000"] = group'],
        }[o.setting]
        return ([f"group = rx.to_simulator_reaction(model, T={T}{bound})",
                 "# Into a solver input, whose components follow model.species_names:"]
                + [f"#     {line}" for line in where]
                + ["", 'if __name__ == "__main__":',
                   "    print(model.species_names)",
                   "    print(json.dumps(group, indent=2))"])
    c, salt, h = _num(run.concentration), _num(run.salt), _proton_code(run.pH)
    span = f"(0.0, {_num(run.t_end)})"
    if o.reaction == "enzymatic":
        solutes = f'{{"S": {c}, "P": 0.0, "H+": {h}, "Na+": {salt}, "Cl-": {salt}}}'
        names = '("S", "P")'
        about = f"{run.concentration:g} mM substrate in {run.salt:g} mM sodium chloride at pH {run.pH:g}"
    else:
        solutes = f'{{"HAc": {c}, "Ac-": 0.0, "H+": {h}, "Na+": {salt}, "Cl-": {salt}}}'
        names = '("HAc", "Ac-", "H+")'
        about = (f"{run.concentration:g} mM acetic acid in {run.salt:g} mM sodium chloride, "
                 f"starting at pH {run.pH:g}")
    lines = ['if __name__ == "__main__":',
             f"    # {about}.",
             "    # The solution holds the solvent at its pure concentration."]
    start = "T_REF"
    if run.T != T_REF:
        start = "T0"
        lines.append(f"    T0 = {_num(run.T)}  # K, the temperature the run starts at")
    lines += [f"    solutes = {solutes}  # mol/m³",
              "    solution = rx.Solution(water, solutes=solutes)"]
    report = [f"    for name in {names}:",
              '        print(f"{name:>4} {result.y[model.species_index[name], -1]:.6g} mol/m³")']
    if o.setting == "energy_balance":
        exchange = (f",\n                         heat_transfer=1e4, T_surroundings={start}"
                    if o.heat_exchange else "")
        return lines + [
            f"    result = rx.simulate(model, solution.c0, t_span={span}, T={start},",
            "                         prescribed=solution.prescribed,",
            f'                         solvent_composition={{"water": 1.0}}{exchange})',
        ] + report + ['    print(f"   T {result[\'T\'][-1]:.6f} K")']
    T = f"lambda t: {start} + 2.0 * t" if o.programme else start
    if o.programme:
        lines.append(f"    # The temperature rises by 2 K a second, {2.0 * run.t_end:g} K over the run")
    if o.kinetic:
        return lines + [
            f"    result = rx.simulate(model, solution.c0, t_span={span}, T={T},",
            "                         prescribed=solution.prescribed)",
        ] + report
    lines += [
        f"    c = rx.solve_equilibrium(model, solution.c0, T={start}, prescribed=solution.prescribed)",
        f"    for name in {names}:",
        '        print(f"{name:>4} {c[name]:.6g} mol/m³")',
    ]
    if o.programme:
        lines += [
            f"    result = rx.simulate(model, solution.c0, t_span={span}, T={T},",
            "                         prescribed=solution.prescribed)",
            '    print("At the end of the programme:")',
        ] + report
    return lines


def python_script(options: Options, run: Optional[Conditions] = None,
                  constants: Optional[Constants] = None, unit: str = DEFAULT_UNIT) -> str:
    """A script that builds the model of a setup and runs it, or writes its solver input.

    A batch script runs at the conditions `run`, by default those of conditions(), and
    its reaction has the constants given, by default those of constants()."""
    o = normalise(options)
    run = run or conditions(o)
    ex = _example(o, constants)
    body = ["R = 8.314462618  # J/(mol K)", "T_REF = 298.15  # K", ""]
    if o.setting not in ("bound", "cross_phase", "liquid"):
        body += _water_code(o) + [""]
    body += _reaction_code(o, ex, constants) + [""]
    if o.uses_activities and o.setting != "bound":
        body += _activity_code(o) + [""]
    body += _model_code(o) + [""]
    body += _main_code(o, run)
    text = "\n".join(body)
    imports = []
    if o.column:
        imports.append("import json")
    if "math." in text:
        imports.append("import math")
    imports += ["", "import reactions as rx"]
    if "common." in text:
        imports.append("from reactions import common")
    if "water_relative_permittivity" in text:
        imports.append("from reactions.activity import water_relative_permittivity")
    while imports and imports[0] == "":
        imports.pop(0)
    header = ['"""' + textwrap.fill(summary(o), 88, subsequent_indent=""), "",
              "Made by the model equations page of the thermodynamic-reactions documentation app."]
    if unit != DEFAULT_UNIT:
        header += ["", textwrap.fill(
            f"The page showed concentrations in {unit}; the package and this script work in "
            f"mol/m³: 1 mol/m³ is 1 mmol/L and 0.001 mol/L.", 88)]
    header += ['"""', ""]
    return "\n".join(header + imports + ["", ""] + body) + "\n"


# Standard output and the warning filters belong to the whole process, so the scripts
# of two visitors run one at a time.
_RUNNING = threading.Lock()


def run_script(script: str, main: bool = True) -> tuple[dict, str, list[str]]:
    """Run a script from python_script, as a program or only up to its model.

    Returns its namespace, what it printed and the warnings it gave, each once.
    """
    namespace = {"__name__": "__main__" if main else "reaction_model"}
    printed = io.StringIO()
    with _RUNNING, warnings.catch_warnings(record=True) as caught, \
            contextlib.redirect_stdout(printed):
        warnings.simplefilter("default")
        exec(compile(script, "reaction_model.py", "exec"), namespace)
    messages = [str(warning.message) for warning in caught
                if not issubclass(warning.category, (DeprecationWarning, PendingDeprecationWarning,
                                                     FutureWarning))]
    return namespace, printed.getvalue(), list(dict.fromkeys(messages))


@dataclass(frozen=True)
class Series:
    """What a batch script's run gives over time: the concentrations that change, in
    mol/m³, and the temperature in K where it changes too, else None."""

    t: np.ndarray
    concentrations: dict
    temperature: Optional[np.ndarray]


def series(namespace: dict) -> Optional[Series]:
    """The series of the run a batch script made, from its namespace, or None without one."""
    result, model = namespace.get("result"), namespace.get("model")
    if result is None or model is None:
        return None
    concentrations = {}
    for name, index in model.species_index.items():
        values = result.y[index]
        if np.ptp(values) > 1e-9 * max(1.0, float(np.abs(values).max())):
            concentrations[name] = values
    temperature = result.get("T")
    if temperature is not None and not np.ptp(temperature) > 0:
        temperature = None
    return Series(np.asarray(result.t), concentrations, temperature)


def solver_fields(group: dict) -> set[str]:
    """The field names in a solver input group."""
    return {name for name in group if re.fullmatch(r"[A-Z_]+", name)}


# The laws a setup's constants follow, as curves to plot next to their equations. Each
# curve comes from the package itself, built by the same lines the script writes, so it
# is what a run computes.

#: Temperatures the equilibrium and rate constants are drawn over, 5 to 65 °C.
LAW_TEMPERATURES = np.linspace(278.15, 338.15, 61)
#: Ionic strengths the activity coefficients are drawn over, in mol/L.
LAW_IONIC_STRENGTHS = np.linspace(0.0, 1.0, 101)
#: The ionic strength in mol/L up to which each activity model holds.
ACTIVITY_LIMITS = {"debye_huckel": 0.1, "davies": 0.5, "sit": 3.5}


@dataclass(frozen=True)
class Law:
    """A chart of how a constant of the setup changes, for the section of that title.

    rows holds a point of each model's curve as (x, model, value); chosen is the label of
    the model the setup uses, which the chart draws over the others."""

    section: str
    title: str
    x: str
    y: str
    rows: tuple[tuple[float, str, float], ...]
    chosen: str
    log_y: bool
    caption: str
    limit: Optional[float] = None   # where the chosen model stops holding, on the x axis


def _built(lines: list[str], name: str):
    """The object the script lines give to `name`, made by the package."""
    import reactions as rx
    namespace = {"rx": rx, "math": math, "R": R, "T_REF": T_REF}
    exec("\n".join(lines), namespace)
    return namespace[name]


def _temperature_rows(curve: Callable[[float], float]) -> list[tuple[float, float]]:
    return [(round(float(T) - 273.15, 6), float(curve(float(T)))) for T in LAW_TEMPERATURES]


def _equilibrium_constant_law(o: Options, c: Optional[Constants] = None) -> Law:
    ex = _example(o, c)
    rows = []
    for form, label in EQUILIBRIUM_CONSTANTS.items():
        K = _built(_equilibrium_constant_code(replace(o, equilibrium_constant=form), ex), "K")
        rows += [(T, label, value) for T, value in _temperature_rows(K.K)]
    return Law(_equilibrium_constant(o).title, "Equilibrium constant by temperature",
               "Temperature / °C", "Equilibrium constant K",
               tuple(rows), EQUILIBRIUM_CONSTANTS[o.equilibrium_constant], True,
               f"K of `{ex.equation}` from 5 to 65 °C. The forms meet at 25 °C, at the K of the "
               "reaction (the polynomial to within its fit); a table holds its end values outside "
               "its range "
               f"({TABLE_TEMPERATURES[0] - 273.15:g} to {TABLE_TEMPERATURES[-1] - 273.15:g} °C).")


def _rate_constant_law(o: Options, c: Optional[Constants] = None) -> Law:
    ex = _example(o, c)
    mass_action = o.reaction == "mass_action"
    unit = _order_unit(_orders(ex.equation)[0]) if mass_action else "mol/(m³ s)"
    rows = []
    for form, label in RATE_CONSTANTS.items():
        kf = _built(_reaction_code(replace(o, rate_constant=form), ex, c), "kf")
        rows += [(T, label, value) for T, value in _temperature_rows(kf.kf)]
    other = " The reverse constant k_r takes the same form." if mass_action else ""
    return Law(_rate_constant(o).title, "Rate constant by temperature",
               "Temperature / °C", f"Forward rate constant k_f / ({unit})",
               tuple(rows), RATE_CONSTANTS[o.rate_constant], True,
               f"k_f of `{ex.equation}` from 5 to 65 °C, with an activation energy of "
               f"{ex.Ea / 1e3:g} kJ/mol where the form has one.{other}")


def _activity_law(o: Options, charge: int) -> Law:
    import reactions as rx
    models = {
        "ideal": rx.ActivityCoefficientIdeal(),
        "debye_huckel": rx.ActivityCoefficientDebyeHuckel(),
        "davies": rx.ActivityCoefficientDavies(),
        # The interaction term depends on the other species, so the curve has the
        # Debye-Hückel term alone, as for an ion with no partner of opposite charge.
        "sit": rx.ActivityCoefficientSIT(epsilon={}),
    }
    state = rx.State(c=np.zeros(1), T=T_REF, species_names=["X"])
    charges = np.array([float(charge)])
    rows = []
    for model, made in models.items():
        label = ACTIVITIES[model]
        for I in LAW_IONIC_STRENGTHS:
            gamma = made.activity(state, rx.AuxiliaryState(I=float(I) * 1000.0), charges)
            rows.append((round(float(I), 6), label, float(gamma[0])))
    limits = ", ".join(f"{ACTIVITIES[model]} to {limit:g} mol/L"
                       for model, limit in ACTIVITY_LIMITS.items())
    return Law(_activity_coefficients(o).title, "Activity coefficients by ionic strength",
               "Ionic strength / (mol/L)",
               f"Activity coefficient of an ion of charge {charge:+d}", tuple(rows),
               ACTIVITIES[o.activity_model], False,
               f"At 25 °C. The models hold up to about: {limits}; the dashed line marks the "
               "limit of the chosen one. The SIT curve leaves out the interactions with ions "
               "of opposite charge, which depend on the species.",
               ACTIVITY_LIMITS.get(o.activity_model))


def laws(options: Options, charge: int = 1,
         constants: Optional[Constants] = None) -> dict[str, Law]:
    """Charts of the constitutive laws a setup uses, by the title of their section.

    The activity coefficients are drawn for an ion of the given charge, and the constants
    of the reaction are those given, by default those of constants()."""
    o = normalise(options)
    drawn = {"activity": lambda: _activity_law(o, charge),
             "equilibrium_constant": lambda: _equilibrium_constant_law(o, constants),
             "rate_constant": lambda: _rate_constant_law(o, constants)}
    return {title: drawn[kind]() for kind, title in _laws(o)}


def _laws(o: Options) -> list[tuple[str, str]]:
    """The kind of each law a setup has a chart of, with the title of its section."""
    found = []
    if o.activity_model != "ideal":
        found.append(("activity", _activity_coefficients(o).title))
    if o.has_equilibrium_constant:
        found.append(("equilibrium_constant", _equilibrium_constant(o).title))
    if o.has_rate_constant:
        found.append(("rate_constant", _rate_constant(o).title))
    return found


def law_sections(options: Options) -> list[str]:
    """The titles of the sections laws() draws a chart for, in their order, without
    drawing them: drawing takes the package, which takes a moment to import."""
    return [title for _, title in _laws(normalise(options))]


# ── runs kept to compare ─────────────────────────────────────────────────────

#: How a yes-or-no choice reads in the label of a run, when it is on.
_RUN_FLAGS = {
    "programme": "temperature programme", "heat_exchange": "heat exchange",
    "sections": "a temperature per section", "ph_dependent": "pH-dependent",
    "permittivity": "permittivity of water",
}


def _condition_text(name: str, value: float, unit: str = DEFAULT_UNIT) -> str:
    return {
        "concentration": f"{in_unit(value, unit):g} {unit}",
        "salt": f"NaCl {in_unit(value, unit):g} {unit}",
        "pH": f"pH {value:g}",
        "t_end": f"{value:g} s",
        "T": f"{value - 273.15:g} °C",
    }[name]


def run_label(options: Options, run: Conditions,
              constants: Optional[Constants] = None, unit: str = DEFAULT_UNIT) -> str:
    """A short name for a batch run, by what sets it apart from the default setup and
    the example's conditions and constants: the run of the default setup as it opens is
    "The example"."""
    o, defaults = normalise(options), Options()
    parts = []
    for name in OPTION_NAMES:
        value = getattr(o, name)
        if value == getattr(defaults, name):
            continue
        if isinstance(value, bool):
            parts.append(_RUN_FLAGS[name] if value else f"no {_RUN_FLAGS[name]}")
        else:
            parts.append(_ALL_VALUES[name][value])
    example = conditions(o)
    for field in fields(Conditions):
        value = getattr(run, field.name)
        if value != getattr(example, field.name):
            parts.append(_condition_text(field.name, value, unit))
    if constants is not None:
        shown, example_shown = shown_constants(o, constants), shown_constants(o, _example_constants(o))
        parts += [CONSTANT_INPUTS[name].text.format(value) for name, value in shown.items()
                  if value != example_shown[name]]
    return ", ".join(parts) if parts else "The example"


def _table(found: Series, unit: str = DEFAULT_UNIT) -> dict[str, np.ndarray]:
    """A run as columns: the time and each quantity that changes, concentrations in unit."""
    table = {"t / s": found.t} | {
        f"{name} / ({unit})": values if unit == DEFAULT_UNIT
        else np.array([in_unit(float(value), unit) for value in values])
        for name, values in found.concentrations.items()}
    if found.temperature is not None:
        table["T / K"] = found.temperature
    return table


def results_csv(runs: dict[str, Series], unit: str = DEFAULT_UNIT) -> str:
    """The runs by label as CSV, concentrations in unit. A single run is a column to a
    quantity; with more, a first column names the run of each row, and a quantity one run
    lacks is left empty."""
    tables = {label: _table(found, unit) for label, found in runs.items()}
    several = len(tables) > 1
    header = list(dict.fromkeys(column for table in tables.values() for column in table))
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow((["run"] if several else []) + header)
    for label, table in tables.items():
        for row in range(len(next(iter(table.values())))):
            cells = [repr(float(table[column][row])) if column in table else ""
                     for column in header]
            writer.writerow(([label] if several else []) + cells)
    return out.getvalue()


# ── a condition swept over a range ───────────────────────────────────────────

#: The most points a sweep runs: each is a run of the script, in the browser on the site.
MOST_POINTS = 20
#: The range a sweep of each condition starts with, inside CONDITION_LIMITS.
SWEEP_RANGES = {
    "concentration": (10.0, 200.0), "salt": (0.0, 1000.0), "pH": (4.0, 10.0),
    "t_end": (1.0, 60.0), "T": (278.15, 338.15),
}


def sweep_values(low: float, high: float, points: int) -> list[float]:
    """points values from low to high, evenly spaced, to six significant figures."""
    return [float(f"{value:.6g}") for value in np.linspace(low, high, points)]


def reaction_species(options: Options) -> list[str]:
    """The species of the reaction a batch script builds, in the order of its equation."""
    o = normalise(options)
    equation = "S -> P" if o.reaction == "enzymatic" else _example(o).equation
    found = []
    for side in re.split(r"\s*<?->\s*", equation):
        for term in side.split(" + "):
            found.append(term.strip().split(" ")[-1])
    return list(dict.fromkeys(found))


def final_concentrations(namespace: dict, names: list[str]) -> dict[str, float]:
    """The concentrations of the named species at the end of a batch script's run, in
    mol/m³: the last point of its simulation, or the composition it solved for."""
    model = namespace["model"]
    result = namespace.get("result")
    if result is not None:
        return {name: float(result.y[model.species_index[name]][-1]) for name in names}
    c = namespace["c"]
    return {name: float(c[name]) for name in names}


def sweep_scripts(options: Options, run: Conditions, name: str, values: list[float],
                  constants: Optional[Constants] = None) -> list[tuple[float, str]]:
    """The script of each point of a sweep: the run with condition `name` at each value."""
    return [(value, python_script(options, replace(run, **{name: value}), constants))
            for value in values]


def shown_sweep(rows: list[tuple[float, dict[str, float]]], unit: str,
                concentration: bool) -> list[tuple[float, dict[str, float]]]:
    """A sweep's rows with the final concentrations in unit, and the swept condition too
    when it is a concentration."""
    return [(in_unit(value, unit) if concentration else value,
             {name: in_unit(c, unit) for name, c in finals.items()}) for value, finals in rows]


def sweep_csv(column: str, rows: list[tuple[float, dict[str, float]]],
              unit: str = DEFAULT_UNIT) -> str:
    """A sweep as CSV: the swept condition, then the final concentration of each species,
    as shown_sweep gives them in unit."""
    names = list(rows[0][1]) if rows else []
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([column] + [f"{name} / ({unit})" for name in names])
    for value, finals in rows:
        writer.writerow([repr(value)] + [repr(finals[name]) for name in names])
    return out.getvalue()


# ── the script as a notebook ─────────────────────────────────────────────────

#: How to install the package the scripts use, as requirements.txt does.
PACKAGE = "git+https://github.com/Yuvraj2710/thermodynamic-reactions.git@main"


def _cell(kind: str, text: str, number: int) -> dict:
    """A notebook cell of nbformat 4.5, whose cells each carry an id."""
    cell = {"cell_type": kind, "id": f"cell-{number}", "metadata": {},
            "source": text.splitlines(keepends=True)}
    if kind == "code":
        cell |= {"execution_count": None, "outputs": []}
    return cell


def _plot_code(options: Options) -> str:
    names = ", ".join(f'"{name}"' for name in reaction_species(options))
    return "\n".join([
        "import matplotlib.pyplot as plt",
        "",
        f"for name in ({names}):",
        "    plt.plot(result.t, result.y[model.species_index[name]], label=name)",
        'plt.xlabel("t / s")',
        'plt.ylabel("c / (mol/m³)")',
        "plt.legend()",
        "plt.show()",
    ])


def notebook(options: Options, run: Optional[Conditions] = None,
             link: Optional[str] = None, constants: Optional[Constants] = None,
             unit: str = DEFAULT_UNIT) -> str:
    """The script of a setup as a Jupyter notebook: its description, the imports, the
    model a block to a cell, the run, and for a simulation a plot of the results.

    link, the address of the page at this setup, goes in the first cell."""
    script = python_script(options, run, constants, unit)
    end = script.index('"""\n', 3)
    description = script[3:end].strip()
    head, main = script[end + 4:].split('\nif __name__ == "__main__":\n')
    imports, body = head.strip().split("\n\n\n", 1)
    main = textwrap.dedent(main).strip()

    summary = description.partition("\n\nMade by")[0]
    intro = ["# The reaction model", "", " ".join(summary.split())]
    if unit != DEFAULT_UNIT:
        intro += ["", f"The page showed concentrations in {unit}; the package and this notebook "
                      "work in mol/m³: 1 mol/m³ is 1 mmol/L and 0.001 mol/L."]
    if link:
        intro += ["", f"Made by the [model equations page]({link}) of the thermodynamic-reactions "
                      "documentation app, which opens at this setup."]
    intro += ["", f"It needs the package{' and matplotlib' if 'result = ' in main else ''}:",
              "", "```", f"pip install {PACKAGE}" + (" matplotlib" if "result = " in main else ""),
              "```"]
    cells = [("markdown", "\n".join(intro)), ("code", imports),
             ("markdown", "## The model")]
    cells += [("code", block.strip()) for block in body.split("\n\n") if block.strip()]
    simulated = "result = " in main
    ran = "## The run" if not normalise(options).column else "## What the solver reads"
    cells += [("markdown", ran), ("code", main)]
    if simulated:
        cells += [("markdown", "## The concentrations over time"),
                  ("code", _plot_code(options))]
    document = {
        "cells": [_cell(kind, text, number) for number, (kind, text) in enumerate(cells)],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(document, indent=1, ensure_ascii=False) + "\n"


# ── charts in words, for those who cannot see them ───────────────────────────

def _g(value: float) -> str:
    return f"{value:.3g}"


def change(name: str, values, unit: str = "", over: str = "") -> str:
    """How a quantity goes from its first value to its last, in words: rises, falls or
    stays, with over saying across what."""
    first, last = float(values[0]), float(values[-1])
    unit = f" {unit}" if unit else ""
    tail = f" {over}" if over else ""
    if math.isclose(first, last, rel_tol=1e-3, abs_tol=1e-12):
        return f"{name} stays at {_g(first)}{unit}{tail}"
    verb = "rises" if last > first else "falls"
    return f"{name} {verb} from {_g(first)} to {_g(last)}{unit}{tail}"


def run_summary(found: Series, unit: str = DEFAULT_UNIT) -> str:
    """The concentrations of a run in a sentence, in unit."""
    over = f"over {_g(found.t[-1])} s"
    parts = [change(name, np.asarray(values) * UNITS[unit], unit)
             for name, values in found.concentrations.items()]
    if not parts:
        return f"No concentration changes {over}."
    return "; ".join(parts) + f", {over}."


def temperature_summary(found: Series) -> str:
    """The temperature of a run in a sentence, in °C."""
    return change("The temperature", np.asarray(found.temperature) - 273.15, "°C",
                  f"over {_g(found.t[-1])} s") + "."


def sweep_summary(column: str, rows: list[tuple[float, dict[str, float]]],
                  concentration_unit: str = DEFAULT_UNIT) -> str:
    """Where each species ends highest and lowest over a sweep, in a sentence: rows as
    shown_sweep gives them in concentration_unit."""
    if not rows:
        return "The sweep has no points."
    name, unit = _unit(column)
    unit = f" {unit}" if unit else ""
    parts = []
    for species in rows[0][1]:
        values = [(finals[species], x) for x, finals in rows]
        (low, at_low), (high, at_high) = min(values), max(values)
        parts.append(f"{species} ends highest, {_g(high)} {concentration_unit}, at "
                     f"{_g(at_high)}{unit}, and lowest, {_g(low)} {concentration_unit}, at "
                     f"{_g(at_low)}{unit}")
    return (f"As {name[0].lower() + name[1:]} goes from {_g(rows[0][0])} to "
            f"{_g(rows[-1][0])}{unit}: " + "; ".join(parts) + ".")


def _unit(axis: str) -> tuple[str, str]:
    """An axis title "name / (unit)" as its name and unit."""
    name, _, unit = axis.partition(" / ")
    if unit.startswith("(") and unit.endswith(")"):
        unit = unit[1:-1]
    return name, unit


def law_summary(law: Law) -> str:
    """The setup's model on a law's chart, in a sentence."""
    values = [value for _, model, value in law.rows if model == law.chosen]
    xs = [x for x, model, _ in law.rows if model == law.chosen]
    x_name, x_unit = _unit(law.x)
    y_name, y_unit = _unit(law.y)
    y_name = y_name[0].lower() + y_name[1:]
    return (f"{law.chosen}: " + change(f"the {y_name}", values, y_unit,
                                       f"as {x_name.lower()} goes from {_g(xs[0])} to "
                                       f"{_g(xs[-1])} {x_unit}") + ".")


def law_table(law: Law) -> dict[str, list[float]]:
    """A law's chart as columns: its x, then a column for each model."""
    first = law.rows[0][1]
    columns: dict[str, list[float]] = {law.x: [x for x, model, _ in law.rows if model == first]}
    for _, model, value in law.rows:
        columns.setdefault(model, []).append(value)
    return columns
