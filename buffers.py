"""The buffers page's content: the buffers of reactions.common, and the script that
works out a buffer's speciation, titration curve and buffer capacity.

The page shows what the script computes, by running it: the script a visitor copies
draws the charts they see. Nothing here needs Streamlit, so the tests check it on its
own. Concentrations are in mol/m³, as the package has them: 1 mol/m³ is 1 mmol/L.
"""

from __future__ import annotations

import contextlib
import io
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Step:
    """An ionisation of a buffer at 25 °C, as reactions.common gives it."""

    pKa: float
    dH: float    # J/mol
    dCp: float   # J/(mol K)


@dataclass(frozen=True)
class Buffer:
    """A buffer of reactions.common.

    forms are its species from the most protonated to the least, and salts what each
    form is made up from: the form with Na+ or Cl- to balance its charge."""

    name: str
    component: str      # the Component in reactions.common
    equilibria: str     # the function of reactions.common that gives its reactions
    forms: tuple[str, ...]
    charges: tuple[int, ...]
    steps: tuple[Step, ...]
    salts: tuple[str, ...]
    made_from: int      # the form the page makes it up from at first


BUFFERS = {
    "acetate": Buffer("Acetate", "acetic_acid", "acetic_acid_equilibria", ("HAc", "Ac-"),
                      (0, -1), (Step(4.756, -0.41e3, -142.0),),
                      ("acetic acid", "sodium acetate"), 0),
    "phosphate": Buffer("Phosphate", "phosphate", "phosphate_equilibria",
                        ("H3PO4", "H2PO4-", "HPO4-2", "PO4-3"), (0, -1, -2, -3),
                        (Step(2.148, -8.0e3, -141.0), Step(7.198, 3.6e3, -230.0),
                         Step(12.35, 16.0e3, -242.0)),
                        ("H3PO4", "NaH2PO4", "Na2HPO4", "Na3PO4"), 1),
    "citrate": Buffer("Citrate", "citric_acid", "citric_acid_equilibria",
                      ("H3Cit", "H2Cit-", "HCit-2", "Cit-3"), (0, -1, -2, -3),
                      (Step(3.128, 4.07e3, -131.0), Step(4.761, 2.23e3, -178.0),
                       Step(6.396, -3.38e3, -254.0)),
                      ("citric acid", "monosodium citrate", "disodium citrate",
                       "trisodium citrate"), 0),
    "tris": Buffer("Tris", "tris", "tris_equilibria", ("TrisH+", "Tris"), (1, 0),
                   (Step(8.072, 47.45e3, -59.0),), ("Tris-HCl", "Tris base"), 1),
    "hepes": Buffer("HEPES", "hepes", "hepes_equilibria", ("HEPESH", "HEPES-"), (0, -1),
                    (Step(7.564, 20.4e3, 47.0),), ("HEPES, the free acid", "sodium HEPES"), 0),
    "mops": Buffer("MOPS", "mops", "mops_equilibria", ("MOPSH", "MOPS-"), (0, -1),
                   (Step(7.184, 21.1e3, 25.0),), ("MOPS, the free acid", "sodium MOPS"), 0),
}

#: The activity coefficient models, as the package makes them.
ACTIVITIES = {
    "ideal": ("Ideal", "rx.ActivityCoefficientIdeal()"),
    "debye_huckel": ("Debye-Hückel", "rx.ActivityCoefficientDebyeHuckel()"),
    "davies": ("Davies", "rx.ActivityCoefficientDavies()"),
    "sit": ("SIT", "rx.ActivityCoefficientSIT(common.SIT_EPSILON)"),
}

#: The titrants, at TITRANT mol/m³: what a litre of each holds, by species.
TITRANTS = {"NaOH": ("Na+", "OH-"), "HCl": ("H+", "Cl-")}
TITRANT = 100.0        # mol/m³, 0.1 M
SAMPLE_VOLUME = 10.0   # mL of buffer titrated
PH_STEP = 0.1

#: What the inputs allow: total and NaCl in mol/m³, the temperature in °C, near the
#: 25 °C the buffers' constants are given at.
TOTAL = (1.0, 200.0)
SALT = (0.0, 500.0)
CELSIUS = (5.0, 50.0)


@dataclass(frozen=True)
class Setup:
    """A buffer as the page makes it up: from one of its forms, at a total concentration
    (mol/m³) with NaCl (mol/m³), at T (K), titrated with a titrant of TITRANTS: by default
    NaOH, or HCl for a buffer made up from its least protonated form, which NaOH can take
    no proton from."""

    buffer: str = "phosphate"
    made_from: Optional[int] = None   # None: the buffer's own default
    total: float = 50.0
    salt: float = 100.0
    T: float = 298.15
    activity: str = "davies"
    titrant: Optional[str] = None

    @property
    def form(self) -> int:
        return BUFFERS[self.buffer].made_from if self.made_from is None else self.made_from

    @property
    def titrated_with(self) -> str:
        if self.titrant is not None:
            return self.titrant
        return "HCl" if self.form == len(BUFFERS[self.buffer].forms) - 1 else "NaOH"


def pKas(buffer: str, T: float) -> list[float]:
    """The pKa of each step of a buffer at T, from its pKa, ΔH° and ΔCp° at 25 °C."""
    import reactions as rx

    return [-math.log10(rx.pKa(step.pKa, dH=step.dH, dCp=step.dCp).K(T))
            for step in BUFFERS[buffer].steps]


def pH_range(buffer: str) -> tuple[float, float]:
    """The pH the charts span: two units past the buffer's pKa values, within 1 to 13."""
    values = [step.pKa for step in BUFFERS[buffer].steps]
    return max(1.0, math.floor(min(values)) - 2.0), min(13.0, math.ceil(max(values)) + 2.0)


def made_up(setup: Setup) -> dict[str, float]:
    """What the buffer holds as made up, by species, in mol/m³: its form with Na+ or
    Cl- to balance the charge, the NaCl, and water's H+ and OH- at pH 7 to start."""
    b = BUFFERS[setup.buffer]
    charge = b.charges[setup.form]
    return {b.forms[setup.form]: setup.total,
            "Na+": setup.salt + max(-charge, 0) * setup.total,
            "Cl-": setup.salt + max(charge, 0) * setup.total,
            "H+": 1e-4, "OH-": 1e-4}


def equivalents(setup: Setup) -> int:
    """How many protons the titrant can take from, or give to, each molecule of the
    form the buffer is made up from: at least one."""
    form = setup.form
    found = len(BUFFERS[setup.buffer].forms) - 1 - form if setup.titrated_with == "NaOH" else form
    return max(found, 1)


def titrant_volume(setup: Setup) -> float:
    """The mL of titrant the titration runs to: half an equivalent past the last."""
    per_equivalent = setup.total * SAMPLE_VOLUME / TITRANT
    return round((equivalents(setup) + 0.5) * per_equivalent, 6)


def _number(value: float) -> str:
    return f"{value:g}"


def script(setup: Setup) -> str:
    """The script that works the buffer out, as the page runs it."""
    b = BUFFERS[setup.buffer]
    activity_name, activity = ACTIVITIES[setup.activity]
    low, high = pH_range(setup.buffer)
    points = round((high - low) / PH_STEP) + 1
    c0 = made_up(setup)
    salt = b.salts[setup.form]
    base, acid = TITRANTS[setup.titrated_with]
    steps = "\n".join(f"    ({s.pKa:g}, {s.dH:g}, {s.dCp:g})," for s in b.steps)
    composition = ", ".join(f'"{name}": {_number(value)}' for name, value in c0.items())
    end = titrant_volume(setup)
    return f'''"""{b.name} buffer: speciation, titration curve and buffer capacity.

Made up from {salt} at {_number(setup.total)} mmol/L, with {_number(setup.salt)} mmol/L NaCl.
At {_number(round(setup.T - 273.15, 6))} °C, with {activity_name} activity coefficients.
The package works in mol/m³: 1 mol/m³ is 1 mmol/L.
"""

import math

import numpy as np
import reactions as rx
from reactions import common

T = {_number(setup.T)}  # K

model = rx.ReactionModel(
    components=[common.water, common.H_plus, common.OH_minus, common.{b.component},
                rx.Component("Na+", charge=+1), rx.Component("Cl-", charge=-1)],
    reactions=[common.autoionization(), *common.{b.equilibria}()],
    activity_coefficient={activity},
    T=T,
)

# The buffer as made up, in mol/m³: {salt} and NaCl in water, which starts at pH 7.
c0 = {{{composition}}}
pH = rx.equilibrium_pH(model, c0)
print(f"pH as made up: {{pH:.2f}}")

# The pKa of each step at T, from its pKa, ΔH° (J/mol) and ΔCp° (J/(mol K)) at 25 °C
steps = [
{steps}
]
pKas = [-math.log10(rx.pKa(pKa, dH=dH, dCp=dCp).K(T)) for pKa, dH, dCp in steps]
print("pKa at T:", ", ".join(f"{{p:.3f}}" for p in pKas))

pH_values = np.linspace({_number(low)}, {_number(high)}, {points})

# Speciation: the fraction of each form against pH, in ideal solution from the pKa
# values, and with the activity coefficients, holding the activity of H+ at each pH
forms = {list(b.forms)!r}
ideal = rx.speciation_fractions(pH_values, pKas)
sweep = rx.solve_equilibrium_sweep(model, pH_values, c0)
fractions = np.column_stack([sweep[form] for form in forms]) / {_number(setup.total)}

# Titration: {_number(SAMPLE_VOLUME)} mL of the buffer with 0.1 M {setup.titrated_with}, which is {_number(TITRANT)} mol/m³
volumes = np.linspace(0.0, {_number(end)}, 51)  # mL
titration = rx.titration_curve(model, c0, {{"{base}": {_number(TITRANT)}, "{acid}": {_number(TITRANT)}}},
                               volumes, sample_volume={_number(SAMPLE_VOLUME)})

# Buffer capacity, in mol/m³ per pH, of the {b.component} and of water itself, with the
# Na+ and Cl- of the buffer as made up around it
capacity = rx.buffer_capacity(model, {{"{b.component}": {_number(setup.total)}}}, pH_values,
                              prescribed={{"Na+": c0["Na+"], "Cl-": c0["Cl-"]}})
'''


@dataclass
class Results:
    """What the script works out."""

    pH: float
    pKas: list[float]
    pH_values: np.ndarray
    forms: list[str]
    ideal: np.ndarray
    fractions: np.ndarray
    volumes: np.ndarray
    titration: np.ndarray
    capacity: dict[str, np.ndarray]
    printed: str


def run(code: str) -> Results:
    """Run a script of script() and take what it works out."""
    namespace: dict = {"__name__": "__buffer__"}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(code, "buffer.py", "exec"), namespace)
    return Results(namespace["pH"], namespace["pKas"], namespace["pH_values"],
                   namespace["forms"], namespace["ideal"], namespace["fractions"],
                   namespace["volumes"], namespace["titration"], namespace["capacity"],
                   printed.getvalue())


# ── what the charts draw, and say in words ───────────────────────────────────

def speciation_rows(found: Results) -> list[tuple[float, str, str, float]]:
    """(pH, form, model, fraction) of each point of the speciation chart."""
    return [(round(float(pH), 6), form, model, float(values[i, j]))
            for model, values in (("With activities", found.fractions),
                                  ("Ideal", found.ideal))
            for i, pH in enumerate(found.pH_values)
            for j, form in enumerate(found.forms)]


def titration_rows(found: Results) -> list[tuple[float, float]]:
    return [(round(float(v), 6), float(pH)) for v, pH in zip(found.volumes, found.titration)]


def capacity_rows(found: Results, component: str) -> list[tuple[float, str, float]]:
    """(pH, part, β) of the capacity chart: the buffer's, water's and their sum."""
    parts = {BUFFERS_BY_COMPONENT[component].name: found.capacity[component],
             "Water": found.capacity["water"],
             "Total": found.capacity[component] + found.capacity["water"]}
    return [(round(float(pH), 6), part, float(values[i]))
            for part, values in parts.items() for i, pH in enumerate(found.pH_values)]


BUFFERS_BY_COMPONENT = {b.component: b for b in BUFFERS.values()}


def speciation_summary(setup: Setup, found: Results) -> str:
    b = BUFFERS[setup.buffer]
    at = _listed([f"{p:.2f}" for p in found.pKas])
    middle = int(np.argmin(np.abs(found.pH_values - found.pH)))
    most = found.forms[int(np.argmax(found.fractions[middle]))]
    pKa = "pKa is" if len(found.pKas) == 1 else "pKa values are"
    return (f"{b.name}: the fraction of each form against pH, from {found.forms[0]} at low pH "
            f"to {found.forms[-1]} at high pH. The {pKa} {at} at "
            f"{_number(round(setup.T - 273.15, 6))} °C. As made up, at pH {found.pH:.2f}, "
            f"the main form is {most}.")


def _listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def titration_summary(setup: Setup, found: Results) -> str:
    return (f"Adding {found.volumes[-1]:g} mL of 0.1 M {setup.titrated_with} to {SAMPLE_VOLUME:g} mL "
            f"of the buffer takes its pH from {found.titration[0]:.2f} to "
            f"{found.titration[-1]:.2f}.")


def capacity_summary(setup: Setup, found: Results) -> str:
    b = BUFFERS[setup.buffer]
    own, water = found.capacity[b.component], found.capacity["water"]
    i = int(np.argmax(own))
    peak = (f"{b.name}'s buffer capacity peaks at {own[i]:.3g} mmol/L per pH, at pH "
            f"{found.pH_values[i]:.1f}.")
    more = np.flatnonzero(own > water)
    if not more.size:
        return peak + " Water's own capacity, from free H+ and OH-, is larger at every pH."
    return (peak + f" It takes up more base than water itself does from pH "
            f"{found.pH_values[more[0]]:.1f} to {found.pH_values[more[-1]]:.1f}.")


# ── the page's address ───────────────────────────────────────────────────────

def to_query(setup: Setup) -> dict[str, str]:
    """The address query of a setup: what differs from the default one."""
    default, query = Setup(), {}
    b = BUFFERS[setup.buffer]
    if setup.buffer != default.buffer:
        query["buffer"] = setup.buffer
    if setup.form != b.made_from:
        query["from"] = b.forms[setup.form]
    for name in ("total", "salt"):
        if getattr(setup, name) != getattr(default, name):
            query[name] = _number(getattr(setup, name))
    if setup.T != default.T:
        query["celsius"] = _number(round(setup.T - 273.15, 6))
    if setup.activity != default.activity:
        query["activity"] = setup.activity
    if setup.titrant is not None and setup.titrant != Setup(setup.buffer, setup.made_from).titrated_with:
        query["titrant"] = setup.titrant
    return query


def _within(text: Optional[str], limits: tuple[float, float], default: float) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return default
    return min(max(value, limits[0]), limits[1]) if math.isfinite(value) else default


def from_query(query: dict[str, str]) -> Setup:
    """The setup an address names: what it gets wrong, or leaves out, is the default's."""
    default = Setup()
    buffer = query.get("buffer") if query.get("buffer") in BUFFERS else default.buffer
    forms = BUFFERS[buffer].forms
    made_from = forms.index(query["from"]) if query.get("from") in forms else None
    celsius = _within(query.get("celsius"), CELSIUS, default.T - 273.15)
    return Setup(
        buffer=buffer, made_from=made_from,
        total=_within(query.get("total"), TOTAL, default.total),
        salt=_within(query.get("salt"), SALT, default.salt),
        T=round(celsius + 273.15, 6),
        activity=query.get("activity") if query.get("activity") in ACTIVITIES else default.activity,
        titrant=query.get("titrant") if query.get("titrant") in TITRANTS else None,
    )
