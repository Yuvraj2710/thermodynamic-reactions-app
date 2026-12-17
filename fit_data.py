"""The fit to data page's content: measured concentrations of a batch, read from CSV or
made by the model, and the script that fits the constants of the reaction to them.

The reaction is A <-> B in a batch, a ThermodynamicReaction with K by van 't Hoff and
k_f by Arrhenius. The fit finds k_f and K at 25 °C, as their logarithms, and the
activation energy; the reaction enthalpy is taken as known. Runs at more than one
temperature tell the activation energy apart from k_f. The page runs the script it
shows, so the script a visitor downloads makes the fit they see. Nothing here needs
Streamlit, so the tests check it on its own.
"""

from __future__ import annotations

import contextlib
import csv
import io
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

R = 8.314462618   # J/(mol K)
T_REF = 298.15    # K
DH = -10e3        # J/mol, the reaction enthalpy, taken as known

SPECIES = ("A", "B")


@dataclass(frozen=True)
class Parameter:
    """A value the fit can find: its name in the script, and how the page shows it."""

    name: str
    label: str
    unit: str
    true: float      # the value the sample data is made with
    start: float     # where the fit starts by default
    low: float
    high: float
    help: str


PARAMETERS = {
    "log10_kf": Parameter("log10_kf", "log₁₀ k_f at 25 °C", "k_f in mol/(m³ s)", 0.0, -0.5,
                          -4.0, 4.0, "The forward rate constant, fitted as its logarithm "
                          "since it can span decades."),
    "log10_K": Parameter("log10_K", "log₁₀ K at 25 °C", "", math.log10(4.0), 0.0, -4.0, 4.0,
                         "The equilibrium constant, fitted as its logarithm."),
    "Ea": Parameter("Ea", "Ea", "kJ/mol", 50.0, 40.0, 0.0, 200.0,
                    "The activation energy of k_f. Only runs at more than one temperature "
                    "can tell it apart from k_f."),
}

#: The sample: a run at each temperature (°C), measured every 5 minutes for an hour,
#: with noise of NOISE mol/m³ added.
SAMPLE_CELSIUS = (25.0, 45.0)
SAMPLE_TIMES = tuple(float(t) for t in range(0, 3601, 300))
SAMPLE_START = 100.0
NOISE = 1.0
SEED = 41

#: What the page takes from a CSV.
MOST_ROWS = 2000
MOST_TEMPERATURES = 5
CELSIUS = (0.0, 100.0)


class DataError(ValueError):
    """What is wrong with measurements, said for the visitor."""


@dataclass(frozen=True)
class Data:
    """Measurements: time (s), concentration (mol/m³) and temperature (°C) of each."""

    t: tuple[float, ...]
    c: tuple[float, ...]
    celsius: tuple[float, ...]

    @property
    def temperatures(self) -> list[float]:
        return sorted(set(self.celsius))


#: The columns a CSV names, by a letter, whose case tells t from T, or by a word.
COLUMNS = {"t": "t", "c": "c", "C": "c", "T": "T"}
WORDS = {"time": "t", "concentration": "c", "temperature": "T"}


def _column(name: str) -> Optional[str]:
    """The column a header names, before any unit: t, c or T."""
    base = name.split("/")[0].split("(")[0].strip()
    return COLUMNS.get(base) or WORDS.get(base.lower())


def read_csv(text: str, default_celsius: float = 25.0) -> Data:
    """The measurements of a CSV with columns t (s) and c (mmol/L), and T (°C) for
    runs at more than one temperature; without it, all are at default_celsius.

    Raises:
        DataError: saying what is wrong, and where.
    """
    rows = [row for row in csv.reader(io.StringIO(text.lstrip("\ufeff")))
            if any(cell.strip() for cell in row)]
    if not rows:
        raise DataError("The file is empty.")
    columns: dict[str, int] = {}
    for index, name in enumerate(rows[0]):
        found = _column(name)
        if found and found not in columns:
            columns[found] = index
    for name in ("t", "c"):
        if name not in columns:
            raise DataError(f"The first row has to name the columns: t (in s) and c (in "
                            f"mmol/L), and T (in °C) for runs at more than one temperature. "
                            f"It has no column {name}.")
    body = rows[1:]
    if not body:
        raise DataError("The file has no measurements under its header.")
    if len(body) > MOST_ROWS:
        raise DataError(f"The file has {len(body)} measurements; the page takes up to "
                        f"{MOST_ROWS}.")
    t, c, celsius = [], [], []
    for number, row in enumerate(body, 2):
        values = {}
        for name, index in columns.items():
            cell = row[index].strip() if index < len(row) else ""
            try:
                value = float(cell)
            except ValueError:
                shown = f'"{cell}"' if cell else "nothing"
                raise DataError(f"Row {number} has {shown} for {name}, which is not a "
                                f"number.") from None
            if not math.isfinite(value):
                raise DataError(f"Row {number} has {cell} for {name}, which is not a "
                                f"finite number.")
            values[name] = value
        if values["t"] < 0:
            raise DataError(f"Row {number} has a negative time, {values['t']:g} s.")
        if values["c"] < 0:
            raise DataError(f"Row {number} has a negative concentration, {values['c']:g} "
                            f"mmol/L.")
        T = values.get("T", default_celsius)
        if not CELSIUS[0] <= T <= CELSIUS[1]:
            raise DataError(f"Row {number} has a temperature of {T:g} °C; the page takes "
                            f"{CELSIUS[0]:g} to {CELSIUS[1]:g} °C.")
        t.append(values["t"])
        c.append(values["c"])
        celsius.append(T)
    data = Data(tuple(t), tuple(c), tuple(celsius))
    if len(data.temperatures) > MOST_TEMPERATURES:
        raise DataError(f"The file has runs at {len(data.temperatures)} temperatures; the "
                        f"page takes up to {MOST_TEMPERATURES}.")
    for T in data.temperatures:
        if max(time for time, at in zip(data.t, data.celsius) if at == T) <= 0:
            raise DataError(f"The run at {T:g} °C has no measurement after t = 0.")
    return data


def write_csv(data: Data) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["t / s", "c / (mmol/L)", "T / °C"])
    for row in zip(data.t, data.c, data.celsius):
        writer.writerow([f"{value:g}" for value in row])
    return out.getvalue()


def _model(log10_kf: float, log10_K: float, Ea: float):
    import reactions as rx

    K = rx.EquilibriumConstantVantHoff(dH=DH, dS=DH / T_REF + R * math.log(10**log10_K),
                                       T_ref=T_REF)
    kf = rx.RateConstantArrhenius(A=10**log10_kf * math.exp(Ea * 1e3 / (R * T_REF)),
                                  Ea=Ea * 1e3)
    return rx.ReactionModel(
        components=[rx.Component("A"), rx.Component("B")],
        reactions=[rx.ThermodynamicReaction("A <-> B", mode="kinetic", equilibrium_constant=K,
                                            rate_constant=kf)])


def sample() -> Data:
    """Measurements of A made by the model at the true values, with noise added."""
    import reactions as rx

    truth = {name: p.true for name, p in PARAMETERS.items()}
    model = _model(**truth)
    rng = np.random.default_rng(SEED)
    t, c, celsius = [], [], []
    for T in SAMPLE_CELSIUS:
        run = rx.simulate(model, {"A": SAMPLE_START, "B": 0.0}, (0.0, SAMPLE_TIMES[-1]),
                          T=T + 273.15)
        clean = run.sol(np.array(SAMPLE_TIMES))[model.species_index["A"]]
        noisy = clean + rng.normal(0.0, NOISE, clean.size)
        t += SAMPLE_TIMES
        c += [round(max(float(value), 0.0), 2) for value in noisy]
        celsius += [T] * len(SAMPLE_TIMES)
    return Data(tuple(t), tuple(c), tuple(celsius))


@dataclass(frozen=True)
class Setup:
    """How to fit: what the column c measures, what the batch starts from (mol/m³),
    the value of each parameter (the start of those fitted, else held), the bounds of
    those fitted, and the uncertainty of each measurement (mol/m³), if known."""

    species: str = "A"
    start_A: float = SAMPLE_START
    start_B: float = 0.0
    fitted: tuple[str, ...] = ("log10_kf", "log10_K", "Ea")
    values: dict = field(default_factory=lambda: {n: p.start for n, p in PARAMETERS.items()})
    bounds: dict = field(default_factory=dict)
    sigma: Optional[float] = None


def _numbers(values, per_line: int = 10) -> str:
    text = [f"{value:g}" for value in values]
    lines = [", ".join(text[i:i + per_line]) for i in range(0, len(text), per_line)]
    return "[\n    " + ",\n    ".join(lines) + ",\n]"


def script(setup: Setup, data: Data) -> str:
    """The script that fits the setup's parameters to the measurements."""
    fitted = [name for name in PARAMETERS if name in setup.fitted]
    held = [name for name in PARAMETERS if name not in setup.fitted]
    defaults = ", ".join(f"{name}={setup.values[name]:g}" for name in PARAMETERS)
    initial = ", ".join(f'"{name}": {setup.values[name]:g}' for name in fitted)
    bounds = ", ".join(f'"{name}": ({low:g}, {high:g})' for name, (low, high)
                       in setup.bounds.items() if name in fitted)
    arguments = [f"initial={{{initial}}}"]
    if bounds:
        arguments.append(f"bounds={{{bounds}}}")
    if setup.sigma is not None:
        arguments.append(f"sigma={setup.sigma:g}")
    names = {"log10_kf": "k_f", "log10_K": "K", "Ea": "Ea"}
    what = " and ".join([", ".join(names[n] for n in fitted[:-1]), names[fitted[-1]]]
                        if len(fitted) > 1 else [names[fitted[0]]])
    held_text = ("" if not held else "\nHeld at their values: "
                 + ", ".join(f"{names[n]}" for n in held) + ".")
    return f'''"""Fit {what} of A <-> B to measured concentrations of {setup.species} in a batch.

The batch starts with {setup.start_A:g} mmol/L of A and {setup.start_B:g} mmol/L of B. k_f and K are
fitted at 25 °C as their logarithms, Ea in kJ/mol; the reaction enthalpy is taken
as known.{held_text}
The package works in mol/m³: 1 mol/m³ is 1 mmol/L.
"""

import math

import numpy as np
import reactions as rx

R = 8.314462618  # J/(mol K)
T_REF = 298.15   # K
dH = {DH:g}      # J/mol, the reaction enthalpy, taken as known

# The measurements: time (s), concentration of {setup.species} (mol/m³) and temperature (K)
t = np.array({_numbers(data.t)})
c = np.array({_numbers(data.c)})
T = np.array({_numbers(round(T + 273.15, 6) for T in data.celsius)})

c0 = {{"A": {setup.start_A:g}, "B": {setup.start_B:g}}}


def model(log10_kf, log10_K, Ea):
    """A <-> B with k_f and K at 25 °C, and Ea in kJ/mol."""
    K = rx.EquilibriumConstantVantHoff(dH=dH, dS=dH / T_REF + R * math.log(10**log10_K),
                                       T_ref=T_REF)
    kf = rx.RateConstantArrhenius(A=10**log10_kf * math.exp(Ea * 1e3 / (R * T_REF)),
                                  Ea=Ea * 1e3)
    return rx.ReactionModel(
        components=[rx.Component("A"), rx.Component("B")],
        reactions=[rx.ThermodynamicReaction("A <-> B", mode="kinetic",
                                            equilibrium_constant=K, rate_constant=kf)],
    )


def run(temperature, times, {defaults}):
    """The concentration of {setup.species} at the times of a run at a temperature."""
    m = model(log10_kf, log10_K, Ea)
    found = rx.simulate(m, c0, (0.0, float(np.max(times))), T=temperature)
    return found.sol(times)[m.species_index["{setup.species}"]]


def predict(**values):
    """The concentration of {setup.species} at each measurement: a run at each temperature."""
    found = np.empty_like(c)
    for temperature in np.unique(T):
        at = T == temperature
        found[at] = run(float(temperature), t[at], **values)
    return found


result = rx.fit(predict, c, {", ".join(arguments)})
for name in result.names:
    print(f"{{name}} = {{result.values[name]:.4g}} ± {{result.standard_errors[name]:.2g}}")
'''


@dataclass
class Fitted:
    """What the script finds, and the function of a run at the values it finds."""

    names: list[str]
    values: dict[str, float]
    errors: dict[str, float]
    predicted: np.ndarray
    residuals: np.ndarray
    printed: str
    run: object


def fit(code: str) -> Fitted:
    """Run a script of script() and take its fit."""
    namespace: dict = {"__name__": "__fit__"}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(code, "fit.py", "exec"), namespace)
    result = namespace["result"]
    return Fitted(result.names, result.values, result.standard_errors, result.predicted,
                  result.residuals, printed.getvalue(), namespace["run"])


# ── what the page shows of a fit ─────────────────────────────────────────────

def value_text(name: str, value: float, error: float) -> str:
    """A fitted value with its standard error, and what it means for a logarithm."""
    if not math.isfinite(error):
        return f"{value:.4g}, not fixed by the data"
    shown = f"{value:.4g} ± {error:.2g}"
    if name.startswith("log10_"):
        plain = 10**value
        shown += f" (so {name[6:].replace('kf', 'k_f')} = {plain:.4g} ± {math.log(10) * plain * error:.2g})"
    return shown


def results_table(setup: Setup, found: Fitted, sample_data: bool) -> list[dict]:
    """A row for each fitted value: the value, its standard error, and, for the sample
    data, the true value and how many standard errors the fit is from it."""
    rows = []
    for name in found.names:
        p = PARAMETERS[name]
        row = {"Value": p.label + (f" ({p.unit})" if p.unit and name == "Ea" else ""),
               "Fitted": found.values[name], "Standard error": found.errors[name]}
        if sample_data:
            row["True"] = p.true
            error = found.errors[name]
            row["Off by (standard errors)"] = (abs(found.values[name] - p.true) / error
                                               if error > 0 and math.isfinite(error)
                                               else math.nan)
        rows.append(row)
    return rows


def curve_rows(data: Data, found: Fitted, points: int = 121) -> list[tuple[float, str, float]]:
    """(t, run, c) of the fitted curve of each temperature."""
    rows = []
    for T in data.temperatures:
        end = max(time for time, at in zip(data.t, data.celsius) if at == T)
        times = np.linspace(0.0, end, points)
        values = found.run(T + 273.15, times, **found.values)
        rows += [(round(float(time), 6), f"{T:g} °C", float(value))
                 for time, value in zip(times, values)]
    return rows


def fit_summary(data: Data, found: Fitted, species: str) -> str:
    shown = [f"{T:g}" for T in data.temperatures]
    runs = shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]
    rms = float(np.sqrt(np.mean(found.residuals**2)))
    return (f"The measured concentration of {species} against time at {runs} °C, with the "
            f"fitted curves through them. The fit is off by {rms:.3g} mmol/L on average "
            f"(root mean square).")


def residual_summary(found: Fitted) -> str:
    worst = int(np.argmax(np.abs(found.residuals)))
    return (f"The residual of each measurement, fitted minus measured: from "
            f"{found.residuals.min():.3g} to {found.residuals.max():.3g} mmol/L, largest "
            f"in size at measurement {worst + 1}.")
