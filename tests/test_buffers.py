"""The buffers page's content, without Streamlit: the buffers of reactions.common, the
script that works one out, and what its charts say."""

import ast
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

rx = pytest.importorskip("reactions")
from reactions import common

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import buffers as bf

TEMPERATURES = (278.15, 298.15, 323.15)


@pytest.fixture(scope="module")
def worked():
    """Each buffer as it opens, worked out."""
    return {name: bf.run(bf.script(bf.Setup(buffer=name))) for name in bf.BUFFERS}


def test_every_buffer_of_common_is_there():
    made = {name for name in dir(common) if name.endswith("_equilibria")}
    assert {b.equilibria for b in bf.BUFFERS.values()} == made


@pytest.mark.parametrize("name", list(bf.BUFFERS))
def test_a_buffer_has_the_forms_and_constants_of_common(name):
    b = bf.BUFFERS[name]
    component = getattr(common, b.component)
    assert tuple(sp.name for sp in component.species) == b.forms
    assert tuple(sp.charge for sp in component.species) == b.charges
    reactions = getattr(common, b.equilibria)()
    assert len(reactions) == len(b.steps) == len(b.forms) - 1 == len(b.salts) - 1
    for T in TEMPERATURES:
        # The pKa the page works out is the one the package's own reactions hold.
        assert bf.pKas(name, T) == pytest.approx([-math.log10(r._K.K(T)) for r in reactions],
                                                 abs=1e-12)
    # A form with its counter-ions is neutral.
    for form in range(len(b.forms)):
        c0 = bf.made_up(bf.Setup(buffer=name, made_from=form))
        charge = sum(c0[sp] * z for sp, z in zip(b.forms, b.charges) if sp in c0)
        assert charge + c0["Na+"] - c0["Cl-"] + c0["H+"] - c0["OH-"] == pytest.approx(0.0)


@pytest.mark.parametrize("name", list(bf.BUFFERS))
def test_the_script_is_python_and_works_out_every_chart(name, worked):
    code = bf.script(bf.Setup(buffer=name))
    ast.parse(code)
    found = worked[name]
    b = bf.BUFFERS[name]
    assert found.forms == list(b.forms)
    assert f"pH as made up: {found.pH:.2f}" in found.printed
    low, high = bf.pH_range(name)
    assert found.pH_values[0] == low and found.pH_values[-1] == high
    # Each form's share adds up to the whole, ideal or with activities.
    np.testing.assert_allclose(found.ideal.sum(axis=1), 1.0)
    np.testing.assert_allclose(found.fractions.sum(axis=1), 1.0, rtol=1e-6)
    assert len(found.titration) == len(found.volumes) == 51
    assert found.titration[0] == pytest.approx(found.pH)
    assert set(found.capacity) == {b.component, "water"}
    assert (found.capacity[b.component] > 0).all()
    # The capacity peaks near a pKa, as 2.3 c / 4 for a step on its own.
    peak = found.pH_values[np.argmax(found.capacity[b.component])]
    assert min(abs(peak - p) for p in found.pKas) < 0.8


def test_the_titration_goes_the_way_of_the_titrant():
    base = bf.run(bf.script(bf.Setup(buffer="hepes")))
    acid = bf.run(bf.script(bf.Setup(buffer="hepes", titrant="HCl")))
    assert (np.diff(base.titration) > 0).all()
    assert (np.diff(acid.titration) < 0).all()
    # Tris base takes no base: it is titrated with acid unless asked.
    assert bf.Setup(buffer="tris").titrated_with == "HCl"
    assert bf.Setup(buffer="tris", made_from=0).titrated_with == "NaOH"


def test_the_titration_runs_past_the_last_equivalence():
    setup = bf.Setup(buffer="phosphate", made_from=1)
    # 10 mL of 50 mmol/L takes 5 mL of 0.1 M NaOH a proton: two protons, then half a step.
    assert bf.titrant_volume(setup) == pytest.approx(12.5)
    # Na3PO4 goes to HCl, which gives each PO4-3 three protons.
    assert bf.titrant_volume(replace(setup, made_from=3)) == pytest.approx(17.5)
    # NaOH can take none from it: the titration still runs one step and a half.
    assert bf.titrant_volume(replace(setup, made_from=3, titrant="NaOH")) == pytest.approx(7.5)


def test_temperature_and_salt_move_the_curves():
    base = bf.Setup(buffer="tris", made_from=0)
    at_25 = bf.run(bf.script(base))
    warm = bf.run(bf.script(replace(base, T=310.15)))
    salty = bf.run(bf.script(replace(base, salt=500.0)))
    ideal = bf.run(bf.script(replace(base, salt=500.0, activity="ideal")))
    # Tris has a large ΔH°: its pKa falls by about 0.3 from 25 to 37 °C.
    assert at_25.pKas[0] - warm.pKas[0] == pytest.approx(0.32, abs=0.03)
    assert not np.allclose(warm.titration, at_25.titration)
    # Salt moves the curves through the activity coefficients, and only through them.
    assert not np.allclose(salty.fractions, at_25.fractions)
    assert salty.pKas == at_25.pKas
    np.testing.assert_allclose(ideal.fractions, ideal.ideal, atol=1e-6)


@pytest.mark.parametrize("activity", list(bf.ACTIVITIES))
def test_each_activity_model_works_out(activity):
    found = bf.run(bf.script(bf.Setup(buffer="citrate", activity=activity, salt=150.0)))
    assert 1 < found.pH < 7


def test_the_charts_say_what_they_show(worked):
    setup = bf.Setup()
    found = worked["phosphate"]
    assert bf.speciation_summary(setup, found).endswith(
        f"As made up, at pH {found.pH:.2f}, the main form is H2PO4-.")
    assert "The pKa values are 2.15, 7.20 and 12.35 at 25 °C" in bf.speciation_summary(setup, found)
    assert bf.titration_summary(setup, found) == (
        f"Adding 12.5 mL of 0.1 M NaOH to 10 mL of the buffer takes its pH from "
        f"{found.titration[0]:.2f} to {found.titration[-1]:.2f}.")
    assert bf.capacity_summary(setup, found).startswith("Phosphate's buffer capacity peaks at")
    rows = bf.speciation_rows(found)
    assert len(rows) == 2 * len(found.pH_values) * 4
    assert {part for _, part, _ in bf.capacity_rows(found, "phosphate")} == {
        "Phosphate", "Water", "Total"}
    assert len(bf.titration_rows(found)) == 51
    # Where free H+ and OH- take up more base than the buffer at every pH, it says so.
    swamped = replace(found, capacity={"phosphate": found.capacity["phosphate"],
                                       "water": found.capacity["phosphate"] + 1.0})
    assert bf.capacity_summary(setup, swamped).endswith("is larger at every pH.")


def test_the_address_names_the_setup():
    assert bf.to_query(bf.Setup()) == {}
    setup = bf.Setup("tris", 0, 20.0, 0.0, 310.15, "sit", "HCl")
    query = bf.to_query(setup)
    assert query == {"buffer": "tris", "from": "TrisH+", "total": "20", "salt": "0",
                     "celsius": "37", "activity": "sit", "titrant": "HCl"}
    assert bf.from_query(query) == setup
    # What an address gets wrong is the default's, and a number stays in its range.
    odd = bf.from_query({"buffer": "lemonade", "from": "H3PO4x", "total": "nan",
                         "salt": "1e9", "celsius": "-40", "activity": "x", "titrant": "KOH"})
    assert odd == bf.Setup(salt=bf.SALT[1], T=bf.CELSIUS[0] + 273.15)
