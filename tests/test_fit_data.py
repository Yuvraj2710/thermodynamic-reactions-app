"""The fit to data page's content, without Streamlit: reading measurements from CSV,
the sample data, and the script that fits the constants to them."""

import ast
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("reactions")

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import fit_data as fd


@pytest.fixture(scope="module")
def sample():
    return fd.sample()


@pytest.fixture(scope="module")
def fitted(sample):
    return fd.fit(fd.script(fd.Setup(), sample))


def test_the_sample_is_two_runs_made_by_the_model(sample):
    assert sample.temperatures == list(fd.SAMPLE_CELSIUS)
    assert len(sample.t) == 2 * len(fd.SAMPLE_TIMES)
    # A falls towards the equilibrium of K: 100 / (1 + K) at 25 °C, nearer it when warm.
    at_25 = [c for c, T in zip(sample.c, sample.celsius) if T == 25.0]
    assert at_25[0] == pytest.approx(100.0, abs=3 * fd.NOISE)
    assert at_25[-1] == pytest.approx(100.0 / 5.0, abs=3 * fd.NOISE)
    assert fd.sample() == sample


def test_the_fit_recovers_the_true_values_within_their_uncertainties(sample, fitted):
    assert fitted.names == list(fd.PARAMETERS)
    for name, p in fd.PARAMETERS.items():
        assert abs(fitted.values[name] - p.true) < 2 * fitted.errors[name], name
    # The residuals scatter as the noise added.
    assert np.std(fitted.residuals) == pytest.approx(fd.NOISE, rel=0.4)
    for name in fd.PARAMETERS:
        assert f"{name} = " in fitted.printed
    rows = fd.results_table(fd.Setup(), fitted, sample_data=True)
    assert all(row["Off by (standard errors)"] < 2 for row in rows)
    assert "True" not in fd.results_table(fd.Setup(), fitted, sample_data=False)[0]


def test_a_value_not_fitted_is_held(sample):
    setup = replace(fd.Setup(), fitted=("log10_kf",),
                    values={"log10_kf": -0.5, "log10_K": math.log10(4.0), "Ea": 50.0})
    code = fd.script(setup, sample)
    assert 'initial={"log10_kf": -0.5}' in code
    assert "Held at their values: K, Ea." in code
    found = fd.fit(code)
    assert found.names == ["log10_kf"]
    assert abs(found.values["log10_kf"]) < 2 * found.errors["log10_kf"]


def test_the_script_takes_bounds_and_the_uncertainty(sample):
    setup = replace(fd.Setup(), bounds={"Ea": (0.0, 45.0)}, sigma=1.0)
    code = fd.script(setup, sample)
    ast.parse(code)
    assert 'bounds={"Ea": (0, 45)}' in code and "sigma=1" in code
    found = fd.fit(code)
    assert found.values["Ea"] == pytest.approx(45.0, abs=1e-6)


def test_the_script_holds_the_measurements(sample):
    code = fd.script(fd.Setup(), sample)
    namespace = {}
    head = code[:code.index("result = rx.fit")]
    exec(head, namespace)
    np.testing.assert_array_equal(namespace["t"], sample.t)
    np.testing.assert_array_equal(namespace["c"], sample.c)
    np.testing.assert_allclose(namespace["T"], np.array(sample.celsius) + 273.15)


def test_the_fitted_curves_and_what_the_charts_say(sample, fitted):
    rows = fd.curve_rows(sample, fitted)
    assert {run for _, run, _ in rows} == {"25 °C", "45 °C"}
    assert rows[0][2] == pytest.approx(100.0)
    assert fd.fit_summary(sample, fitted, "A").startswith(
        "The measured concentration of A against time at 25 and 45 °C")
    assert "mmol/L" in fd.residual_summary(fitted)
    assert fd.value_text("log10_K", 0.6, 0.01).startswith("0.6 ± 0.01 (so K = 3.981")
    assert fd.value_text("Ea", 50.0, math.inf) == "50, not fixed by the data"


def test_a_csv_reads_back(sample):
    assert fd.read_csv(fd.write_csv(sample)) == sample
    # Words name the columns too, a unit after them is left aside, and without T every
    # measurement is at 25 °C.
    data = fd.read_csv("﻿Time (s), Concentration / mmol/L\n0, 10\n60, 8.5\n\n")
    assert data == fd.Data((0.0, 60.0), (10.0, 8.5), (25.0, 25.0))


@pytest.mark.parametrize("text, message", [
    ("", "The file is empty."),
    ("a,b\n1,2", "It has no column t."),
    ("t\n1", "It has no column c."),
    ("t,c\n", "The file has no measurements under its header."),
    ("t,c\n1,abc", 'Row 2 has "abc" for c, which is not a number.'),
    ("t,c\n1,", "Row 2 has nothing for c, which is not a number."),
    ("t,c\n1,inf", "Row 2 has inf for c, which is not a finite number."),
    ("t,c\n-1,3", "Row 2 has a negative time, -1 s."),
    ("t,c\n1,-3", "Row 2 has a negative concentration, -3 mmol/L."),
    ("t,c,T\n1,2,200", "Row 2 has a temperature of 200 °C; the page takes 0 to 100 °C."),
    ("t,c\n0,5", "The run at 25 °C has no measurement after t = 0."),
    ("t,c,T\n" + "".join(f"1,1,{T}\n" for T in range(6)), "runs at 6 temperatures"),
    ("t,c\n" + "1,1\n" * (fd.MOST_ROWS + 1), f"the page takes up to {fd.MOST_ROWS}"),
])
def test_a_malformed_csv_says_what_is_wrong(text, message):
    with pytest.raises(fd.DataError) as raised:
        fd.read_csv(text)
    assert message in str(raised.value)
