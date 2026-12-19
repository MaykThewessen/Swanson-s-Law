import copy

import numpy as np
import pytest

import cost_model as m

YEARS = np.arange(2024, 2051)


def test_learning_part_falls_every_year():
    for tech in m.PARAMS["technologies"].values():
        assert np.all(np.diff(m.project(tech, YEARS)["learning"]) < 0)


def test_one_doubling_cuts_cost_by_learning_rate():
    assert m.wright(200, 100, 0.25) == pytest.approx(0.75)


def test_drift_can_make_total_rise():
    tech = copy.deepcopy(m.PARAMS["technologies"]["wind_offshore"])
    tech["parts"]["other"]["drift"] = 0.06
    total = m.project(tech, YEARS)["total"].to_numpy()
    assert total[-1] > total.min()


def test_nominal_is_real_times_inflation():
    tech = m.PARAMS["technologies"]["pv"]
    real = m.project(tech, YEARS)["total"].to_numpy()
    nominal = m.project(tech, YEARS, inflation=0.02)["total"].to_numpy()
    assert nominal == pytest.approx(real * 1.02 ** (YEARS - 2024))
