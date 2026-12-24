import copy

import numpy as np
import pandas as pd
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


def test_parts_add_up_to_total():
    for tech in m.PARAMS["technologies"].values():
        df = m.project(tech, YEARS)
        assert df[["learning", "electronics", "other"]].sum(axis=1).to_numpy() == pytest.approx(df["total"].to_numpy())
        assert df["total"].iloc[0] == pytest.approx(sum(p["cost_0"] for p in tech["parts"].values()))


def test_inverter_learns_faster_than_other_bos():
    df = m.project(m.PARAMS["technologies"]["pv"], YEARS)
    left = df.iloc[-1] / df.iloc[0]
    assert left["learning"] < left["electronics"] < left["other"]


def test_total_starts_at_the_observed_2024_cost():
    seen = pd.read_csv(m.Path(m.__file__).with_name("cost_history.csv"), index_col="year").loc[m.PARAMS["base_year"]]
    for name, tech in m.PARAMS["technologies"].items():
        assert sum(p["cost_0"] for p in tech["parts"].values()) == pytest.approx(seen[f"{name}_total"])
