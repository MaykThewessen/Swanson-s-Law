import json

import numpy as np
import pytest

import mix_model as m


@pytest.fixture(scope="module", params=list(m.CFG["scenarios"]))
def run(request):
    return m.project(m.scenario(request.param))


def test_shares_are_a_valid_mix(run):
    share = run[1]["share"]
    assert np.isfinite(share).all() and (share >= 0).all()
    assert share.sum(axis=1) == pytest.approx(1)


def test_starts_at_observed_mix_and_cost(run):
    assert run[1]["share"][0, :, 0] == pytest.approx(m.shares(2025))
    assert run[1]["gen"][0].sum() == pytest.approx(m.HIST.loc[2025].filter(like="_twh").sum())


def test_solar_is_an_s_curve(run):
    """Relative growth keeps slowing, and the share never runs past the highest ceiling."""
    solar = run[1]["share"][:, 0, 0]
    growth = np.diff(np.log(solar))
    assert growth[0] > 3 * growth[25] > 0
    assert solar.max() <= run[1]["ceiling"][:, 0, 0].max() + 1e-6


def test_first_projected_solar_build_is_near_observed():
    """Known bias: the model builds about 13% less solar in 2026 than was observed in 2025."""
    built = m.project(m.scenario("central"))[1]["build"][1, 0, 0]
    observed = m.HIST.solar_gw.diff().loc[2025]
    assert built == pytest.approx(observed, rel=0.25)


def test_calibration_reproduces_observed_growth():
    par, shape = m.scenario("central"), 0.5
    growth, top = m.calibrate(par, 2019, 2025, shape)
    end = m.simulate(par, 2019, 2025, growth, shape, fixed_ceiling=top)[1]["share"][-1, 0, 0]
    assert end == pytest.approx(m.shares(2025)[0], rel=0.1)


def test_backtest_solar_within_a_third():
    b = m.backtest()
    assert b.loc["solar", "model"] == pytest.approx(b.loc["solar", "observed"], rel=0.33)


def test_monte_carlo_is_finite_and_brackets_central():
    share = m.monte_carlo()[1]["share"]
    assert np.isfinite(share).all()
    lo, hi = np.percentile(share[25, 0], [10, 90])
    assert lo < m.project(m.scenario("central"))[1]["share"][25, 0, 0] < hi


def test_published_results_match_the_model():
    saved = json.loads((m.HERE / "mix_results.json").read_text())
    gen = m.project(m.scenario("central"))[1]["gen"][:, 0, 0]
    assert saved["scenarios"]["central"]["gen"]["solar"] == pytest.approx(gen, abs=1)


def test_replacement_has_no_cliffs(run):
    built = run[1]["build"][1:, 0, 0]
    assert np.abs(np.diff(built) / built[:-1]).max() < 0.15


def test_everything_built_retires_once():
    builds = [np.array([100.0])] + [np.array([0.0])] * 100
    retired = sum(m.retirement([], [None] + builds[:k], 30) for k in range(1, 101))
    assert float(retired[0]) == pytest.approx(100, rel=1e-3)


def test_published_history_joins_the_model():
    """Charts glue observed years to the model, so both must agree in the start year."""
    saved = json.loads((m.HERE / "mix_results.json").read_text())
    past = saved["history"]
    assert past["years"] == list(range(2010, saved["years"][0] + 1))
    for name, s in saved["scenarios"].items():
        for t in m.TECHS:
            assert s["gen"][t][0] == pytest.approx(past["gen"][t][-1], abs=1)
        for t in m.VRE:
            assert s["lcoe"][t][0] == pytest.approx(past["lcoe"][t][-1], abs=0.1)
