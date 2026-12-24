"""World electricity mix to 2100: learning curves, S-curves and system costs.

1. Cost sets the ceiling. Each year a logit on full cost gives the long-run mix.
   Full cost is LCOE (capex, WACC, full-load hours) plus storage, seasonal, grid
   and scarcity costs that rise with share.
2. History sets the pace. Solar and wind grow towards that ceiling on an S-curve,
   d ln(S)/dt = g * (1 - (S/ceiling)**shape), with g and shape fitted to observed
   growth. Hydro, nuclear and biomass turn over slowly, fossil fills the rest.
3. Deployment feeds back into cost through Wright's Law, using the capex parts
   in params.json. Retired plant is replaced, so learning continues after saturation.

Costs are real 2024 USD/MWh, generation is TWh/yr. Inputs: params.json,
mix_params.json, history.csv.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
CAPEX = json.loads((HERE / "params.json").read_text())["technologies"]
CFG = json.loads((HERE / "mix_params.json").read_text())
HIST = pd.read_csv(HERE / "history.csv", index_col="year")
TECHS = list(CFG["technologies"])
VRE = [t for t in TECHS if "capex_from" in CFG["technologies"][t]]
CAPEX_YEAR = 2024
POTENTIAL = np.array([CFG["technologies"][t].get("potential_twh", np.inf) for t in TECHS])[:, None]
CARBON_YEARS = (2025, 2060)


def crf(wacc, life):
    """Capital recovery factor: annual payment per unit of capex."""
    return wacc / (1 - (1 + wacc) ** -life)


def capex(source, ratio, year, lr_scale, floor):
    """Capex as a sum of cost parts, in the unit of params.json. `ratio` is cumulative capacity relative to 2024."""
    total = 0
    for name, part in CAPEX[source]["parts"].items():
        learned = ratio ** np.log2(1 - part["learning_rate"] * lr_scale)
        if name != "other":   # material cost puts a floor under hardware
            learned = np.maximum(learned, floor)
        total = total + part["cost_0"] * learned * (1 + part["drift"]) ** (year - CAPEX_YEAR)
    return total


def shares(year):
    gen = HIST.loc[year, [f"{t}_twh" for t in TECHS]].to_numpy(float)
    return gen / gen.sum()


def system_cost(share, shift, lcos, par):
    """Extra cost per MWh that rises with share: storage, seasonal gap, grid."""
    wind = share[TECHS.index("wind_onshore")] + share[TECHS.index("wind_offshore")]
    extra = np.zeros_like(share)
    extra[TECHS.index("solar")] = shift * lcos + par["solar_seasonal"] * share[TECHS.index("solar")] ** 2
    for t in ("wind_onshore", "wind_offshore"):
        extra[TECHS.index(t)] = par["wind_integration"] * wind**2
    return extra


def full_cost(lcoe, share, demand, lcos, par):
    """LCOE plus resource scarcity plus system cost, at a given mix."""
    scarcity = 1 + (share * demand / POTENTIAL) ** 4
    return lcoe * scarcity + system_cost(share, solar_shift(share), lcos, par)


def solar_shift(share):
    """Fraction of solar output that has to go through storage."""
    st = CFG["storage"]
    return np.clip(st["shift_slope"] * (share[TECHS.index("solar")] - st["free_solar_share"]), 0, st["shift_max"])


def ceiling(lcoe, demand, lcos, par, guess, iterations):
    """Long-run mix at today's costs: a logit on cost, solved with costs that rise with share."""
    s = guess
    for _ in range(iterations):
        weight = full_cost(lcoe, s, demand, lcos, par) ** -par["cost_response"]
        s = 0.8 * s + 0.2 * weight / weight.sum(axis=0)
    return s


def past_builds(tech, start):
    """GW built per year up to `start`. Everything before the first data year is spread over a decade."""
    stock = HIST.loc[:start, f"{tech}_gw"]
    return [stock.iloc[0] / 10] * 10 + stock.diff().iloc[1:].tolist()


def retirement(past, built, life):
    """Capacity retiring now: every earlier build year loses its Weibull share for that age."""
    history = past + built[1:]   # built[0] is the start year, already in past
    age = np.arange(len(history), -1, -1)
    survival = np.exp(-(age / life) ** CFG["weibull_shape"])
    return sum(gw * lost for gw, lost in zip(history, np.diff(survival)))


def simulate(par, start, end, growth, shape, fixed_ceiling=None):
    """Run from the observed state in `start`. par values and growth rows are arrays of n samples."""
    n = len(par["wacc"])
    years = np.arange(start, end + 1)
    share = np.repeat(shares(start)[:, None], n, axis=1)
    observed_demand = HIST.filter(like="_twh").sum(axis=1)
    d0 = observed_demand[start]
    rate = par["demand_growth"] / (1 - d0 / par["demand_sat_twh"])
    gw0 = {t: HIST.loc[start, f"{t}_gw"] for t in VRE}
    stock = {t: np.full(n, gw0[t]) for t in VRE}   # cumulative ever built
    fleet_prev, built, anchor = dict(gw0), {t: [] for t in VRE}, {}
    past = {t: past_builds(t, start) for t in VRE}
    st = CFG["storage"]
    battery = CAPEX[st["capex_from"]]
    liion, grid_gwh, grid_built = np.full(n, float(battery["cumulative_0"])), np.zeros(n), []
    top = np.full_like(share, 1 / len(TECHS))
    out = {k: [] for k in ("share", "gen", "cost", "build", "stock", "demand", "ceiling", "lcoe")}

    for k, year in enumerate(years):
        if year in observed_demand.index:
            demand = np.full(n, observed_demand[year])
        else:
            demand = par["demand_sat_twh"] / (1 + (par["demand_sat_twh"] / d0 - 1) * np.exp(-rate * k))
        gen = share * demand

        # Capacity additions: net growth plus replacement of retired vintages
        for t in VRE:
            i, life = TECHS.index(t), CFG["technologies"][t]["life"]
            fleet = gw0[t] * gen[i] / (shares(start)[i] * d0)
            retired = retirement(past[t], built[t], life)
            built[t].append(np.maximum(fleet - fleet_prev[t] + retired, 0) if k else np.zeros(n))
            stock[t] = stock[t] + built[t][-1]
            fleet_prev[t] = fleet

        # Batteries: grid storage for shifted solar, plus all other Li-ion (mostly EVs)
        need = solar_shift(share) * gen[TECHS.index("solar")] * 1000 / st["cycles"]
        retired = grid_built[k - st["life"]] if k >= st["life"] else 0
        grid_built.append(np.maximum(need - grid_gwh + retired, 0))
        grid_gwh = need
        if year > CAPEX_YEAR:
            sat, g = st["other_liion_sat_gwh"], st["other_liion_growth"]
            liion = liion + grid_built[-1] + sat / (1 + (sat / battery["annual_0"] - 1) * np.exp(-g * (year - CAPEX_YEAR)))
        bess = capex(st["capex_from"], liion / battery["cumulative_0"], year, par["lr_scale"], st["hardware_floor"])
        lcos = bess * 1000 * crf(par["wacc"], st["life"]) / (st["cycles"] * st["efficiency"])

        # Plant-level cost. VRE starts at the observed IRENA LCOE, the model gives the change
        carbon = par["carbon_2060"] * np.interp(year, CARBON_YEARS, (0, 1))
        lcoe = np.empty((len(TECHS), n))
        for i, t in enumerate(TECHS):
            c = CFG["technologies"][t]
            if t in VRE:
                ratio = stock[t] / HIST.loc[CAPEX_YEAR, f"{t}_gw"]
                usd_kw = capex(c["capex_from"], ratio, year, par["lr_scale"], c["hardware_floor"])
                raw = usd_kw * crf(par["wacc"], c["life"]) / c["flh"] * 1000 + c["opex"]
                anchor.setdefault(t, HIST.loc[start, f"{t}_lcoe"] / raw)
                lcoe[i] = raw * anchor[t]
            else:
                lcoe[i] = c["lcoe"] * par.get(f"{t}_scale", 1.0) + (carbon if t == "fossil" else 0)

        if fixed_ceiling is None:
            top = ceiling(lcoe, demand, lcos, par, top, 15 if k else 80)
        else:
            top = fixed_ceiling
        cost = full_cost(lcoe, share, demand, lcos, par)
        for key, v in (("share", share), ("gen", gen), ("cost", cost), ("demand", demand), ("ceiling", top), ("lcoe", lcoe),
                       ("build", np.array([built[t][-1] for t in VRE])), ("stock", np.array([stock[t] for t in VRE]))):
            out[key].append(v)

        # VRE diffuses on an S-curve, other plant turns over slowly, fossil fills the rest
        fossil = TECHS.index("fossil")
        step = np.log(top / np.maximum(share, 1e-9)) / CFG["turnover_years"]
        for t in VRE:
            i = TECHS.index(t)
            step[i] = np.maximum(growth[i] * (1 - (share[i] / top[i]) ** shape), -1 / CFG["technologies"][t]["life"])
        share = share * np.exp(step)
        share[fossil] = 0
        share[fossil] = np.maximum(1 - share.sum(axis=0), 0)
        share = share / share.sum(axis=0)

    return years, {k: np.array(v) for k, v in out.items()}


def calibrate(par, start, end, shape):
    """Diffusion rate per VRE technology that reproduces observed share growth from start to end.

    Uses the ceiling at `end` costs, so no information from after `end` leaks in.
    """
    n = len(par["wacc"])
    top = simulate(par, end, end, np.zeros((len(TECHS), n)), shape)[1]["ceiling"][0]
    growth = np.zeros((len(TECHS), n))
    path = np.log(HIST.loc[start:end, [f"{t}_twh" for t in TECHS]].to_numpy(float))
    path = np.exp(path - np.log(np.exp(path).sum(axis=1, keepdims=True)))
    for t in VRE:
        i = TECHS.index(t)
        room = (1 - (path[:-1, i, None] / top[i]) ** shape).sum(axis=0)
        growth[i] = np.log(path[-1, i] / path[0, i]) / room
    return growth, top


def fit_shape(start, end):
    """Shape of the S-curve (1 = logistic, towards 0 = Gompertz) that best fits observed paths."""
    grid = np.linspace(0.02, 1.5, 75)
    par = scenario("central", len(grid))
    growth, top = calibrate(par, start, end, grid)
    model = simulate(par, start, end, growth, grid, fixed_ceiling=top)[1]["share"]
    error = 0
    for t in VRE:
        i = TECHS.index(t)
        seen = np.array([shares(y)[i] for y in range(start, end + 1)])[:, None]
        error = error + (np.log(model[:, i] / seen) ** 2).sum(axis=0) * seen[-1]
    return grid[np.argmin(error)]


def scenario(name, n=1):
    return {k: np.full(n, float(v)) for k, v in CFG["scenarios"][name].items() if k != "label"}


def project(par):
    shape = fit_shape(*CFG["calibration"]["shape_fit"]) * par["shape_scale"]
    growth = calibrate(par, *CFG["calibration"]["fit"], shape)[0] * par["diffusion_scale"]
    return simulate(par, CFG["start_year"], CFG["end_year"], growth, shape)


def monte_carlo():
    """Central scenario with lognormal spread on every uncertain input."""
    mc = CFG["monte_carlo"]
    rng = np.random.default_rng(mc["seed"])
    par = scenario("central", mc["samples"])
    for k, sigma in mc["relative_sigma"].items():
        par[k] = par[k] * np.exp(rng.normal(0, sigma, mc["samples"]))
    # Demand cannot saturate below today's level; learning cannot exceed plausible rates
    par["demand_sat_twh"] = np.maximum(par["demand_sat_twh"], 1.3 * HIST.filter(like="_twh").sum(axis=1).iloc[-1])
    par["lr_scale"] = np.clip(par["lr_scale"], 0.5, 1.5)
    return project(par)


def backtest():
    """Fit shape and speed on the first window only, then predict the following years."""
    a, b = CFG["calibration"]["backtest_fit"]
    end = CFG["calibration"]["backtest_end"]
    par, shape = scenario("central"), fit_shape(a, b)
    predicted = simulate(par, b, end, calibrate(par, a, b, shape)[0], shape)[1]["share"][-1][:, 0]
    trend = shares(b) * (shares(b) / shares(a)) ** ((end - b) / (b - a))
    return pd.DataFrame({"start": shares(b), "model": predicted, "trend": trend / trend.sum(),
                         "observed": shares(end)}, index=TECHS) * 100


def export():
    result = {"techs": {t: CFG["technologies"][t]["label"] for t in TECHS}, "scenarios": {}, "vre": VRE}
    rows = []
    for name, cfg in CFG["scenarios"].items():
        years, r = project(scenario(name))
        result["years"] = years.tolist()
        result["scenarios"][name] = {
            "label": cfg["label"],
            "gen": {t: r["gen"][:, i, 0].round().tolist() for i, t in enumerate(TECHS)},
            "cost": {t: r["cost"][:, i, 0].round(1).tolist() for i, t in enumerate(TECHS)},
            "lcoe": {t: r["lcoe"][:, TECHS.index(t), 0].round(1).tolist() for t in VRE},
            "build": {t: r["build"][:, i, 0].round().tolist() for i, t in enumerate(VRE)}}
        for i, t in enumerate(TECHS):
            rows.append(pd.DataFrame({"scenario": name, "technology": t, "year": years,
                                      "generation_twh": r["gen"][:, i, 0].round(1),
                                      "share": r["share"][:, i, 0].round(4), "cost_usd_mwh": r["cost"][:, i, 0].round(1)}))
    _, mc = monte_carlo()
    result["mc"] = {t: np.percentile(mc["share"][:, i] * 100, [10, 50, 90], axis=1).round(1).tolist() for i, t in enumerate(TECHS)}
    result["mc_gen"] = {t: np.percentile(mc["gen"][:, i], [10, 50, 90], axis=1).round().tolist() for i, t in enumerate(TECHS)}
    result["mc_demand"] = np.percentile(mc["demand"], [10, 50, 90], axis=1).round().tolist()
    result["backtest"] = backtest().round(5).T.to_dict()
    # Observed years for the charts. Yearly build is net of retirement and starts one year later
    seen = lambda techs, col: {t: HIST[f"{t}_{col}"].tolist() for t in techs}
    result["history"] = {"years": HIST.index.tolist(), "gen": seen(TECHS, "twh"), "gw": seen(VRE, "gw"), "lcoe": seen(VRE, "lcoe"),
                         "build": {t: [None] + HIST[f"{t}_gw"].diff().iloc[1:].round(1).tolist() for t in VRE}}
    (HERE / "mix_results.json").write_text(json.dumps(result, separators=(",", ":")))
    pd.concat(rows).to_csv(HERE / "mix_projection.csv", index=False)
    return result


if __name__ == "__main__":
    res = export()
    print("Backtest, share in %:\n", backtest().round(1))
    for name, s in res["scenarios"].items():
        df = pd.DataFrame(s["gen"], index=res["years"])
        pick = df.loc[[2025, 2035, 2050, 2080, 2100]]
        print(f"\n{name}: share in %, total in TWh\n", (pick.div(pick.sum(axis=1), axis=0) * 100).round(1).assign(total=pick.sum(axis=1)))
