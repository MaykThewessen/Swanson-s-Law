# Swanson's Law

The price of solar PV modules drops about 20 to 25% for every doubling of cumulative installed capacity. Richard Swanson described this for solar; it is a specific case of Wright's Law (learning curves), which also holds for batteries and wind.

**Live page:** https://maykthewessen.github.io/Swanson-s-Law/

![Price of solar panels as a function of cumulative installed capacity](1975_–_Price_of_solar_panels_as_a_function_of_cumulative_installed_capacity.svg)

## Wright's Law

$$C(x) = C_0 \left(\frac{x}{x_0}\right)^{b}, \qquad b = \log_2(1 - LR)$$

`C` is unit cost, `x` cumulative installed capacity, `LR` the learning rate (cost drop per doubling). The classic Swanson curve above is the **module** price only.

## Cost by part

Hardware (modules, inverters, turbines, cell packs) learns fast. Installation, permits, grid connection and site costs learn slowly and can rise in real terms: labour gets dearer, permitting takes longer, and the best sites go first. Offshore wind capex rose 2022-24 for these reasons. `cost_model.py` therefore splits each technology:

$$C(t) = \sum_i C_i \left(\frac{x}{x_0}\right)^{b_i} (1+g_i)^{t-2024}$$

with `g` a real drift per year. With a positive drift the total cost can bottom out and rise again.

**All costs are in real 2024 USD**, per kWp for solar, per kW for wind and per kWh for batteries. The older `swansons_law_*` scripts still use USD per W. Use `--nominal` for nominal USD (default inflation 2%/yr).

| Technology | Part | 2024 cost (real 2024 USD) | Learning rate | Real drift |
|---|---|---|---|---|
| Solar PV (utility scale) | Module | 133 USD/kWp | 25% | 0%/yr |
| Solar PV (utility scale) | Inverter | 45 USD/kWp | 18.9% | 0%/yr |
| Solar PV (utility scale) | Other BOS + installation | 455 USD/kWp | 12% | 0%/yr |
| Wind onshore | Turbine | 750 USD/kW | 10% | 0%/yr |
| Wind onshore | Permits, civil, grid, site | 400 USD/kW | 0% | +1.0%/yr |
| Wind offshore | Turbine + foundation | 1600 USD/kW | 8% | 0%/yr |
| Wind offshore | Installation, grid, site, financing | 1300 USD/kW | 0% | +1.5%/yr |
| Battery storage (4h, utility scale) | Li-ion pack | 115 USD/kWh | 19% | 0%/yr |
| Battery storage (4h, utility scale) | Power converter (PCS) | 15 USD/kWh | 18.9% | 0%/yr |
| Battery storage (4h, utility scale) | EPC, grid, site | 105 USD/kWh | 8% | 0%/yr |

Sources and assumptions per technology are in [`params.json`](params.json), which the web page reads too. Wind drift values are assumptions, not measurements. The inverter learning rate of 18.9% comes from [Fraunhofer ISE for Agora Energiewende (2015)](https://www.agora-energiewende.org/fileadmin/Projekte/2014/Kosten-Photovoltaik-2050/AgoraEnergiewende_Current_and_Future_Cost_of_PV_Feb2015_web.pdf), the inverter and PCS prices are estimates.

```bash
python cost_model.py             # -> cost_projection_real_2024_usd.csv
python cost_model.py --nominal   # -> cost_projection_nominal_usd.csv
pytest test_cost_model.py
```

## World electricity mix to 2100

`mix_model.py` turns the cost curves into an electricity mix. It covers electricity, not total energy.

1. **Cost sets the ceiling.** LCOE (capex, WACC, full-load hours) plus storage, seasonal, grid and scarcity costs that rise with share.
2. **History sets the pace.** Solar and wind grow towards that ceiling on an S-curve fitted to observed growth. Hydro, nuclear and biomass turn over slowly, fossil fills the rest.
3. **Deployment feeds back into cost** through Wright's Law. Retired plant is replaced, so learning continues after saturation, only slower.

| | 2025 | 2035 | 2050 | 2080 | 2100 |
|---|---|---|---|---|---|
| Solar | 9% | 22% (18 to 26) | 34% (28 to 38) | 42% (34 to 48) | 45% (36 to 51) |
| Wind onshore | 8% | 14% (12 to 16) | 24% (19 to 28) | 29% (25 to 32) | 27% (23 to 30) |
| Wind offshore | 1% | 2% (1 to 3) | 3% (2 to 5) | 4% (2 to 7) | 3% (1 to 6) |
| Hydro | 14% | 14% (14 to 14) | 13% (13 to 14) | 11% (10 to 12) | 9% (8 to 10) |
| Nuclear | 9% | 8% (6 to 10) | 7% (4 to 11) | 8% (4 to 14) | 9% (4 to 17) |
| Bio, geothermal | 3% | 3% (3 to 3) | 4% (3 to 4) | 4% (3 to 4) | 4% (3 to 4) |
| Fossil | 57% | 37% (31 to 42) | 15% (9 to 23) | 2% (0 to 8) | 3% (0 to 8) |
| **Total TWh** | 31773 | 42229 | 60584 | 96425 | 112321 |

Central scenario. In brackets the 10th to 90th percentile of 1000 Monte Carlo runs. The range covers input uncertainty, not model structure, so the true range is wider.

**Backtest:** fitted on 2012 to 2019, the model gives 6.3% solar in 2025. Observed was 8.7%, extending the past trend gives 10.9%. Averaged over all sources the model is no better than the trend (1.1 against 1.0 percentage points). Its value is in the long run, where a trend cannot saturate. It leans low on solar: it builds 439 GW in 2026, while 511 GW was added in 2025.

Observed data is in `history.csv` (Ember, Energy Institute and IRENA via [Our World in Data](https://github.com/owid/energy-data), CC BY). The offshore share of wind is approximate. Demand, carbon cost, integration costs and resource limits are assumptions, listed in [`mix_params.json`](mix_params.json).

```bash
python mix_model.py              # -> mix_projection.csv, mix_results.json
pytest test_mix_model.py
```

## Batteries follow the same curve

![BNEF: battery learning curve matches PV](BNEF-Battery-Energy-Storage-Learning-Curve-is-the-Same-as-PV-Learning-Curve.png)

![Battery experience curve](battery+experience+curve+-+cost+of+battery+capacity+-+cost+of+battery+installation+from+net+zero+blog+by+Mathew+Hampshire-Waugh.webp)

![How cheap can lithium-ion batteries get](How-Cheap-Can-Lithium-Ion-Batteries-Get-Energy-Storage.jpg)

## Code

| File | What it does |
|---|---|
| `mix_model.py` | World electricity mix to 2100 with S-curves, scenarios and Monte Carlo |
| `cost_model.py` | Cost by part (hardware, power electronics, installation) with drift, reads `params.json` |
| `swansons_law_model.py` | Basic Wright's Law projection for PV, wind and batteries |
| `swansons_law_v2_accurate.py` | Calibrated on 2024 data, S-curve deployment |
| `swansons_law_v3_enhanced.py` | Dash app: scenarios, sliders, CSV and plot export |
| `swansons_law_interactive.py` | Interactive Plotly/Dash version |
| `test_wrights_law.py` | Checks that cost falls as cumulative capacity grows |
| `swansons_law_results.csv` | Output of `swansons_law_model.py` (single-part, real USD) |
| `cost_projection_*.csv` | Output of `cost_model.py` |

```bash
pip install numpy pandas pytest plotly dash dash-bootstrap-components
python swansons_law_v3_enhanced.py
```

## Further reading

- [Why did renewables become so cheap so fast? (Our World in Data)](https://ourworldindata.org/cheap-renewables-growth)
- `1-s2.0-S2666792425000460-main.pdf`: journal article on learning rates (2025)
- [Swanson's law (Wikipedia)](https://en.wikipedia.org/wiki/Swanson%27s_law)
