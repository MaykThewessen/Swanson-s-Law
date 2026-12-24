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
| Solar PV (utility scale) | Other BOS + installation | 513 USD/kWp | 12% | 0%/yr |
| Wind onshore | Turbine | 679 USD/kW | 10% | 0%/yr |
| Wind onshore | Permits, civil, grid, site | 362 USD/kW | 0% | +1.0%/yr |
| Wind offshore | Turbine + foundation | 1.573 USD/kW | 8% | 0%/yr |
| Wind offshore | Installation, grid, site, financing | 1.279 USD/kW | 0% | +1.5%/yr |
| Battery storage (4h, utility scale) | Li-ion pack | 115 USD/kWh | 19% | 0%/yr |
| Battery storage (4h, utility scale) | Power converter (PCS) | 15 USD/kWh | 18.9% | 0%/yr |
| Battery storage (4h, utility scale) | EPC, grid, site | 62 USD/kWh | 8% | 0%/yr |

Observed prices are in `cost_history.csv` (real 2024 USD): solar module price per year since 1975 and Li-ion cell price since 1991 (via Our World in Data), total installed cost for 2010 and 2024 ([IRENA](https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2025/Jul/IRENA_TEC_RPGC_in_2024_Summary_2025.pdf)).

The parts add up to the IRENA world average total for 2024: 691 USD/kWp for solar, 1.041 and 2.852 USD/kW for wind onshore and offshore, 192 USD/kWh for batteries.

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

| TWh per year | 2010 | 2025 | 2035 | 2050 | 2080 | 2100 |
|---|---|---|---|---|---|---|
| Solar | 32 | 2.779 | 9.535 (7.797 to 11.303) | 21.175 (16.352 to 25.168) | 41.945 (29.257 to 52.304) | 52.034 (34.714 to 67.120) |
| Wind onshore | 338 | 2.469 | 5.879 (5.075 to 6.847) | 14.143 (11.088 to 17.051) | 28.023 (22.014 to 31.144) | 30.390 (24.169 to 33.742) |
| Wind offshore | 8 | 244 | 838 (576 to 1.071) | 2.008 (954 to 3.081) | 3.827 (1.292 to 6.714) | 3.556 (937 to 6.980) |
| Hydro | 3.428 | 4.435 | 5.966 (5.647 to 6.299) | 8.072 (7.230 to 8.851) | 10.180 (8.600 to 11.368) | 10.130 (8.423 to 11.337) |
| Nuclear | 2.726 | 2.812 | 3.284 (2.512 to 4.078) | 4.250 (2.446 to 6.523) | 7.344 (3.282 to 13.368) | 9.895 (3.935 to 18.783) |
| Bio, geothermal | 387 | 800 | 1.283 (1.177 to 1.366) | 2.148 (1.836 to 2.400) | 3.569 (2.840 to 4.092) | 3.942 (3.087 to 4.523) |
| Fossil | 14.344 | 18.234 | 15.443 (12.968 to 17.951) | 8.787 (5.099 to 13.493) | 1.539 (0 to 6.964) | 2.376 (28 to 8.468) |
| **Total** | 21.264 | 31.772 | 42.228 | 60.584 | 96.425 | 112.321 |

Central scenario, 2010 and 2025 observed. A dot separates thousands. In brackets the 10th to 90th percentile of 1.000 Monte Carlo runs. The range covers input uncertainty, not model structure, so the true range is wider.

**Backtest:** fitted on 2012 to 2019, the model gives 6.4% solar in 2025. Observed was 8.7%, extending the past trend gives 10.9%. Averaged over all sources the model is no better than the trend (1.1 against 1.0 percentage points). Its value is in the long run, where a trend cannot saturate. It leans low on solar: it builds 443 GW in 2026, while 511 GW was added in 2025.

Observed data from 2010 is in `history.csv` (Ember, Energy Institute and IRENA via [Our World in Data](https://github.com/owid/energy-data), CC BY). The offshore share of wind is approximate. Demand, carbon cost, integration costs and resource limits are assumptions, listed in [`mix_params.json`](mix_params.json).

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
