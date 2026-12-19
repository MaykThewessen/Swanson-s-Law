# Swanson's Law

The price of solar PV modules drops about 20 to 25% for every doubling of cumulative installed capacity. Richard Swanson described this for solar; it is a specific case of Wright's Law (learning curves), which also holds for batteries and wind.

**Live page:** https://maykthewessen.github.io/Swanson-s-Law/

![Price of solar panels as a function of cumulative installed capacity](1975_–_Price_of_solar_panels_as_a_function_of_cumulative_installed_capacity.svg)

## Wright's Law

$$C(x) = C_0 \left(\frac{x}{x_0}\right)^{b}, \qquad b = \log_2(1 - LR)$$

`C` is unit cost, `x` cumulative installed capacity, `LR` the learning rate (cost drop per doubling). The classic Swanson curve above is the **module** price only.

## Two-part cost model

Hardware (modules, turbines, cell packs) learns fast. Installation, permits, grid connection and site costs learn slowly and can rise in real terms: labour gets dearer, permitting takes longer, and the best sites go first. Offshore wind capex rose 2022-24 for these reasons. `cost_model.py` therefore splits each technology:

$$C(t) = L_0 \left(\frac{x}{x_0}\right)^{b_L} + N_0 \left(\frac{x}{x_0}\right)^{b_N} (1+g)^{t-2024}$$

with `g` a real drift per year on the non-learning part. With a positive drift the total cost can bottom out and rise again.

**All costs are in real 2024 USD.** Use `--nominal` for nominal USD (default inflation 2%/yr).

| Technology | Part | 2024 cost (real 2024 USD) | Learning rate | Real drift |
|---|---|---|---|---|
| Solar PV (utility scale) | Module | 0.227 USD/Wp | 25% | +0.0%/yr |
| Solar PV (utility scale) | BOS + installation | 0.65 USD/Wp | 12% | +0.0%/yr |
| Wind onshore | Turbine | 0.75 USD/W | 10% | +0.0%/yr |
| Wind onshore | Permits, civil, grid, site | 0.4 USD/W | 0% | +1.0%/yr |
| Wind offshore | Turbine + foundation | 1.6 USD/W | 8% | +0.0%/yr |
| Wind offshore | Installation, grid, site, financing | 1.3 USD/W | 0% | +1.5%/yr |
| Battery storage (4h, utility scale) | Li-ion pack | 115 USD/kWh | 19% | +0.0%/yr |
| Battery storage (4h, utility scale) | PCS, EPC, grid, site | 120 USD/kWh | 8% | +0.0%/yr |

Sources and assumptions per technology are in [`params.json`](params.json), which the web page reads too. Wind drift values are assumptions, not measurements.

```bash
python cost_model.py             # -> cost_projection_real_2024_usd.csv
python cost_model.py --nominal   # -> cost_projection_nominal_usd.csv
pytest test_cost_model.py
```

## Batteries follow the same curve

![BNEF: battery learning curve matches PV](BNEF-Battery-Energy-Storage-Learning-Curve-is-the-Same-as-PV-Learning-Curve.png)

![Battery experience curve](battery+experience+curve+-+cost+of+battery+capacity+-+cost+of+battery+installation+from+net+zero+blog+by+Mathew+Hampshire-Waugh.webp)

![How cheap can lithium-ion batteries get](How-Cheap-Can-Lithium-Ion-Batteries-Get-Energy-Storage.jpg)

## Code

| File | What it does |
|---|---|
| `cost_model.py` | Two-part model (learning + non-learning with drift), reads `params.json` |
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
