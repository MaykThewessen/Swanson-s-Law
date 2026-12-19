# Swanson's Law

The price of solar PV modules drops about 20 to 25% for every doubling of cumulative installed capacity. Richard Swanson described this for solar; it is a specific case of Wright's Law (learning curves), which also holds for batteries and wind.

**Live page:** https://maykthewessen.github.io/Swanson-s-Law/

![Price of solar panels as a function of cumulative installed capacity](1975_–_Price_of_solar_panels_as_a_function_of_cumulative_installed_capacity.svg)

## Wright's Law

$$C(x) = C_0 \left(\frac{x}{x_0}\right)^{b}, \qquad b = \log_2(1 - LR)$$

`C` is unit cost, `x` cumulative installed capacity, `LR` the learning rate (cost drop per doubling).

| Technology | Learning rate | 2024 cost | 2024 cumulative |
|---|---|---|---|
| Solar PV | 25.1% | 0.227 USD/Wp | 2247 GW |
| Wind (75% onshore, 25% offshore) | 10.5% | 1.59 USD/W | 1056 GW |
| Li-ion batteries | 18.9% | 115 USD/kWh | 120 GWh |

Sources: ITRPV 2024, Fraunhofer ISE 2024, IEA-PVPS Snapshot 2024, NREL ATB 2024.

## Batteries follow the same curve

![BNEF: battery learning curve matches PV](BNEF-Battery-Energy-Storage-Learning-Curve-is-the-Same-as-PV-Learning-Curve.png)

![Battery experience curve](battery+experience+curve+-+cost+of+battery+capacity+-+cost+of+battery+installation+from+net+zero+blog+by+Mathew+Hampshire-Waugh.webp)

![How cheap can lithium-ion batteries get](How-Cheap-Can-Lithium-Ion-Batteries-Get-Energy-Storage.jpg)

## Code

| File | What it does |
|---|---|
| `swansons_law_model.py` | Basic Wright's Law projection for PV, wind and batteries |
| `swansons_law_v2_accurate.py` | Calibrated on 2024 data, S-curve deployment |
| `swansons_law_v3_enhanced.py` | Dash app: scenarios, sliders, CSV and plot export |
| `swansons_law_interactive.py` | Interactive Plotly/Dash version |
| `test_wrights_law.py` | Checks that cost falls as cumulative capacity grows |
| `swansons_law_results.csv` | Model output per year |

```bash
pip install numpy pandas plotly dash dash-bootstrap-components
python swansons_law_v3_enhanced.py
```

## Further reading

- [Why did renewables become so cheap so fast? (Our World in Data)](https://ourworldindata.org/cheap-renewables-growth)
- `1-s2.0-S2666792425000460-main.pdf`: journal article on learning rates (2025)
- [Swanson's law (Wikipedia)](https://en.wikipedia.org/wiki/Swanson%27s_law)
