"""Learning-curve cost model by cost part.

Each technology's unit cost is a sum of parts, each with its own learning rate
and real drift:

    C(t) = sum of  C_i * (x/x0)**b_i * (1 + g_i)**(t - t0),   b_i = log2(1 - LR_i)

- learning part (module, turbine, cell pack): Wright's Law, b = log2(1 - LR)
- electronics part (PV inverter, battery power converter), where split out
- other part (BOS, installation, permits, grid, site): slower learning plus a
  real drift g per year for costs that rise over time (labour, permitting,
  worse sites)

All costs are in real 2024 USD. Pass --nominal to inflate them.
Parameters live in params.json, shared with index.html.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PARAMS = json.loads((Path(__file__).with_name("params.json")).read_text())


def wright(x, x0, learning_rate):
    """Cost multiplier after growing cumulative capacity from x0 to x."""
    return (np.asarray(x) / x0) ** np.log2(1 - learning_rate)


def cumulative(tech, years):
    """Cumulative capacity per year from annual additions growing at a fixed rate."""
    t = np.asarray(years) - PARAMS["base_year"]
    annual = tech["annual_0"] * (1 + tech["annual_growth"]) ** t
    return tech["cumulative_0"] + np.cumsum(np.where(t > 0, annual, 0.0))


def project(tech, years, inflation=0.0):
    years = np.asarray(years)
    x = cumulative(tech, years)
    dt = years - PARAMS["base_year"]
    parts = {}
    for key, p in tech["parts"].items():
        parts[key] = p["cost_0"] * wright(x, tech["cumulative_0"], p["learning_rate"]) * (1 + p["drift"]) ** dt
    deflated = {k: parts.get(k, np.zeros(len(years))) * (1 + inflation) ** dt for k in ("learning", "electronics", "other")}
    return pd.DataFrame({
        "year": years,
        "cumulative": x,
        **deflated,
        "total": sum(deflated.values()),
    })


def run(inflation=0.0):
    years = np.arange(PARAMS["base_year"], PARAMS["end_year"] + 1)
    frames = []
    for name, tech in PARAMS["technologies"].items():
        df = project(tech, years, inflation)
        df.insert(0, "technology", name)
        df.insert(1, "unit", tech["unit"])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nominal", action="store_true", help="inflate to nominal USD")
    ap.add_argument("--inflation", type=float, default=PARAMS["inflation_default"])
    args = ap.parse_args()
    basis = "nominal_usd" if args.nominal else "real_2024_usd"
    df = run(args.inflation if args.nominal else 0.0).round(1)
    out = Path(__file__).with_name(f"cost_projection_{basis}.csv")
    df.to_csv(out, index=False)
    print(df[df.year % 5 == 0].pivot(index="year", columns="technology", values="total").round(0))
    print(f"Saved {out.name}")
