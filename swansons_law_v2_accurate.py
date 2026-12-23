"""
Accurate Swanson's Law & Wright's Law Model
Based on 2024 empirical data and recent academic research

Wright's Law: Cost declines by a fixed percentage for each doubling of cumulative production
Swanson's Law: Wright's Law applied specifically to solar PV

Data Sources:
- ITRPV 2024 Report (Solar PV: 24.9% learning rate)
- Fraunhofer ISE 2024 (Solar PV: 25.7% learning rate)
- IEA-PVPS Snapshot 2024 (Global capacity: 2,247 GW)
- NREL ATB 2024 (Battery: $115/kWh, ~19% learning rate)
- Multiple academic sources for wind (10-12% onshore, 3-5% offshore)
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc
from math import log10, floor

# Exchange rate
USD_TO_EUR = 0.92


def round_to_n_sig_figs(x, n=4):
    """Round a number to n significant figures"""
    if x == 0:
        return 0
    return round(x, -int(floor(log10(abs(x)))) + (n - 1))

# EMPIRICALLY VALIDATED LEARNING RATES (2024 data)
# Solar PV: ITRPV 2024 found 24.9% (1976-2023), Fraunhofer found 25.7% (44 years)
LEARNING_RATE_PV = 0.251      # 25.1% (average of recent studies)

# Wind: IRENA found 12% for onshore (lower bound), offshore 3-5%
# Using weighted average based on global mix (~75% onshore, 25% offshore)
LEARNING_RATE_WIND = 0.105    # 10.5% weighted average

# Battery: 18.9% for cells (validated), but system-level varies
LEARNING_RATE_BATTERY = 0.189 # 18.9% for lithium-ion cells

# ACTUAL 2024 INITIAL CONDITIONS (from IEA, NREL, industry reports)
INITIAL_YEAR = 2024
INITIAL_CUMULATIVE_PV = 2247      # GW (IEA-PVPS Snapshot 2024)
INITIAL_CUMULATIVE_WIND = 1056    # GW (GWEC 2024 estimate)
INITIAL_CUMULATIVE_BATTERY = 120  # GWh (BNEF 2024 estimate)

# Current costs (2024 data)
INITIAL_COST_PV = 0.133  # USD/Wp (module, IRENA and others via Our World in Data)
INITIAL_COST_WIND_ONSHORE = 1.15  # USD/W (NREL 2024)
INITIAL_COST_WIND_OFFSHORE = 2.90  # USD/W (NREL 2024, recent rebound)
INITIAL_COST_WIND = 0.75 * INITIAL_COST_WIND_ONSHORE + 0.25 * INITIAL_COST_WIND_OFFSHORE
INITIAL_COST_BATTERY = 115  # USD/kWh (2024 average, dropped 20% in 2024)

# Historical data points for validation
# Solar PV historical data (approximate key points from literature)
PV_HISTORICAL_DATA = {
    'years': [1980, 1990, 2000, 2010, 2015, 2020, 2023, 2024],
    'cumulative_gw': [0.005, 0.32, 1.5, 40, 227, 760, 1624, 2247],
    'cost_usd_wp': [25.0, 8.5, 4.0, 1.8, 0.65, 0.38, 0.26, 0.133]
}

# Battery historical data
BATTERY_HISTORICAL_DATA = {
    'years': [2010, 2015, 2020, 2023, 2024],
    'cumulative_gwh': [0.5, 10, 40, 95, 120],
    'cost_usd_kwh': [1100, 380, 137, 139, 115]
}

# Wind historical data (onshore dominant)
WIND_HISTORICAL_DATA = {
    'years': [2000, 2010, 2015, 2020, 2023, 2024],
    'cumulative_gw': [18, 198, 433, 743, 1020, 1056],
    'cost_usd_w': [2.5, 1.95, 1.55, 1.38, 1.42, 1.61]  # Recent increase due to supply chain
}


def wrights_law(initial_cost, cumulative_capacity, initial_cumulative, learning_rate):
    """
    Wright's Law / Experience Curve / Learning Curve

    Cost = C0 * (Q / Q0)^b

    where:
    - C0 = initial cost
    - Q = cumulative capacity
    - Q0 = initial cumulative capacity
    - b = learning index = log2(1 - LR) = log2(Progress_Ratio)
    - LR = learning rate (fraction cost reduction per doubling)
    - Progress_Ratio = 1 - LR (e.g., 0.75 for 25% learning rate)

    For every doubling of cumulative production, cost decreases by LR%.

    Example: If LR=25%, when capacity doubles (Q/Q0=2):
    Cost = C0 * 2^(log2(0.75)) = C0 * 0.75 (25% cost reduction ✓)
    """
    if cumulative_capacity <= 0:
        return initial_cost

    if cumulative_capacity < initial_cumulative:
        # For historical extrapolation backwards
        learning_index = np.log2(1 - learning_rate)  # NEGATIVE exponent
        return initial_cost * (cumulative_capacity / initial_cumulative) ** learning_index

    # Standard forward projection
    learning_index = np.log2(1 - learning_rate)  # NEGATIVE exponent ensures cost DECREASES
    cost = initial_cost * (cumulative_capacity / initial_cumulative) ** learning_index

    return cost


def project_pv_deployment_realistic(years):
    """
    Realistic Solar PV deployment based on:
    - 2024 actual: 555-602 GW added
    - IEA Net Zero: requires ~630 GW/year by 2030
    - Projected plateau around 700-800 GW/year by 2040
    """
    annual_deployment = []
    cumulative_capacity = INITIAL_CUMULATIVE_PV
    cumulative = []

    for i, year in enumerate(years):
        year_offset = year - INITIAL_YEAR

        if year == INITIAL_YEAR:
            annual_dep = 580  # 2024 actual average
        elif year <= 2030:
            # Ramp from 580 to 630 GW/year
            annual_dep = 580 + (630 - 580) * (year - INITIAL_YEAR) / (2030 - INITIAL_YEAR)
        elif year <= 2035:
            # Continue growth to 720 GW/year
            annual_dep = 630 + (720 - 630) * (year - 2030) / (2035 - 2030)
        elif year <= 2040:
            # Reach peak around 800 GW/year
            annual_dep = 720 + (800 - 720) * (year - 2035) / (2040 - 2035)
        elif year <= 2045:
            # Plateau
            annual_dep = 800
        else:
            # Slight decline as transition completes
            annual_dep = 800 * (0.985 ** (year - 2045))

        annual_deployment.append(annual_dep)
        cumulative_capacity += annual_dep
        cumulative.append(cumulative_capacity)

    return annual_deployment, cumulative


def project_wind_deployment_realistic(years):
    """
    Realistic Wind deployment based on:
    - 2024 actual: ~125 GW added
    - IEA Net Zero: requires ~390 GW/year by 2030
    """
    annual_deployment = []
    cumulative_capacity = INITIAL_CUMULATIVE_WIND
    cumulative = []

    for i, year in enumerate(years):
        if year == INITIAL_YEAR:
            annual_dep = 125  # 2024 actual
        elif year <= 2030:
            # Rapid ramp to 390 GW/year
            annual_dep = 125 + (390 - 125) * (year - INITIAL_YEAR) / (2030 - INITIAL_YEAR)
        elif year <= 2035:
            # Continue to 450 GW/year
            annual_dep = 390 + (450 - 390) * (year - 2030) / (2035 - 2030)
        elif year <= 2045:
            # Plateau around 500 GW/year
            annual_dep = 450 + (500 - 450) * (year - 2035) / (2045 - 2035)
        else:
            # Maintain
            annual_dep = 500

        annual_deployment.append(annual_dep)
        cumulative_capacity += annual_dep
        cumulative.append(cumulative_capacity)

    return annual_deployment, cumulative


def project_battery_deployment_realistic(years):
    """
    Battery deployment with exponential growth
    2024 actual: ~40-50 GWh
    Projected to reach ~2000 GWh/year by 2040-2045
    """
    annual_deployment = []
    cumulative_capacity = INITIAL_CUMULATIVE_BATTERY
    cumulative = []

    for i, year in enumerate(years):
        years_since_start = year - INITIAL_YEAR

        # Logistic growth with higher saturation point
        max_annual = 2500  # GWh/year maximum
        growth_rate = 0.20  # Slightly slower than before
        midpoint = 15  # Year when growth inflects

        annual_dep = max_annual / (1 + np.exp(-growth_rate * (years_since_start - midpoint)))

        # Minimum floor (2024 actual was ~45 GWh)
        annual_dep = max(45, annual_dep)

        annual_deployment.append(annual_dep)
        cumulative_capacity += annual_dep
        cumulative.append(cumulative_capacity)

    return annual_deployment, cumulative


def run_model(start_year, end_year, learning_rate_pv, learning_rate_wind, learning_rate_battery):
    """
    Run Wright's Law model for all three technologies
    """
    years = np.arange(start_year, end_year + 1)

    # Project realistic deployment
    pv_annual, pv_cumulative = project_pv_deployment_realistic(years)
    wind_annual, wind_cumulative = project_wind_deployment_realistic(years)
    battery_annual, battery_cumulative = project_battery_deployment_realistic(years)

    # Calculate costs using Wright's Law (in EUR with proper units)
    pv_costs_eur_kwp = [
        wrights_law(INITIAL_COST_PV * 1000 * USD_TO_EUR, cum,
                   INITIAL_CUMULATIVE_PV, learning_rate_pv)
        for cum in pv_cumulative
    ]

    wind_costs_eur_mw = [
        wrights_law(INITIAL_COST_WIND * 1e6 * USD_TO_EUR, cum,
                   INITIAL_CUMULATIVE_WIND, learning_rate_wind)
        for cum in wind_cumulative
    ]

    battery_costs_eur_kwh = [
        wrights_law(INITIAL_COST_BATTERY * USD_TO_EUR, cum,
                   INITIAL_CUMULATIVE_BATTERY, learning_rate_battery)
        for cum in battery_cumulative
    ]

    # Create DataFrame
    df = pd.DataFrame({
        'Year': years,
        'PV_Annual_GW': pv_annual,
        'PV_Cumulative_GW': pv_cumulative,
        'PV_Cost_EUR_per_kWp': pv_costs_eur_kwp,
        'Wind_Annual_GW': wind_annual,
        'Wind_Cumulative_GW': wind_cumulative,
        'Wind_Cost_EUR_per_MW': wind_costs_eur_mw,
        'Battery_Annual_GWh': battery_annual,
        'Battery_Cumulative_GWh': battery_cumulative,
        'Battery_Cost_EUR_per_kWh': battery_costs_eur_kwh
    })

    return df


def create_dashboard():
    """
    Create interactive Plotly Dash dashboard with historical validation
    """
    app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

    app.layout = dbc.Container([
        dbc.Row([
            dbc.Col([
                html.H1("Wright's Law & Swanson's Law: Energy Transition Cost Model",
                       className="text-center mb-3 mt-4"),
                html.P("Based on 2024 empirical data • ITRPV • Fraunhofer ISE • IEA-PVPS • NREL ATB",
                      className="text-center text-muted mb-4", style={'fontSize': '0.9em'})
            ])
        ]),

        dbc.Row([
            dbc.Col([
                dbc.Alert([
                    html.H5("📊 Wright's Law", className="alert-heading"),
                    html.P("For every doubling of cumulative production, costs decline by a fixed learning rate (%)",
                          className="mb-0")
                ], color="info", className="mb-3")
            ])
        ]),

        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("☀️ Solar PV Learning Rate", className="card-title"),
                        html.P(f"Literature: 20-26% • Default: {LEARNING_RATE_PV*100:.1f}%",
                              className="text-muted small"),
                        dcc.Slider(
                            id='pv-learning-rate',
                            min=0.18,
                            max=0.30,
                            step=0.01,
                            value=LEARNING_RATE_PV,
                            marks={i/100: f'{i}%' for i in range(18, 31, 2)},
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ])
                ], className="mb-3")
            ], width=4),

            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("💨 Wind Energy Learning Rate", className="card-title"),
                        html.P(f"Literature: 10-12% • Default: {LEARNING_RATE_WIND*100:.1f}%",
                              className="text-muted small"),
                        dcc.Slider(
                            id='wind-learning-rate',
                            min=0.05,
                            max=0.15,
                            step=0.005,
                            value=LEARNING_RATE_WIND,
                            marks={i/100: f'{i}%' for i in range(5, 16, 2)},
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ])
                ], className="mb-3")
            ], width=4),

            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("🔋 Battery Learning Rate", className="card-title"),
                        html.P(f"Literature: 18-19% • Default: {LEARNING_RATE_BATTERY*100:.1f}%",
                              className="text-muted small"),
                        dcc.Slider(
                            id='battery-learning-rate',
                            min=0.12,
                            max=0.25,
                            step=0.01,
                            value=LEARNING_RATE_BATTERY,
                            marks={i/100: f'{i}%' for i in range(12, 26, 2)},
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ])
                ], className="mb-3")
            ], width=4),
        ]),

        dbc.Row([
            dbc.Col([
                dcc.Graph(id='deployment-graph')
            ], width=12)
        ]),

        dbc.Row([
            dbc.Col([
                dcc.Graph(id='learning-curves-validation')
            ], width=12)
        ]),

        dbc.Row([
            dbc.Col([
                dcc.Graph(id='cost-reduction-graph')
            ], width=12)
        ]),

        dbc.Row([
            dbc.Col([
                html.Div(id='summary-stats', className="mt-4 mb-5")
            ])
        ])

    ], fluid=True)

    @app.callback(
        [Output('deployment-graph', 'figure'),
         Output('learning-curves-validation', 'figure'),
         Output('cost-reduction-graph', 'figure'),
         Output('summary-stats', 'children')],
        [Input('pv-learning-rate', 'value'),
         Input('wind-learning-rate', 'value'),
         Input('battery-learning-rate', 'value')]
    )
    def update_graphs(pv_lr, wind_lr, battery_lr):
        # Run model
        df = run_model(INITIAL_YEAR, 2050, pv_lr, wind_lr, battery_lr)

        # === DEPLOYMENT FIGURE ===
        fig_deployment = make_subplots(
            rows=1, cols=3,
            subplot_titles=('Solar PV Annual Deployment',
                          'Wind Annual Deployment',
                          'Battery Annual Deployment')
        )

        fig_deployment.add_trace(
            go.Scatter(x=df['Year'], y=df['PV_Annual_GW'],
                      fill='tozeroy', name='Solar PV',
                      line=dict(color='#FF8C00', width=2)),
            row=1, col=1
        )

        fig_deployment.add_trace(
            go.Scatter(x=df['Year'], y=df['Wind_Annual_GW'],
                      fill='tozeroy', name='Wind',
                      line=dict(color='#1E90FF', width=2)),
            row=1, col=2
        )

        fig_deployment.add_trace(
            go.Scatter(x=df['Year'], y=df['Battery_Annual_GWh'],
                      fill='tozeroy', name='Battery',
                      line=dict(color='#32CD32', width=2)),
            row=1, col=3
        )

        fig_deployment.update_xaxes(title_text="Year", row=1, col=1)
        fig_deployment.update_xaxes(title_text="Year", row=1, col=2)
        fig_deployment.update_xaxes(title_text="Year", row=1, col=3)

        fig_deployment.update_yaxes(title_text="GW/year", row=1, col=1)
        fig_deployment.update_yaxes(title_text="GW/year", row=1, col=2)
        fig_deployment.update_yaxes(title_text="GWh/year", row=1, col=3)

        fig_deployment.update_layout(height=400, showlegend=False,
                                    title_text="Annual Deployment Projections (IEA Net Zero Aligned)")

        # === LEARNING CURVES WITH HISTORICAL VALIDATION ===
        fig_validation = make_subplots(
            rows=1, cols=3,
            subplot_titles=(f'Solar PV: Swanson\'s Law (LR={pv_lr*100:.1f}%)',
                          f'Wind Energy (LR={wind_lr*100:.1f}%)',
                          f'Battery Storage (LR={battery_lr*100:.1f}%)'),
            specs=[[{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'scatter'}]]
        )

        # Solar PV - Historical data points
        fig_validation.add_trace(
            go.Scatter(x=PV_HISTORICAL_DATA['cumulative_gw'],
                      y=np.array(PV_HISTORICAL_DATA['cost_usd_wp']) * 1000 * USD_TO_EUR,
                      mode='markers',
                      name='Historical Data',
                      marker=dict(size=10, color='red', symbol='diamond'),
                      customdata=np.array(PV_HISTORICAL_DATA['years']).reshape(-1, 1),
                      hovertemplate='<b>Year: %{customdata[0]}</b><br>' +
                                   'Capacity: %{x:.0f} GW<br>' +
                                   'Cost: €%{y:.1f}/kWp<br>' +
                                   '<extra></extra>',
                      showlegend=True),
            row=1, col=1
        )

        # Solar PV - Model projection
        fig_validation.add_trace(
            go.Scatter(x=df['PV_Cumulative_GW'], y=df['PV_Cost_EUR_per_kWp'],
                      mode='lines',
                      name='Wright\'s Law Model',
                      line=dict(color='#FF8C00', width=3),
                      customdata=df[['Year']].values,
                      hovertemplate='<b>Year: %{customdata[0]:.0f}</b><br>' +
                                   'Capacity: %{x:.0f} GW<br>' +
                                   'Cost: €%{y:.1f}/kWp<br>' +
                                   '<extra></extra>',
                      showlegend=True),
            row=1, col=1
        )

        # Wind - Historical data points
        fig_validation.add_trace(
            go.Scatter(x=WIND_HISTORICAL_DATA['cumulative_gw'],
                      y=np.array(WIND_HISTORICAL_DATA['cost_usd_w']) * 1e6 * USD_TO_EUR,
                      mode='markers',
                      name='Historical Data',
                      marker=dict(size=10, color='red', symbol='diamond'),
                      customdata=np.array(WIND_HISTORICAL_DATA['years']).reshape(-1, 1),
                      hovertemplate='<b>Year: %{customdata[0]}</b><br>' +
                                   'Capacity: %{x:.0f} GW<br>' +
                                   'Cost: €%{y:.2f}M/MW<br>' +
                                   '<extra></extra>',
                      showlegend=False),
            row=1, col=2
        )

        fig_validation.add_trace(
            go.Scatter(x=df['Wind_Cumulative_GW'], y=df['Wind_Cost_EUR_per_MW'],
                      mode='lines',
                      name='Model',
                      line=dict(color='#1E90FF', width=3),
                      customdata=df[['Year']].values,
                      hovertemplate='<b>Year: %{customdata[0]:.0f}</b><br>' +
                                   'Capacity: %{x:.0f} GW<br>' +
                                   'Cost: €%{y:.2f}M/MW<br>' +
                                   '<extra></extra>',
                      showlegend=False),
            row=1, col=2
        )

        # Battery - Historical data points
        fig_validation.add_trace(
            go.Scatter(x=BATTERY_HISTORICAL_DATA['cumulative_gwh'],
                      y=np.array(BATTERY_HISTORICAL_DATA['cost_usd_kwh']) * USD_TO_EUR,
                      mode='markers',
                      name='Historical Data',
                      marker=dict(size=10, color='red', symbol='diamond'),
                      customdata=np.array(BATTERY_HISTORICAL_DATA['years']).reshape(-1, 1),
                      hovertemplate='<b>Year: %{customdata[0]}</b><br>' +
                                   'Capacity: %{x:.0f} GWh<br>' +
                                   'Cost: €%{y:.0f}/kWh<br>' +
                                   '<extra></extra>',
                      showlegend=False),
            row=1, col=3
        )

        fig_validation.add_trace(
            go.Scatter(x=df['Battery_Cumulative_GWh'], y=df['Battery_Cost_EUR_per_kWh'],
                      mode='lines',
                      name='Model',
                      line=dict(color='#32CD32', width=3),
                      customdata=df[['Year']].values,
                      hovertemplate='<b>Year: %{customdata[0]:.0f}</b><br>' +
                                   'Capacity: %{x:.0f} GWh<br>' +
                                   'Cost: €%{y:.0f}/kWh<br>' +
                                   '<extra></extra>',
                      showlegend=False),
            row=1, col=3
        )

        fig_validation.update_xaxes(title_text="Cumulative Capacity (GW)", type="log", row=1, col=1)
        fig_validation.update_xaxes(title_text="Cumulative Capacity (GW)", type="log", row=1, col=2)
        fig_validation.update_xaxes(title_text="Cumulative Capacity (GWh)", type="log", row=1, col=3)

        fig_validation.update_yaxes(title_text="EUR/kWp", type="log", row=1, col=1)
        fig_validation.update_yaxes(title_text="EUR/MW", type="log", row=1, col=2)
        fig_validation.update_yaxes(title_text="EUR/kWh", type="log", row=1, col=3)

        fig_validation.update_layout(
            height=500,
            title_text="Wright's Law: Model vs Historical Data (Red = Actual, Line = Projection)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )

        # === COST OVER TIME ===
        fig_cost_time = go.Figure()

        fig_cost_time.add_trace(go.Scatter(
            x=df['Year'], y=df['PV_Cost_EUR_per_kWp'],
            name='Solar PV (EUR/kWp)',
            line=dict(color='#FF8C00', width=3)
        ))

        fig_cost_time.add_trace(go.Scatter(
            x=df['Year'], y=df['Wind_Cost_EUR_per_MW']/1000,
            name='Wind (EUR/kW)',
            line=dict(color='#1E90FF', width=3)
        ))

        fig_cost_time.add_trace(go.Scatter(
            x=df['Year'], y=df['Battery_Cost_EUR_per_kWh'],
            name='Battery (EUR/kWh)',
            line=dict(color='#32CD32', width=3)
        ))

        fig_cost_time.update_layout(
            title="Cost Reduction Over Time",
            xaxis_title="Year",
            yaxis_title="Cost (EUR)",
            height=400,
            hovermode='x unified'
        )

        # === SUMMARY STATISTICS ===
        pv_initial = df['PV_Cost_EUR_per_kWp'].iloc[0]
        pv_final = df['PV_Cost_EUR_per_kWp'].iloc[-1]
        pv_reduction = (1 - pv_final / pv_initial) * 100

        wind_initial = df['Wind_Cost_EUR_per_MW'].iloc[0]
        wind_final = df['Wind_Cost_EUR_per_MW'].iloc[-1]
        wind_reduction = (1 - wind_final / wind_initial) * 100

        battery_initial = df['Battery_Cost_EUR_per_kWh'].iloc[0]
        battery_final = df['Battery_Cost_EUR_per_kWh'].iloc[-1]
        battery_reduction = (1 - battery_final / battery_initial) * 100

        # Calculate doublings
        pv_doublings = np.log2(df['PV_Cumulative_GW'].iloc[-1] / INITIAL_CUMULATIVE_PV)
        wind_doublings = np.log2(df['Wind_Cumulative_GW'].iloc[-1] / INITIAL_CUMULATIVE_WIND)
        battery_doublings = np.log2(df['Battery_Cumulative_GWh'].iloc[-1] / INITIAL_CUMULATIVE_BATTERY)

        summary = dbc.Card([
            dbc.CardBody([
                html.H4("📈 Wright's Law Projections (2024 → 2050)", className="card-title mb-4"),
                dbc.Row([
                    dbc.Col([
                        html.H5("☀️ Solar PV", className="text-warning mb-3"),
                        html.P([
                            html.Strong("Cost: "),
                            f"€{pv_initial:.0f}/kWp → €{pv_final:.0f}/kWp",
                            html.Br(),
                            html.Strong("Reduction: "),
                            html.Span(f"{pv_reduction:.1f}%",
                                    className="text-success fw-bold"),
                            html.Br(),
                            html.Strong("Capacity: "),
                            f"{INITIAL_CUMULATIVE_PV:.0f} GW → {df['PV_Cumulative_GW'].iloc[-1]:.0f} GW",
                            html.Br(),
                            html.Strong("Doublings: "),
                            f"{pv_doublings:.1f}x",
                            html.Br(),
                            html.Small(f"Learning Rate: {pv_lr*100:.1f}% per doubling",
                                     className="text-muted")
                        ])
                    ], width=4),
                    dbc.Col([
                        html.H5("💨 Wind Energy", className="text-primary mb-3"),
                        html.P([
                            html.Strong("Cost: "),
                            f"€{wind_initial/1e6:.2f}M/MW → €{wind_final/1e6:.2f}M/MW",
                            html.Br(),
                            html.Strong("Reduction: "),
                            html.Span(f"{wind_reduction:.1f}%",
                                    className="text-success fw-bold"),
                            html.Br(),
                            html.Strong("Capacity: "),
                            f"{INITIAL_CUMULATIVE_WIND:.0f} GW → {df['Wind_Cumulative_GW'].iloc[-1]:.0f} GW",
                            html.Br(),
                            html.Strong("Doublings: "),
                            f"{wind_doublings:.1f}x",
                            html.Br(),
                            html.Small(f"Learning Rate: {wind_lr*100:.1f}% per doubling",
                                     className="text-muted")
                        ])
                    ], width=4),
                    dbc.Col([
                        html.H5("🔋 Battery Storage", className="text-success mb-3"),
                        html.P([
                            html.Strong("Cost: "),
                            f"€{battery_initial:.0f}/kWh → €{battery_final:.0f}/kWh",
                            html.Br(),
                            html.Strong("Reduction: "),
                            html.Span(f"{battery_reduction:.1f}%",
                                    className="text-success fw-bold"),
                            html.Br(),
                            html.Strong("Capacity: "),
                            f"{INITIAL_CUMULATIVE_BATTERY:.0f} GWh → {df['Battery_Cumulative_GWh'].iloc[-1]:.0f} GWh",
                            html.Br(),
                            html.Strong("Doublings: "),
                            f"{battery_doublings:.1f}x",
                            html.Br(),
                            html.Small(f"Learning Rate: {battery_lr*100:.1f}% per doubling",
                                     className="text-muted")
                        ])
                    ], width=4),
                ]),
                html.Hr(),
                html.P([
                    html.Small([
                        "📚 Data Sources: ITRPV 2024 (PV LR: 24.9%) • Fraunhofer ISE 2024 (PV LR: 25.7%) • ",
                        "IEA-PVPS Snapshot 2024 (2.2 TW cumulative) • NREL ATB 2024 (Batteries: $115/kWh) • ",
                        "IRENA 2024 (Wind LR: 12% onshore)"
                    ], className="text-muted")
                ])
            ])
        ], color="light")

        return fig_deployment, fig_validation, fig_cost_time, summary

    return app


if __name__ == "__main__":
    # Create and run dashboard
    app = create_dashboard()

    print("\n" + "="*90)
    print("WRIGHT'S LAW & SWANSON'S LAW - ACCURATE MODEL WITH 2024 DATA")
    print("="*90)
    print("\n📊 Key Features:")
    print("  ✓ Empirically validated learning rates from 2024 research")
    print("  ✓ Historical data overlay (1980-2024) for model validation")
    print("  ✓ Wright's Law: Cost ∝ (Cumulative Capacity)^(-learning_index)")
    print("  ✓ Real-time interactive adjustments")
    print("\n📈 Learning Rates (Literature-Based):")
    print(f"  • Solar PV: {round_to_n_sig_figs(LEARNING_RATE_PV*100)}% (ITRPV: 24.9%, Fraunhofer: 25.7%)")
    print(f"  • Wind: {round_to_n_sig_figs(LEARNING_RATE_WIND*100)}% (IRENA: 12% onshore, 3-5% offshore)")
    print(f"  • Battery: {round_to_n_sig_figs(LEARNING_RATE_BATTERY*100)}% (Empirical: 18.9% for cells)")
    print("\n🌍 2024 Starting Points:")
    print(f"  • Solar: {INITIAL_CUMULATIVE_PV:,} GW @ €{round_to_n_sig_figs(INITIAL_COST_PV*1000*USD_TO_EUR)}/kWp")
    print(f"  • Wind: {INITIAL_CUMULATIVE_WIND:,} GW @ €{round_to_n_sig_figs(INITIAL_COST_WIND*USD_TO_EUR)}/W")
    print(f"  • Battery: {INITIAL_CUMULATIVE_BATTERY:,} GWh @ €{round_to_n_sig_figs(INITIAL_COST_BATTERY*USD_TO_EUR)}/kWh")
    print("\n🌐 Dashboard: http://127.0.0.1:8050/")
    print("="*90 + "\n")

    app.run(debug=True, port=8050, use_reloader=False)
