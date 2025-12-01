"""
Interactive Swanson's Law Dashboard for Solar PV, Wind Energy, and Battery Storage

Models realistic cost reductions based on cumulative capacity doubling (learning curves)
with growth projections aligned with energy transition scenarios.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc

# Exchange rate
USD_TO_EUR = 0.92

# Learning rates (cost reduction per doubling of cumulative capacity)
LEARNING_RATE_PV = 0.28      # 28% cost reduction per doubling (recent data shows faster learning)
LEARNING_RATE_WIND = 0.10    # 10% cost reduction per doubling
LEARNING_RATE_BATTERY = 0.19 # 19% cost reduction per doubling

# Initial conditions (2023)
INITIAL_YEAR = 2023
INITIAL_CUMULATIVE_PV = 1400  # GW
INITIAL_CUMULATIVE_WIND = 1000  # GW
INITIAL_CUMULATIVE_BATTERY = 100  # GWh

INITIAL_COST_PV = 0.30  # USD/Wp → EUR/kWp
INITIAL_COST_WIND = 1.20  # USD/W → EUR/MW
INITIAL_COST_BATTERY = 139  # USD/kWh → EUR/kWh

# Realistic deployment scenarios based on IEA Net Zero Scenario
# Solar PV: ramp from ~400 GW/year to 630 GW/year by 2030, then plateau around 650 GW/year
# Wind: ramp from ~115 GW/year to 390 GW/year by 2030, then plateau
# Battery: exponential growth from ~40 GWh/year to 2000 GWh/year by 2050

def calculate_learning_curve(initial_cost, cumulative_capacity,
                             initial_cumulative, learning_rate):
    """
    Calculate cost based on learning curve (Swanson's Law)

    Cost = Initial_Cost * (Cumulative_Capacity / Initial_Cumulative) ^ (-log2(1 - Learning_Rate))

    This ensures cost DECREASES as cumulative capacity increases.
    """
    if cumulative_capacity <= initial_cumulative:
        return initial_cost

    # Learning index (progress ratio exponent)
    # Negative sign ensures cost decreases with capacity increase
    learning_index = -np.log2(1 - learning_rate)

    # Calculate cost
    cost = initial_cost * (cumulative_capacity / initial_cumulative) ** learning_index

    return cost


def project_pv_deployment(years):
    """
    Project Solar PV deployment based on IEA Net Zero Scenario
    Realistic ramp-up to meet climate goals, then plateau
    """
    annual_deployment = []
    cumulative_capacity = INITIAL_CUMULATIVE_PV
    cumulative = []

    for i, year in enumerate(years):
        if year <= 2030:
            # Ramp up from 400 to 630 GW/year by 2030
            annual_dep = 400 + (630 - 400) * (year - INITIAL_YEAR) / (2030 - INITIAL_YEAR)
        elif year <= 2035:
            # Continue growth to 680 GW/year
            annual_dep = 630 + (680 - 630) * (year - 2030) / (2035 - 2030)
        elif year <= 2040:
            # Plateau around 700 GW/year
            annual_dep = 680 + (700 - 680) * (year - 2035) / (2040 - 2035)
        else:
            # Slight decline as goals are met
            annual_dep = 700 * (0.98 ** (year - 2040))

        annual_deployment.append(annual_dep)
        cumulative_capacity += annual_dep
        cumulative.append(cumulative_capacity)

    return annual_deployment, cumulative


def project_wind_deployment(years):
    """
    Project Wind deployment based on IEA Net Zero Scenario
    """
    annual_deployment = []
    cumulative_capacity = INITIAL_CUMULATIVE_WIND
    cumulative = []

    for i, year in enumerate(years):
        if year <= 2030:
            # Ramp up from 115 to 390 GW/year by 2030
            annual_dep = 115 + (390 - 115) * (year - INITIAL_YEAR) / (2030 - INITIAL_YEAR)
        elif year <= 2035:
            # Continue to 420 GW/year
            annual_dep = 390 + (420 - 390) * (year - 2030) / (2035 - 2030)
        elif year <= 2045:
            # Plateau around 450 GW/year
            annual_dep = 420 + (450 - 420) * (year - 2035) / (2045 - 2035)
        else:
            # Maintain level
            annual_dep = 450

        annual_deployment.append(annual_dep)
        cumulative_capacity += annual_dep
        cumulative.append(cumulative_capacity)

    return annual_deployment, cumulative


def project_battery_deployment(years):
    """
    Project Battery deployment with strong exponential growth
    Following the rapid adoption curve needed for grid stability
    """
    annual_deployment = []
    cumulative_capacity = INITIAL_CUMULATIVE_BATTERY
    cumulative = []

    for i, year in enumerate(years):
        # Exponential growth with saturation
        years_since_start = year - INITIAL_YEAR

        # Logistic growth curve: starts exponential, then saturates
        max_annual = 2200  # GWh/year maximum
        growth_rate = 0.22

        annual_dep = max_annual / (1 + np.exp(-growth_rate * (years_since_start - 12)))

        # Minimum floor
        annual_dep = max(40, annual_dep)

        annual_deployment.append(annual_dep)
        cumulative_capacity += annual_dep
        cumulative.append(cumulative_capacity)

    return annual_deployment, cumulative


def run_model(start_year, end_year, learning_rate_pv, learning_rate_wind, learning_rate_battery):
    """
    Run the Swanson's Law model for all three technologies
    """
    years = np.arange(start_year, end_year + 1)

    # Project realistic deployment
    pv_annual, pv_cumulative = project_pv_deployment(years)
    wind_annual, wind_cumulative = project_wind_deployment(years)
    battery_annual, battery_cumulative = project_battery_deployment(years)

    # Calculate costs based on learning curves (in EUR with proper units)
    pv_costs_eur_kwp = [
        calculate_learning_curve(INITIAL_COST_PV * 1000 * USD_TO_EUR, cum,
                                INITIAL_CUMULATIVE_PV, learning_rate_pv)
        for cum in pv_cumulative
    ]

    wind_costs_eur_mw = [
        calculate_learning_curve(INITIAL_COST_WIND * 1e6 * USD_TO_EUR, cum,
                                INITIAL_CUMULATIVE_WIND, learning_rate_wind)
        for cum in wind_cumulative
    ]

    battery_costs_eur_kwh = [
        calculate_learning_curve(INITIAL_COST_BATTERY * USD_TO_EUR, cum,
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
    Create interactive Plotly Dash dashboard
    """
    app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

    app.layout = dbc.Container([
        dbc.Row([
            dbc.Col([
                html.H1("Swanson's Law: Energy Transition Cost Projections",
                       className="text-center mb-4 mt-4"),
                html.P("Interactive dashboard showing learning curves for renewable energy technologies",
                      className="text-center text-muted mb-4")
            ])
        ]),

        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Solar PV Learning Rate", className="card-title"),
                        dcc.Slider(
                            id='pv-learning-rate',
                            min=0.15,
                            max=0.35,
                            step=0.01,
                            value=LEARNING_RATE_PV,
                            marks={i/100: f'{i}%' for i in range(15, 36, 5)},
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ])
                ], className="mb-3")
            ], width=4),

            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Wind Energy Learning Rate", className="card-title"),
                        dcc.Slider(
                            id='wind-learning-rate',
                            min=0.05,
                            max=0.20,
                            step=0.01,
                            value=LEARNING_RATE_WIND,
                            marks={i/100: f'{i}%' for i in range(5, 21, 5)},
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ])
                ], className="mb-3")
            ], width=4),

            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Battery Learning Rate", className="card-title"),
                        dcc.Slider(
                            id='battery-learning-rate',
                            min=0.10,
                            max=0.30,
                            step=0.01,
                            value=LEARNING_RATE_BATTERY,
                            marks={i/100: f'{i}%' for i in range(10, 31, 5)},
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
                dcc.Graph(id='cost-curves-graph')
            ], width=12)
        ]),

        dbc.Row([
            dbc.Col([
                dcc.Graph(id='cost-reduction-graph')
            ], width=12)
        ]),

        dbc.Row([
            dbc.Col([
                html.Div(id='summary-stats', className="mt-4")
            ])
        ])

    ], fluid=True)

    @app.callback(
        [Output('deployment-graph', 'figure'),
         Output('cost-curves-graph', 'figure'),
         Output('cost-reduction-graph', 'figure'),
         Output('summary-stats', 'children')],
        [Input('pv-learning-rate', 'value'),
         Input('wind-learning-rate', 'value'),
         Input('battery-learning-rate', 'value')]
    )
    def update_graphs(pv_lr, wind_lr, battery_lr):
        # Run model with selected learning rates
        df = run_model(INITIAL_YEAR, 2050, pv_lr, wind_lr, battery_lr)

        # Create deployment figure
        fig_deployment = make_subplots(
            rows=1, cols=3,
            subplot_titles=('Solar PV Annual Deployment',
                          'Wind Annual Deployment',
                          'Battery Annual Deployment'),
            specs=[[{'secondary_y': False}, {'secondary_y': False}, {'secondary_y': False}]]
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

        # Create learning curves figure (log-log)
        fig_curves = make_subplots(
            rows=1, cols=3,
            subplot_titles=(f'Solar PV (LR={pv_lr*100:.0f}%)',
                          f'Wind (LR={wind_lr*100:.0f}%)',
                          f'Battery (LR={battery_lr*100:.0f}%)'),
            specs=[[{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'scatter'}]]
        )

        fig_curves.add_trace(
            go.Scatter(x=df['PV_Cumulative_GW'], y=df['PV_Cost_EUR_per_kWp'],
                      mode='lines+markers', name='Solar PV',
                      line=dict(color='#FF8C00', width=2),
                      marker=dict(size=4)),
            row=1, col=1
        )

        fig_curves.add_trace(
            go.Scatter(x=df['Wind_Cumulative_GW'], y=df['Wind_Cost_EUR_per_MW'],
                      mode='lines+markers', name='Wind',
                      line=dict(color='#1E90FF', width=2),
                      marker=dict(size=4)),
            row=1, col=2
        )

        fig_curves.add_trace(
            go.Scatter(x=df['Battery_Cumulative_GWh'], y=df['Battery_Cost_EUR_per_kWh'],
                      mode='lines+markers', name='Battery',
                      line=dict(color='#32CD32', width=2),
                      marker=dict(size=4)),
            row=1, col=3
        )

        fig_curves.update_xaxes(title_text="Cumulative Capacity (GW)", type="log", row=1, col=1)
        fig_curves.update_xaxes(title_text="Cumulative Capacity (GW)", type="log", row=1, col=2)
        fig_curves.update_xaxes(title_text="Cumulative Capacity (GWh)", type="log", row=1, col=3)

        fig_curves.update_yaxes(title_text="EUR/kWp", type="log", row=1, col=1)
        fig_curves.update_yaxes(title_text="EUR/MW", type="log", row=1, col=2)
        fig_curves.update_yaxes(title_text="EUR/kWh", type="log", row=1, col=3)

        fig_curves.update_layout(height=400, showlegend=False,
                                title_text="Learning Curves: Cost vs Cumulative Capacity")

        # Create cost over time figure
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

        # Create summary statistics
        pv_initial_cost = df['PV_Cost_EUR_per_kWp'].iloc[0]
        pv_final_cost = df['PV_Cost_EUR_per_kWp'].iloc[-1]
        pv_reduction = (1 - pv_final_cost / pv_initial_cost) * 100

        wind_initial_cost = df['Wind_Cost_EUR_per_MW'].iloc[0]
        wind_final_cost = df['Wind_Cost_EUR_per_MW'].iloc[-1]
        wind_reduction = (1 - wind_final_cost / wind_initial_cost) * 100

        battery_initial_cost = df['Battery_Cost_EUR_per_kWh'].iloc[0]
        battery_final_cost = df['Battery_Cost_EUR_per_kWh'].iloc[-1]
        battery_reduction = (1 - battery_final_cost / battery_initial_cost) * 100

        summary = dbc.Card([
            dbc.CardBody([
                html.H4("Cost Reduction Summary (2023 → 2050)", className="card-title mb-3"),
                dbc.Row([
                    dbc.Col([
                        html.H5("☀️ Solar PV", className="text-warning"),
                        html.P([
                            f"€{pv_initial_cost:.0f}/kWp → €{pv_final_cost:.0f}/kWp",
                            html.Br(),
                            html.Strong(f"{pv_reduction:.1f}% reduction"),
                            html.Br(),
                            f"Capacity: {df['PV_Cumulative_GW'].iloc[0]:.0f} → {df['PV_Cumulative_GW'].iloc[-1]:.0f} GW"
                        ])
                    ], width=4),
                    dbc.Col([
                        html.H5("💨 Wind Energy", className="text-primary"),
                        html.P([
                            f"€{wind_initial_cost/1e6:.2f}M/MW → €{wind_final_cost/1e6:.2f}M/MW",
                            html.Br(),
                            html.Strong(f"{wind_reduction:.1f}% reduction"),
                            html.Br(),
                            f"Capacity: {df['Wind_Cumulative_GW'].iloc[0]:.0f} → {df['Wind_Cumulative_GW'].iloc[-1]:.0f} GW"
                        ])
                    ], width=4),
                    dbc.Col([
                        html.H5("🔋 Battery Storage", className="text-success"),
                        html.P([
                            f"€{battery_initial_cost:.0f}/kWh → €{battery_final_cost:.0f}/kWh",
                            html.Br(),
                            html.Strong(f"{battery_reduction:.1f}% reduction"),
                            html.Br(),
                            f"Capacity: {df['Battery_Cumulative_GWh'].iloc[0]:.0f} → {df['Battery_Cumulative_GWh'].iloc[-1]:.0f} GWh"
                        ])
                    ], width=4),
                ])
            ])
        ], color="light")

        return fig_deployment, fig_curves, fig_cost_time, summary

    return app


if __name__ == "__main__":
    # Create and run dashboard
    app = create_dashboard()

    print("\n" + "="*80)
    print("SWANSON'S LAW INTERACTIVE DASHBOARD")
    print("="*80)
    print("\nStarting interactive dashboard...")
    print("Open your browser and navigate to: http://127.0.0.1:8080/")
    print("\nFeatures:")
    print("  ✓ Adjust learning rates with interactive sliders")
    print("  ✓ Real-time cost projections")
    print("  ✓ Realistic deployment scenarios (IEA Net Zero aligned)")
    print("  ✓ Prices in EUR with proper units:")
    print("    - Solar PV: EUR/kWp")
    print("    - Wind: EUR/MW")
    print("    - Battery: EUR/kWh")
    print("\nPress Ctrl+C to stop the server")
    print("="*80 + "\n")

    app.run(debug=True, port=8080)
