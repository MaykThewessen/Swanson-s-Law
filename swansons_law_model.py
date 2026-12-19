"""
Swanson's Law Model for Solar PV, Wind Energy, and Battery Storage

Models the cost reduction based on cumulative capacity doubling (learning curves)
for three key renewable energy technologies.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# Learning rates (cost reduction per doubling of cumulative capacity)
LEARNING_RATE_PV = 0.20      # 20% cost reduction per doubling (Swanson's Law)
LEARNING_RATE_WIND = 0.12    # 12% cost reduction per doubling
LEARNING_RATE_BATTERY = 0.18 # 18% cost reduction per doubling (similar to PV)

# Initial conditions (2023)
INITIAL_YEAR = 2023
INITIAL_CUMULATIVE_PV = 1400  # GW
INITIAL_CUMULATIVE_WIND = 1000  # GW
INITIAL_CUMULATIVE_BATTERY = 80  # GWh

INITIAL_COST_PV = 0.30  # $/Wp
INITIAL_COST_WIND = 1.20  # $/W
INITIAL_COST_BATTERY = 150  # $/kWh

# Annual deployment growth rates
ANNUAL_GROWTH_PV = 0.15     # 15% annual growth
ANNUAL_GROWTH_WIND = 0.10   # 10% annual growth
ANNUAL_GROWTH_BATTERY = 0.25 # 25% annual growth (fastest growing)

# Initial annual deployment (2023)
INITIAL_ANNUAL_PV = 350  # GW/year
INITIAL_ANNUAL_WIND = 100  # GW/year
INITIAL_ANNUAL_BATTERY = 25  # GWh/year


def calculate_learning_curve(initial_cost, cumulative_capacity,
                             initial_cumulative, learning_rate):
    """
    Calculate cost based on learning curve (Swanson's Law)

    Cost = Initial_Cost * (Cumulative_Capacity / Initial_Cumulative) ^ log2(1 - Learning_Rate)
    """
    if cumulative_capacity <= 0:
        return initial_cost

    # Learning index (progress ratio exponent)
    learning_index = np.log2(1 - learning_rate)  # negative: cost falls

    # Calculate cost
    cost = initial_cost * (cumulative_capacity / initial_cumulative) ** learning_index

    return cost


def project_deployment(years, initial_annual, growth_rate, initial_cumulative):
    """
    Project annual deployment and cumulative capacity over time
    """
    annual_deployment = []
    cumulative_capacity = []

    cum_cap = initial_cumulative
    annual_dep = initial_annual

    for year in years:
        annual_deployment.append(annual_dep)
        cum_cap += annual_dep
        cumulative_capacity.append(cum_cap)

        # Increase annual deployment by growth rate
        annual_dep *= (1 + growth_rate)

    return annual_deployment, cumulative_capacity


def run_model(start_year, end_year):
    """
    Run the Swanson's Law model for all three technologies
    """
    years = np.arange(start_year, end_year + 1)

    # Project deployment for each technology
    pv_annual, pv_cumulative = project_deployment(
        years, INITIAL_ANNUAL_PV, ANNUAL_GROWTH_PV, INITIAL_CUMULATIVE_PV
    )

    wind_annual, wind_cumulative = project_deployment(
        years, INITIAL_ANNUAL_WIND, ANNUAL_GROWTH_WIND, INITIAL_CUMULATIVE_WIND
    )

    battery_annual, battery_cumulative = project_deployment(
        years, INITIAL_ANNUAL_BATTERY, ANNUAL_GROWTH_BATTERY, INITIAL_CUMULATIVE_BATTERY
    )

    # Calculate costs based on learning curves
    pv_costs = [calculate_learning_curve(INITIAL_COST_PV, cum,
                                         INITIAL_CUMULATIVE_PV, LEARNING_RATE_PV)
                for cum in pv_cumulative]

    wind_costs = [calculate_learning_curve(INITIAL_COST_WIND, cum,
                                           INITIAL_CUMULATIVE_WIND, LEARNING_RATE_WIND)
                  for cum in wind_cumulative]

    battery_costs = [calculate_learning_curve(INITIAL_COST_BATTERY, cum,
                                              INITIAL_CUMULATIVE_BATTERY, LEARNING_RATE_BATTERY)
                     for cum in battery_cumulative]

    # Create DataFrame
    df = pd.DataFrame({
        'Year': years,
        'PV_Annual_GW': pv_annual,
        'PV_Cumulative_GW': pv_cumulative,
        'PV_Cost_USD_per_Wp': pv_costs,
        'Wind_Annual_GW': wind_annual,
        'Wind_Cumulative_GW': wind_cumulative,
        'Wind_Cost_USD_per_W': wind_costs,
        'Battery_Annual_GWh': battery_annual,
        'Battery_Cumulative_GWh': battery_cumulative,
        'Battery_Cost_USD_per_kWh': battery_costs
    })

    return df


def format_capacity(x, pos):
    """Format capacity values for axis labels"""
    if x >= 1000:
        return f'{x/1000:.0f}k'
    return f'{x:.0f}'


def plot_results(df):
    """
    Create visualization of Swanson's Law for all three technologies
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Swanson's Law: Cost Reduction Through Learning Curves",
                 fontsize=16, fontweight='bold')

    # Solar PV plots
    # Annual deployment
    axes[0, 0].plot(df['Year'], df['PV_Annual_GW'], 'o-', color='#FFA500', linewidth=2)
    axes[0, 0].set_title('Solar PV: Annual Deployment', fontweight='bold')
    axes[0, 0].set_xlabel('Year')
    axes[0, 0].set_ylabel('Annual Deployment (GW/year)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].fill_between(df['Year'], df['PV_Annual_GW'], alpha=0.3, color='#FFA500')

    # Cost vs Cumulative (log-log)
    axes[1, 0].loglog(df['PV_Cumulative_GW'], df['PV_Cost_USD_per_Wp'],
                      'o-', color='#FF8C00', linewidth=2, markersize=6)
    axes[1, 0].set_title(f'Solar PV: Learning Rate = {LEARNING_RATE_PV*100:.0f}%',
                         fontweight='bold')
    axes[1, 0].set_xlabel('Cumulative Capacity (GW)')
    axes[1, 0].set_ylabel('Cost (USD/Wp)')
    axes[1, 0].grid(True, alpha=0.3, which='both')

    # Wind plots
    axes[0, 1].plot(df['Year'], df['Wind_Annual_GW'], 'o-', color='#4169E1', linewidth=2)
    axes[0, 1].set_title('Wind Energy: Annual Deployment', fontweight='bold')
    axes[0, 1].set_xlabel('Year')
    axes[0, 1].set_ylabel('Annual Deployment (GW/year)')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].fill_between(df['Year'], df['Wind_Annual_GW'], alpha=0.3, color='#4169E1')

    axes[1, 1].loglog(df['Wind_Cumulative_GW'], df['Wind_Cost_USD_per_W'],
                      'o-', color='#1E90FF', linewidth=2, markersize=6)
    axes[1, 1].set_title(f'Wind Energy: Learning Rate = {LEARNING_RATE_WIND*100:.0f}%',
                         fontweight='bold')
    axes[1, 1].set_xlabel('Cumulative Capacity (GW)')
    axes[1, 1].set_ylabel('Cost (USD/W)')
    axes[1, 1].grid(True, alpha=0.3, which='both')

    # Battery plots
    axes[0, 2].plot(df['Year'], df['Battery_Annual_GWh'], 'o-', color='#32CD32', linewidth=2)
    axes[0, 2].set_title('Battery Storage: Annual Deployment', fontweight='bold')
    axes[0, 2].set_xlabel('Year')
    axes[0, 2].set_ylabel('Annual Deployment (GWh/year)')
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].fill_between(df['Year'], df['Battery_Annual_GWh'], alpha=0.3, color='#32CD32')

    axes[1, 2].loglog(df['Battery_Cumulative_GWh'], df['Battery_Cost_USD_per_kWh'],
                      'o-', color='#228B22', linewidth=2, markersize=6)
    axes[1, 2].set_title(f'Battery Storage: Learning Rate = {LEARNING_RATE_BATTERY*100:.0f}%',
                         fontweight='bold')
    axes[1, 2].set_xlabel('Cumulative Capacity (GWh)')
    axes[1, 2].set_ylabel('Cost (USD/kWh)')
    axes[1, 2].grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    return fig


def print_summary(df):
    """
    Print summary statistics
    """
    print("\n" + "="*80)
    print("SWANSON'S LAW MODEL SUMMARY")
    print("="*80)

    print(f"\nProjection Period: {df['Year'].iloc[0]} - {df['Year'].iloc[-1]}")

    print("\n--- SOLAR PV ---")
    print(f"Initial: {df['PV_Cumulative_GW'].iloc[0]:.0f} GW @ ${df['PV_Cost_USD_per_Wp'].iloc[0]:.3f}/Wp")
    print(f"Final:   {df['PV_Cumulative_GW'].iloc[-1]:.0f} GW @ ${df['PV_Cost_USD_per_Wp'].iloc[-1]:.3f}/Wp")
    print(f"Cost reduction: {(1 - df['PV_Cost_USD_per_Wp'].iloc[-1]/df['PV_Cost_USD_per_Wp'].iloc[0])*100:.1f}%")
    print(f"Capacity multiplier: {df['PV_Cumulative_GW'].iloc[-1]/df['PV_Cumulative_GW'].iloc[0]:.1f}x")

    print("\n--- WIND ENERGY ---")
    print(f"Initial: {df['Wind_Cumulative_GW'].iloc[0]:.0f} GW @ ${df['Wind_Cost_USD_per_W'].iloc[0]:.3f}/W")
    print(f"Final:   {df['Wind_Cumulative_GW'].iloc[-1]:.0f} GW @ ${df['Wind_Cost_USD_per_W'].iloc[-1]:.3f}/W")
    print(f"Cost reduction: {(1 - df['Wind_Cost_USD_per_W'].iloc[-1]/df['Wind_Cost_USD_per_W'].iloc[0])*100:.1f}%")
    print(f"Capacity multiplier: {df['Wind_Cumulative_GW'].iloc[-1]/df['Wind_Cumulative_GW'].iloc[0]:.1f}x")

    print("\n--- BATTERY STORAGE ---")
    print(f"Initial: {df['Battery_Cumulative_GWh'].iloc[0]:.0f} GWh @ ${df['Battery_Cost_USD_per_kWh'].iloc[0]:.1f}/kWh")
    print(f"Final:   {df['Battery_Cumulative_GWh'].iloc[-1]:.0f} GWh @ ${df['Battery_Cost_USD_per_kWh'].iloc[-1]:.1f}/kWh")
    print(f"Cost reduction: {(1 - df['Battery_Cost_USD_per_kWh'].iloc[-1]/df['Battery_Cost_USD_per_kWh'].iloc[0])*100:.1f}%")
    print(f"Capacity multiplier: {df['Battery_Cumulative_GWh'].iloc[-1]/df['Battery_Cumulative_GWh'].iloc[0]:.1f}x")

    print("\n" + "="*80 + "\n")


def save_results(df, filename='swansons_law_results.csv'):
    """
    Save results to CSV file
    """
    df.to_csv(filename, index=False)
    print(f"Results saved to: {filename}")


if __name__ == "__main__":
    # Run model from 2023 to 2050
    df = run_model(start_year=INITIAL_YEAR, end_year=2050)

    # Print summary
    print_summary(df)

    # Display sample data
    print("Sample data (every 5 years):")
    print(df[df['Year'] % 5 == 0].to_string(index=False))

    # Create visualizations
    fig = plot_results(df)

    # Save results
    save_results(df)

    # Show plot
    plt.show()
