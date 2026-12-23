"""
Quick verification that Wright's Law is working correctly
Tests that costs DECREASE as cumulative capacity INCREASES
"""

import numpy as np

def wrights_law(initial_cost, cumulative_capacity, initial_cumulative, learning_rate):
    """Wright's Law - cost should DECREASE as capacity increases"""
    if cumulative_capacity <= 0:
        return initial_cost

    learning_index = np.log2(1 - learning_rate)  # NEGATIVE exponent
    cost = initial_cost * (cumulative_capacity / initial_cumulative) ** learning_index
    return cost

# Test with Solar PV parameters
initial_cost = 0.133  # USD/Wp in 2024
initial_cumulative = 2247  # GW in 2024
learning_rate = 0.251  # 25.1%

print("="*70)
print("WRIGHT'S LAW VERIFICATION TEST")
print("="*70)
print(f"\nInitial Cost: ${initial_cost:.3f}/Wp")
print(f"Initial Cumulative Capacity: {initial_cumulative:,} GW")
print(f"Learning Rate: {learning_rate*100:.1f}% (cost drops {learning_rate*100:.1f}% per doubling)")
print(f"\nExpected behavior: When capacity DOUBLES, cost should be {1-learning_rate:.3f}x")
print(f"  (i.e., {(1-learning_rate)*100:.1f}% of original = {learning_rate*100:.1f}% reduction)")

print("\n" + "-"*70)
print("Testing capacity doublings:")
print("-"*70)

cumulative_capacities = [
    initial_cumulative,  # 0 doublings
    initial_cumulative * 2,  # 1 doubling
    initial_cumulative * 4,  # 2 doublings
    initial_cumulative * 8,  # 3 doublings
    initial_cumulative * 16,  # 4 doublings
]

for i, cum_cap in enumerate(cumulative_capacities):
    cost = wrights_law(initial_cost, cum_cap, initial_cumulative, learning_rate)
    doublings = np.log2(cum_cap / initial_cumulative)
    expected_cost = initial_cost * (1 - learning_rate) ** doublings

    print(f"\nDoubling #{i} (Capacity: {cum_cap:,.0f} GW):")
    print(f"  Calculated Cost: ${cost:.4f}/Wp")
    print(f"  Expected Cost:   ${expected_cost:.4f}/Wp")
    print(f"  Match: {'✓' if abs(cost - expected_cost) < 0.0001 else '✗'}")

    if i > 0:
        reduction = (1 - cost/prev_cost) * 100
        print(f"  Reduction from previous: {reduction:.2f}% (should be ~{learning_rate*100:.1f}%)")

    prev_cost = cost

print("\n" + "="*70)
print("VERIFICATION: Cost DECREASES as capacity INCREASES")
print("="*70)

# Test trend direction
test_capacities = [2247, 5000, 10000, 20000, 40000]
test_costs = [wrights_law(initial_cost, cap, initial_cumulative, learning_rate)
              for cap in test_capacities]

print("\nTrend verification (capacity → cost):")
for cap, cost in zip(test_capacities, test_costs):
    print(f"  {cap:6,} GW → ${cost:.4f}/Wp")

# Check monotonic decrease
is_decreasing = all(test_costs[i] > test_costs[i+1] for i in range(len(test_costs)-1))
print(f"\nMonotonically decreasing: {'✓ PASS' if is_decreasing else '✗ FAIL'}")

print("\n" + "="*70)
