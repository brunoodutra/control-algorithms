"""Identify the 2x2 ``electronic_board_mimo`` plant with ordinary MOESP.

Run with ``python examples/identification_moesp.py`` after ``pip install -e ".[dev]"``.
"""

from __future__ import annotations

import numpy as np

from control_algorithms.identification import markov_parameters, moesp, moesp_order_by_gap
from control_algorithms.plants import electronic_board_mimo
from control_algorithms.utils import prbs, simulate_state_space


def main() -> None:
    """Simulate a two-input PRBS experiment, select the order and compare invariants."""
    plant = electronic_board_mimo(1)
    rng = np.random.default_rng(2024)
    n_samples, d = 2000, 10

    u = np.column_stack([prbs(n_samples, rng, n_bits=10), prbs(n_samples, rng, n_bits=11)])
    y, _ = simulate_state_space(plant.A, plant.B, plant.C, plant.D, u)

    res = moesp(y, u, d)
    n = moesp_order_by_gap(res.singular_values, (d - 1) * plant.n_outputs)
    A, B, C, D = res.state_space(n)

    print("leading singular values:", np.round(res.singular_values[:6], 6))
    print(f"selected order n = {n} (true {plant.n_states})")
    print("true poles      :", np.sort_complex(np.linalg.eigvals(plant.A)))
    print("identified poles:", np.sort_complex(np.linalg.eigvals(A)))
    h_err = markov_parameters(A, B, C, D, 50) - markov_parameters(plant.A, plant.B, plant.C, plant.D, 50)
    print(f"max |Markov parameter error| = {np.abs(h_err).max():.2e}")


if __name__ == "__main__":
    main()
