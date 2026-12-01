"""Identify the ``servo_motor_raj`` plant with batch ARX least squares.

Run with ``python examples/identification_arx.py`` after ``pip install -e ".[dev]"``.
"""

from __future__ import annotations

import numpy as np

from control_algorithms.identification import arx_least_squares, arx_predict, arx_split_theta
from control_algorithms.plants import servo_motor_raj
from control_algorithms.utils import prbs, simulate_difference_equation, white_noise


def main() -> None:
    """Simulate a PRBS experiment, estimate a 2nd-order ARX model and print the result."""
    plant = servo_motor_raj()
    rng = np.random.default_rng(2024)
    n_samples, na, nb, nk = 1000, 2, 2, 1

    u = prbs(n_samples, rng, n_bits=9, hold=4, low=0.0, high=1.8)
    e = white_noise(n_samples, rng, variance=1e-4)
    y = simulate_difference_equation(plant.a, plant.b, u, nk=plant.nk, e=e)

    theta = arx_least_squares(y, u, na, nb, nk)
    theta_true = np.concatenate([plant.a[1:], plant.b])

    print(f"{'param':>6s} {'true':>12s} {'estimate':>12s}")
    for name, true, est in zip(["a1", "a2", "b0", "b1"], theta_true, theta):
        print(f"{name:>6s} {true:12.6f} {est:12.6f}")

    a_hat, (b_hat,) = arx_split_theta(theta, na, nb)
    y_sim = arx_predict(theta, None, u, na, nb, nk, mode="free_run")
    fit = 100.0 * (1.0 - np.linalg.norm(y - y_sim) / np.linalg.norm(y - y.mean()))
    print(f"A(q^-1) = {a_hat}, B(q^-1) = {b_hat}")
    print(f"free-run FIT = {fit:.2f} %")


if __name__ == "__main__":
    main()
