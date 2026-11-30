"""Shared simulation, signal generation, and plotting helpers."""

from control_algorithms.utils.plotting import (
    PALETTE,
    apply_plot_style,
    plot_io_comparison,
    plot_parameter_convergence,
    plot_poles_zeros,
    plot_residuals,
)
from control_algorithms.utils.signals import (
    colored_noise,
    prbs,
    step_sequence,
    white_noise,
)
from control_algorithms.utils.simulate import (
    c2d_fopdt_zoh,
    c2d_zoh,
    nrmse_fit,
    r2_score,
    simulate_armax,
    simulate_ss_discrete,
)

__all__ = [
    "PALETTE",
    "apply_plot_style",
    "c2d_fopdt_zoh",
    "c2d_zoh",
    "colored_noise",
    "nrmse_fit",
    "plot_io_comparison",
    "plot_parameter_convergence",
    "plot_poles_zeros",
    "plot_residuals",
    "prbs",
    "r2_score",
    "simulate_armax",
    "simulate_ss_discrete",
    "step_sequence",
    "white_noise",
]
