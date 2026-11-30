"""Consolidated benchmark plant models ported from coursework (`plantas_processos`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag

from control_algorithms.utils.simulate import c2d_fopdt_zoh, c2d_zoh


@dataclass(frozen=True)
class TransferFunctionPlant:
    """Discrete-time SISO transfer-function / ARMAX benchmark model.

    Attributes
    ----------
    name : str
        Human-readable plant identifier.
    a : np.ndarray, shape (na + 1,)
        Monic denominator polynomial ``[1.0, a_1, ..., a_{na}]`` in ``q^-1``.
    b : np.ndarray, shape (nb,)
        Numerator coefficients ``[b_0, ..., b_{nb-1}]`` multiplying ``u(k - nk - j)``.
    c : np.ndarray, shape (nc + 1,)
        Monic noise polynomial ``[1.0, c_1, ..., c_{nc}]`` in ``q^-1``.
    ts : float
        Sampling period in seconds.
    nk : int
        Input delay in discrete samples.
    description : str
        Coursework origin and physical interpretation.
    """

    name: str
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    ts: float
    nk: int = 1
    description: str = ""

    def to_state_space(self) -> StateSpacePlant:
        """Convert ``(a, b, nk)`` into an observable canonical discrete state-space model."""
        order = max(self.a.size - 1, self.nk + self.b.size - 1)
        a_pad = np.zeros(order + 1, dtype=np.float64)
        a_pad[: self.a.size] = self.a
        b_pad = np.zeros(order + 1, dtype=np.float64)
        b_pad[self.nk : self.nk + self.b.size] = self.b

        ad = np.zeros((order, order), dtype=np.float64)
        ad[:, 0] = -a_pad[1:]
        if order > 1:
            ad[:-1, 1:] = np.eye(order - 1)
        bd = (b_pad[1:] - b_pad[0] * a_pad[1:]).reshape(order, 1)
        cd = np.zeros((1, order), dtype=np.float64)
        cd[0, 0] = 1.0
        dd = np.array([[b_pad[0]]], dtype=np.float64)
        return StateSpacePlant(
            name=self.name,
            a=ad,
            b=bd,
            c=cd,
            d=dd,
            ts=self.ts,
            description=self.description,
        )


@dataclass(frozen=True)
class StateSpacePlant:
    """Discrete- or continuous-time LTI state-space benchmark model.

    Attributes
    ----------
    name : str
        Human-readable plant identifier.
    a : np.ndarray, shape (n, n)
        State matrix.
    b : np.ndarray, shape (n, n_u)
        Input matrix.
    c : np.ndarray, shape (n_y, n)
        Output matrix.
    d : np.ndarray, shape (n_y, n_u)
        Feedthrough matrix.
    ts : float
        Sampling period in seconds (``0.0`` if continuous-time).
    description : str
        Coursework origin and physical interpretation.
    """

    name: str
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray
    ts: float
    description: str = ""

    @property
    def n_states(self) -> int:
        """Return state dimension ``n``."""
        return int(self.a.shape[0])

    @property
    def n_inputs(self) -> int:
        """Return input dimension ``n_u``."""
        return int(self.b.shape[1])

    @property
    def n_outputs(self) -> int:
        """Return output dimension ``n_y``."""
        return int(self.c.shape[0])


def servo_motor_raj() -> TransferFunctionPlant:
    """Identified acrylic DC servo-motor SISO plant (`plantas_processos/RAJ.m`)."""
    return TransferFunctionPlant(
        name="servo_motor_raj",
        a=np.array([1.0, -1.707860804688576, 0.708454867576883], dtype=np.float64),
        b=np.array([-0.002359481853184, 0.024182470989629], dtype=np.float64),
        c=np.array([1.0], dtype=np.float64),
        ts=0.05,
        nk=1,
        description="Second-order discrete SISO acrylic servo-motor (RAJ.m, Ts = 0.05 s).",
    )


def servo_motor_rajg() -> TransferFunctionPlant:
    """Identified acrylic DC servo-motor ARMAX benchmark (`plantas_processos/RAJG.m`)."""
    return TransferFunctionPlant(
        name="servo_motor_rajg",
        a=np.array([1.0, -1.393514393830904, 0.393514393830905], dtype=np.float64),
        b=np.array([-0.005315876258733, 0.027276618662169], dtype=np.float64),
        c=np.array([1.0, -0.7344, 0.3763], dtype=np.float64),
        ts=0.05,
        nk=1,
        description="Second-order discrete SISO acrylic servo-motor with ARMAX noise polynomial (RAJG.m).",
    )


def electronic_circuit_mimo(variant: int = 1) -> StateSpacePlant:
    """Four-state 2x2 MIMO electronic RC/op-amp benchmark (`plantas_processos/plaquinha_mimo.m`).

    Parameters
    ----------
    variant : int, default=1
        Identification realization index in ``{1, 2, 3}``.
    """
    if variant == 1:
        a = np.array(
            [
                [0.8749, -0.0750, -0.3543, 0.2446],
                [-0.0402, 0.8725, -0.3154, -0.3221],
                [0.1201, 0.1259, 0.8838, -0.0150],
                [-0.0367, 0.0529, 0.0057, 0.9753],
            ],
            dtype=np.float64,
        )
        b = np.array(
            [
                [-0.0300, -0.2107],
                [0.0878, -0.1575],
                [-0.0367, 0.6044],
                [-0.2201, -0.0301],
            ],
            dtype=np.float64,
        )
        c = np.array(
            [
                [-0.1958, 0.2433, 0.0026, 0.1215],
                [-0.2838, -0.1994, -0.1505, 0.0039],
            ],
            dtype=np.float64,
        )
        d = np.array([[-0.0043, -0.0085], [0.0001, -0.0005]], dtype=np.float64)
    elif variant == 2:
        a = np.array(
            [
                [1.133200860586127, -1.525380603997092, 1.965507467746352, 0.175121356457251],
                [-1.445755559962677, 1.049114221755001, 0.668838689727442, 1.858494314419312],
                [-1.178677495812213, 0.276050980958070, 1.228145845360156, 1.459038230268082],
                [0.600425291432320, -1.284304560450916, 1.400946960809218, 0.514399877481985],
            ],
            dtype=np.float64,
        )
        b = np.array(
            [
                [0.025084691686247, 0.071523743188806],
                [0.091857531269632, -0.053507104655609],
                [0.134634841300172, 0.002866283089593],
                [0.089042563929904, 0.030863639720469],
            ],
            dtype=np.float64,
        )
        c = np.array(
            [
                [-0.039716579388816, 0.069667182295804, -0.078854492898814, 0.055175389967154],
                [0.126005141712626, 0.070837464248347, -0.108353537448751, -0.153193889105289],
            ],
            dtype=np.float64,
        )
        d = np.array([[-0.0043, -0.0085], [0.0001, -0.0005]], dtype=np.float64)
    elif variant == 3:
        a = np.array(
            [
                [1.106482904031239, -1.468478297738037, 1.705570901917891, 0.115628692898545],
                [-1.376175272043804, 0.820861705288331, 0.628632492048269, 1.718146365494365],
                [-1.298315410240969, 0.196081714619043, 1.159209249839356, 1.507865682209287],
                [0.512111838350406, -1.283131056954889, 1.351298558487851, 0.613345861911804],
            ],
            dtype=np.float64,
        )
        b = np.array(
            [
                [-0.007025166194932, 0.147534247179471],
                [-0.042712876300739, -0.107089214007218],
                [-0.072000866969060, 0.002813599327581],
                [-0.050784105371209, 0.061745608734993],
            ],
            dtype=np.float64,
        )
        c = np.array(
            [
                [-0.029974061655317, -0.056007709284417, -0.089570307959850, -0.055921744430851],
                [0.273182227164649, -0.279311417006241, 0.190019597057410, 0.042958745713117],
            ],
            dtype=np.float64,
        )
        d = np.array(
            [
                [-0.007891218357081, 0.000669962599970],
                [-0.000972079246648, 0.002024281585146],
            ],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"variant must be 1, 2, or 3, got {variant}.")

    return StateSpacePlant(
        name=f"electronic_circuit_mimo_v{variant}",
        a=a,
        b=b,
        c=c,
        d=d,
        ts=0.3,
        description=f"2x2 MIMO benchtop electronic circuit model #{variant} (plaquinha_mimo.m, Ts = 0.3 s).",
    )


def coupled_2dof_loops() -> StateSpacePlant:
    """Four-state 2x2 MIMO discrete benchmark (`plantas_processos/lacos_2dof.m`)."""
    a = np.array(
        [
            [1.6281, -1.6334, 0.4433, 0.2155],
            [0.1884, 0.5132, 0.1324, 0.0661],
            [-0.5482, 1.7130, 0.4156, 0.2198],
            [-0.3385, 0.1674, 0.1795, -0.0160],
        ],
        dtype=np.float64,
    )
    b = np.array(
        [
            [0.0484, 0.3549],
            [0.0678, -0.1449],
            [0.0990, -0.1378],
            [0.0292, -0.0480],
        ],
        dtype=np.float64,
    )
    c = np.array(
        [
            [-0.0617, 0.3811, -0.0348, 0.0470],
            [0.1272, -0.3033, 0.0991, 0.0467],
        ],
        dtype=np.float64,
    )
    d = np.array([[-0.4231, 1.9010], [-0.1218, 0.5580]], dtype=np.float64)
    return StateSpacePlant(
        name="coupled_2dof_loops",
        a=a,
        b=b,
        c=c,
        d=d,
        ts=0.05,
        description="Four-state 2x2 MIMO discrete benchmark with direct feedthrough (lacos_2dof.m).",
    )


def drone_altitude() -> StateSpacePlant:
    """Two-state discrete SISO quadrotor altitude model (`plantas_processos/altitude_drone.m`)."""
    a = np.array([[0.9634, 0.0332], [-0.9142, 0.8306]], dtype=np.float64)
    b = np.array([[0.0347], [0.8680]], dtype=np.float64)
    c = np.array([[1.0, 0.0]], dtype=np.float64)
    d = np.array([[0.0]], dtype=np.float64)
    return StateSpacePlant(
        name="drone_altitude",
        a=a,
        b=b,
        c=c,
        d=d,
        ts=0.04,
        description="Discrete SISO quadrotor vertical altitude dynamics (altitude_drone.m, Ts = 0.04 s).",
    )


def quanser_2dof_helicopter(ts: float = 0.05, discrete: bool = True) -> StateSpacePlant:
    """Four-state 2x2 MIMO Quanser 2-DOF model (`plantas_processos/quanser_2dof.m`)."""
    ac = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -9.2751, 0.0],
            [0.0, 0.0, 0.0, -3.4955],
        ],
        dtype=np.float64,
    )
    bc = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [2.3667, 0.0790],
            [0.2410, 0.7913],
        ],
        dtype=np.float64,
    )
    cc = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    dc = np.zeros((2, 2), dtype=np.float64)
    if not discrete:
        return StateSpacePlant(
            name="quanser_2dof_continuous",
            a=ac,
            b=bc,
            c=cc,
            d=dc,
            ts=0.0,
            description="Continuous-time 2x2 Quanser 2-DOF open-loop marginally unstable model (quanser_2dof.m).",
        )
    ad, bd, cd, dd = c2d_zoh(ac, bc, cc, dc, ts=ts)
    return StateSpacePlant(
        name="quanser_2dof_discrete",
        a=ad,
        b=bd,
        c=cd,
        d=dd,
        ts=ts,
        description=f"ZOH-discretized 2x2 Quanser 2-DOF model (quanser_2dof.m, Ts = {ts} s).",
    )


def ball_and_beam(ts: float = 0.05) -> StateSpacePlant:
    """Open-loop unstable 4-state SISO ball-and-beam benchmark (`plantas_processos/ball_and_bean_model.m`)."""
    m = 0.0050
    radius = 0.8
    g = -9.8
    inertia = 9.99e-6
    h_gain = -m * g / (inertia / (radius**2) + m)
    ac = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, h_gain, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    bc = np.array([[0.0], [0.0], [0.0], [1.0]], dtype=np.float64)
    cc = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    dc = np.zeros((1, 1), dtype=np.float64)
    ad, bd, cd, dd = c2d_zoh(ac, bc, cc, dc, ts=ts)
    return StateSpacePlant(
        name="ball_and_beam",
        a=ad,
        b=bd,
        c=cd,
        d=dd,
        ts=ts,
        description=f"ZOH-discretized 4-state SISO ball-and-beam system (ball_and_bean_model.m, Ts = {ts} s).",
    )


def inverted_pendulum(
    cart_mass: float = 0.5,
    pendulum_mass: float = 0.1,
    length: float = 0.7,
    gravity: float = 9.8,
    cart_damping: float = 0.0,
    upright: bool = True,
    ts: float = 0.05,
) -> StateSpacePlant:
    """Linearized 4-state SIMO cart-pendulum benchmark (`pendulo_invertido.m`, `pendulo_invertido2.m`)."""
    sign = 1.0 if upright else -1.0
    ac = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -cart_damping / cart_mass, -(pendulum_mass * gravity) / cart_mass, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [
                0.0,
                -sign * cart_damping / (cart_mass * length),
                sign * (cart_mass + pendulum_mass) * gravity / (cart_mass * length),
                0.0,
            ],
        ],
        dtype=np.float64,
    )
    bc = np.array([[0.0], [1.0 / cart_mass], [0.0], [-sign / (cart_mass * length)]], dtype=np.float64)
    cc = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    dc = np.zeros((2, 1), dtype=np.float64)
    ad, bd, cd, dd = c2d_zoh(ac, bc, cc, dc, ts=ts)
    return StateSpacePlant(
        name="inverted_pendulum",
        a=ad,
        b=bd,
        c=cd,
        d=dd,
        ts=ts,
        description=f"ZOH-discretized 4-state cart-pendulum SIMO plant (Ts = {ts} s, upright={upright}).",
    )


def _assemble_mimo_fopdt_grid(
    channels: list[list[tuple[float, float, float]]],
    ts: float,
    name: str,
    description: str,
) -> StateSpacePlant:
    """Assemble a discrete MIMO state-space model from a grid of ``(K, tau, delay)`` FOPDT elements."""
    n_y = len(channels)
    n_u = len(channels[0])
    a_blocks: list[np.ndarray] = []
    b_rows: list[np.ndarray] = []
    c_rows: list[list[np.ndarray]] = [[] for _ in range(n_y)]

    for i in range(n_y):
        for j in range(n_u):
            gain, tau, delay = channels[i][j]
            aij, bij, cij, _ = c2d_fopdt_zoh(gain=gain, tau=tau, delay=delay, ts=ts)
            n_ij = aij.shape[0]
            a_blocks.append(aij)
            b_full = np.zeros((n_ij, n_u), dtype=np.float64)
            b_full[:, j : j + 1] = bij
            b_rows.append(b_full)
            for out_idx in range(n_y):
                if out_idx == i:
                    c_rows[out_idx].append(cij)
                else:
                    c_rows[out_idx].append(np.zeros((1, n_ij), dtype=np.float64))

    ad = block_diag(*a_blocks)
    bd = np.vstack(b_rows)
    cd = np.vstack([np.hstack(row) for row in c_rows])
    dd = np.zeros((n_y, n_u), dtype=np.float64)
    return StateSpacePlant(name=name, a=ad, b=bd, c=cd, d=dd, ts=ts, description=description)


def wood_berry_column(ts: float = 1.0) -> StateSpacePlant:
    """Wood-Berry 2x2 binary distillation column with transport delays (`plantas_processos/planta_WB.m`)."""
    channels = [
        [(12.8, 16.7, 1.0), (-18.9, 21.0, 3.0)],
        [(6.6, 10.9, 7.0), (-19.4, 14.4, 3.0)],
    ]
    return _assemble_mimo_fopdt_grid(
        channels=channels,
        ts=ts,
        name="wood_berry_column",
        description=f"Wood-Berry 2x2 binary distillation column ZOH realization (planta_WB.m, Ts = {ts} min).",
    )


def shell_heavy_oil_fractionator(ts: float = 4.0) -> StateSpacePlant:
    """Shell 2x3 heavy-oil fractionator benchmark with transport delays (`plantas_processos/planta_shell.m`)."""
    channels = [
        [(4.05, 50.0, 81.0), (1.77, 60.0, 84.0), (5.88, 50.0, 81.0)],
        [(5.39, 50.0, 54.0), (5.72, 60.0, 42.0), (6.90, 40.0, 45.0)],
    ]
    return _assemble_mimo_fopdt_grid(
        channels=channels,
        ts=ts,
        name="shell_heavy_oil_fractionator",
        description=f"Shell 2x3 heavy-oil fractionator ZOH realization (planta_shell.m, Ts = {ts} min).",
    )


def simulate_nonlinear_cstr(
    u: np.ndarray,
    ts: float = 0.1,
    da: float = 0.072,
    gamma: float = 0.072,
    b_heat: float = 8.0,
    beta: float = 0.3,
    x0: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the dimensionless nonlinear CSTR benchmark (`identificação/narx/narx.m`).

    Forward-Euler discrete equations:

    .. math::
        x_1(k) = x_1(k-1) + T_s\\bigl(-x_1(k-1) + D_a (1 - x_1(k-1)) E(x_2(k-1))\\bigr)

    .. math::
        x_2(k) = x_2(k-1) - T_s (1 + \\beta) x_2(k-1)
                 + T_s\\bigl(B D_a (1 - x_1(k-1)) E(x_2(k-1)) + \\beta u(k-1)\\bigr)

    with Arrhenius factor :math:`E(x_2) = \\exp\\bigl(x_2 / (1 + x_2 / \\gamma)\\bigr)` and
    measured dimensionless temperature :math:`y(k) = x_2(k)`.

    Parameters
    ----------
    u : np.ndarray, shape (N,)
        Coolant-temperature input sequence.
    ts : float, default=0.1
        Integration / sampling step.
    da, gamma, b_heat, beta : float
        Dimensionless Damkohler, activation-energy, heat-of-reaction, and heat-transfer parameters.
    x0 : tuple[float, float], default=(0.0, 0.0)
        Initial conversion and dimensionless temperature ``(x1_0, x2_0)``.

    Returns
    -------
    y : np.ndarray, shape (N,)
        Measured output ``x_2(k)``.
    x : np.ndarray, shape (N, 2)
        State trajectory ``[x_1(k), x_2(k)]``.
    """
    u_arr = np.asarray(u, dtype=np.float64).ravel()
    n_samples = u_arr.size
    x = np.zeros((n_samples, 2), dtype=np.float64)
    x[0, 0], x[0, 1] = float(x0[0]), float(x0[1])

    for k in range(1, n_samples):
        x1_prev, x2_prev = x[k - 1, 0], x[k - 1, 1]
        arrhenius = float(np.exp(x2_prev / (1.0 + x2_prev / gamma)))
        x[k, 0] = x1_prev + ts * (-x1_prev + da * (1.0 - x1_prev) * arrhenius)
        x[k, 1] = (
            x2_prev
            - ts * x2_prev * (1.0 + beta)
            + ts * (b_heat * da * (1.0 - x1_prev) * arrhenius + beta * u_arr[k - 1])
        )

    return x[:, 1].copy(), x
