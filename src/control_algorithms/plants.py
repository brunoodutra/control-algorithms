"""Benchmark plants used across the notebooks.

Each benchmark plant is defined once here; the docstring of every
constructor states its model, parameters and sampling period.

Data containers
---------------
- :class:`TransferFunctionPlant` -- discrete SISO ARMAX
  ``A(q^-1) y(k) = B(q^-1) u(k-nk) + C(q^-1) e(k)``.
- :class:`StateSpacePlant` -- discrete ``x(k+1)=Ax+Bu, y=Cx+Du``.
- :class:`ContinuousStateSpace` -- ``dx/dt = Ax+Bu, y=Cx+Du``.
- :class:`ContinuousTransferFunction` -- ``num(s)/den(s) e^{-delay s}``.
- :class:`DelayedTransferMatrix` -- MIMO matrix of delayed continuous
  transfer functions (Wood--Berry, Shell), with ZOH discretization.
- :class:`CstrParameters` -- nonlinear CSTR (Euler recursion).
- :class:`PropofolPatient` -- FOPTD + Hill + monitor model of the effect of
  propofol on the WAV_CNS index (van Heusden et al., 2013), stepped in time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from control_algorithms.utils.simulate import (
    c2d_zoh,
    c2d_zoh_tf,
    minimal_realization,
    simulate_difference_equation,
    split_delay,
    tf_matrix_to_ss,
    tf_to_ss,
)

__all__ = [
    "TransferFunctionPlant",
    "StateSpacePlant",
    "ContinuousStateSpace",
    "ContinuousTransferFunction",
    "DelayedTransferMatrix",
    "CstrParameters",
    "PropofolPatient",
    "servo_motor_raj",
    "servo_motor_rajg",
    "drone_altitude",
    "electronic_board_mimo",
    "wood_berry_column",
    "shell_heavy_oil_fractionator",
    "coupled_loops_2dof",
    "quanser_2dof_continuous",
    "quanser_2dof",
    "quanser_2dof_discrete_alternative",
    "ball_and_beam",
    "inverted_pendulum_cart",
    "cart_pendulum_rhs",
    "inverted_pendulum_cart_friction",
    "cstr_narx",
    "cstr_narx_input",
    "simulate_cstr",
    "fopdt_test_plant",
    "armax_pulse_test_plant",
    "laguerre_demo_plant",
    "integrating_servo_plant",
    "underdamped_second_order_plant",
]


def _frozen(x: object, ndmin: int = 1) -> np.ndarray:
    arr = np.array(x, dtype=float, ndmin=ndmin)
    arr.setflags(write=False)
    return arr


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class TransferFunctionPlant:
    """Discrete SISO ARMAX plant ``A(q^-1) y(k) = B(q^-1) u(k-nk) + C(q^-1) e(k)``.

    Attributes
    ----------
    a : np.ndarray, shape (na + 1,)
        Monic ``[1, a_1, ..., a_na]``.
    b : np.ndarray, shape (nb + 1,)
        ``[b_0, ..., b_nb]`` applied to ``u(k - nk)``.
    ts : float
        Sampling period [s].
    nk : int
        Input delay in samples (``nk = 1`` for a strictly proper ``B(z)/A(z)``
        with ``deg B = deg A - 1``).
    c : np.ndarray, shape (nc + 1,)
        Monic noise polynomial (``[1]`` if none).
    name : str
    """

    a: np.ndarray
    b: np.ndarray
    ts: float
    nk: int = 1
    c: np.ndarray = field(default_factory=lambda: np.array([1.0]))
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "a", _frozen(self.a))
        object.__setattr__(self, "b", _frozen(self.b))
        object.__setattr__(self, "c", _frozen(self.c))

    @property
    def b_full(self) -> np.ndarray:
        """Numerator with the ``nk`` leading zeros, shape (nk + nb + 1,)."""
        return np.concatenate([np.zeros(self.nk), self.b])

    def simulate(self, u: np.ndarray, e: np.ndarray | None = None) -> np.ndarray:
        """Simulate the difference equation (zero initial conditions).

        Parameters
        ----------
        u : np.ndarray, shape (N,)
        e : np.ndarray, shape (N,), optional
            White noise driving ``C(q^-1)``.

        Returns
        -------
        y : np.ndarray, shape (N,)
        """
        return simulate_difference_equation(self.a, self.b, u, self.nk, self.c, e)

    def to_state_space(self, minimal: bool = True) -> StateSpacePlant:
        """Controllable canonical (minimal) realization.

        Any other minimal realization differs by a state transformation; poles,
        Markov parameters and the transfer function are identical.
        """
        b_full = self.b_full
        length = max(len(b_full), len(self.a))
        num = np.concatenate([b_full, np.zeros(length - len(b_full))])
        den = np.concatenate([self.a, np.zeros(length - len(self.a))])
        A, B, C, D = tf_to_ss(num, den)
        if minimal:
            A, B, C, D = minimal_realization(A, B, C, D)
        return StateSpacePlant(A, B, C, D, self.ts, name=self.name)


@dataclass(frozen=True, eq=False)
class StateSpacePlant:
    """Discrete state-space plant ``x(k+1) = A x + B u``, ``y = C x + D u``.

    Attributes
    ----------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, nu)
    C : np.ndarray, shape (ny, n)
    D : np.ndarray, shape (ny, nu)
    ts : float
    name : str
    """

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    ts: float
    name: str = ""

    def __post_init__(self) -> None:
        A = np.array(self.A, dtype=float, ndmin=2)
        n = A.shape[0]
        B = np.array(self.B, dtype=float).reshape(n, -1)
        C = np.array(self.C, dtype=float, ndmin=2).reshape(-1, n)
        D = np.array(self.D, dtype=float).reshape(C.shape[0], B.shape[1])
        for key, val in (("A", A), ("B", B), ("C", C), ("D", D)):
            val.setflags(write=False)
            object.__setattr__(self, key, val)

    @property
    def n_states(self) -> int:
        """Number of states ``n``."""
        return self.A.shape[0]

    @property
    def n_inputs(self) -> int:
        """Number of inputs ``nu``."""
        return self.B.shape[1]

    @property
    def n_outputs(self) -> int:
        """Number of outputs ``ny``."""
        return self.C.shape[0]


@dataclass(frozen=True, eq=False)
class ContinuousStateSpace:
    """Continuous state-space model ``dx/dt = A x + B u``, ``y = C x + D u``.

    Attributes
    ----------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, nu)
    C : np.ndarray, shape (ny, n)
    D : np.ndarray, shape (ny, nu)
    name : str
    """

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    name: str = ""

    def __post_init__(self) -> None:
        A = np.array(self.A, dtype=float, ndmin=2)
        n = A.shape[0]
        B = np.array(self.B, dtype=float).reshape(n, -1)
        C = np.array(self.C, dtype=float, ndmin=2).reshape(-1, n)
        D = np.array(self.D, dtype=float).reshape(C.shape[0], B.shape[1])
        for key, val in (("A", A), ("B", B), ("C", C), ("D", D)):
            val.setflags(write=False)
            object.__setattr__(self, key, val)

    def discretize(self, ts: float) -> StateSpacePlant:
        """Zero-order-hold discretization."""
        Ad, Bd = c2d_zoh(self.A, self.B, ts)
        return StateSpacePlant(Ad, Bd, self.C, self.D, ts, name=self.name)


@dataclass(frozen=True, eq=False)
class ContinuousTransferFunction:
    """SISO ``G(s) = num(s) / den(s) * exp(-delay * s)``.

    Attributes
    ----------
    num : np.ndarray, shape (m + 1,)
        Descending powers of ``s``.
    den : np.ndarray, shape (n + 1,)
        Descending powers of ``s``.
    delay : float
        Dead time [s].
    name : str
    """

    num: np.ndarray
    den: np.ndarray
    delay: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "num", _frozen(self.num))
        object.__setattr__(self, "den", _frozen(self.den))

    @property
    def dc_gain(self) -> float:
        """Static gain ``G(0)``."""
        return float(self.num[-1] / self.den[-1])

    def discretize(self, ts: float) -> TransferFunctionPlant:
        """ZOH discretization with the delay (integer or fractional) absorbed into ``nk``.

        Returns
        -------
        TransferFunctionPlant
            ``b`` without leading zeros, ``nk`` = number of leading zero
            coefficients in ``q^{-1}``.
        """
        b_full, a = c2d_zoh_tf(self.num, self.den, ts, self.delay)
        b, nk = split_delay(b_full)
        a = _trim_trailing(a)
        return TransferFunctionPlant(a=a, b=b, ts=ts, nk=nk, name=self.name)


def _trim_trailing(p: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    p = np.asarray(p, dtype=float).copy()
    while len(p) > 1 and abs(p[-1]) <= tol * np.max(np.abs(p)):
        p = p[:-1]
    return p


@dataclass(frozen=True, eq=False)
class DelayedTransferMatrix:
    """MIMO matrix of delayed continuous transfer functions.

    Attributes
    ----------
    elements : tuple of tuple of ContinuousTransferFunction
        ``elements[i][j]`` maps input ``j`` to output ``i`` (shape ny x nu).
    disturbance : tuple of tuple of ContinuousTransferFunction, optional
        Disturbance-to-output transfer functions (shape ny x nd).
    name : str
    """

    elements: tuple[tuple[ContinuousTransferFunction, ...], ...]
    disturbance: tuple[tuple[ContinuousTransferFunction, ...], ...] | None = None
    name: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        """``(ny, nu)``."""
        return len(self.elements), len(self.elements[0])

    @property
    def dc_gain(self) -> np.ndarray:
        """Static gain matrix, shape (ny, nu)."""
        return np.array([[g.dc_gain for g in row] for row in self.elements])

    def discretize(self, ts: float) -> list[list[TransferFunctionPlant]]:
        """ZOH-discretize every element.

        Returns
        -------
        list of list of TransferFunctionPlant, shape (ny, nu)
        """
        return [[g.discretize(ts) for g in row] for row in self.elements]

    def discretize_disturbance(self, ts: float) -> list[list[TransferFunctionPlant]]:
        """ZOH-discretize the disturbance channels, shape (ny, nd)."""
        if self.disturbance is None:
            raise ValueError("No disturbance model defined.")
        return [[g.discretize(ts) for g in row] for row in self.disturbance]

    def to_state_space(self, ts: float, minimal: bool = True) -> StateSpacePlant:
        """Discrete MIMO state space (minimal realization).

        Each discretized element is realized in controllable canonical form
        with its integer delay absorbed as poles at ``z = 0``; the stacked
        realization is then reduced with :func:`minimal_realization` when
        ``minimal`` is true.
        """
        disc = self.discretize(ts)
        elems = [[(p.b_full, p.a) for p in row] for row in disc]
        A, B, C, D = tf_matrix_to_ss(elems)
        if minimal:
            A, B, C, D = minimal_realization(A, B, C, D)
        return StateSpacePlant(A, B, C, D, ts, name=self.name)


@dataclass(frozen=True, eq=False)
class CstrParameters:
    """Dimensionless exothermic CSTR.

    Attributes
    ----------
    damkohler : float
        Damkohler number ``Da``.
    gamma : float
        Dimensionless activation energy ``Gamma``.
    heat_of_reaction : float
        Dimensionless heat of reaction ``B``.
    heat_transfer : float
        Heat-transfer coefficient ``Beta``.
    ts : float
        Euler step / sampling period [s].
    """

    damkohler: float = 0.072
    gamma: float = 0.072
    heat_of_reaction: float = 8.0
    heat_transfer: float = 0.3
    ts: float = 0.1


# ---------------------------------------------------------------------------
# Plant constructors
# ---------------------------------------------------------------------------
def servo_motor_raj() -> TransferFunctionPlant:
    """Identified second-order laboratory rig model ("RAJ v2").

    ``G(z) = (b0 z + b1) / (z^2 + a1 z + a2)``, ``Ts = 0.05`` s; use
    :meth:`TransferFunctionPlant.to_state_space` for a state-space realization.
    """
    return TransferFunctionPlant(
        a=[1.000000000000000, -1.707860804688576, 0.708454867576883],
        b=[-0.002359481853184, 0.024182470989629],
        ts=0.05,
        nk=1,
        name="servo_motor_raj",
    )


def servo_motor_rajg() -> TransferFunctionPlant:
    """Identified laboratory rig ARMAX model ("RAJG", integrating-like pole near 1).

    ``Ts = 0.05`` s; noise polynomial ``C(q^-1) = 1 - 0.7344 q^-1 + 0.3763 q^-2``.
    """
    return TransferFunctionPlant(
        a=[1.000000000000000, -1.393514393830904, 0.393514393830905],
        b=[-0.005315876258733, 0.027276618662169],
        ts=0.05,
        nk=1,
        c=[1.0, -0.7344, 0.3763],
        name="servo_motor_rajg",
    )


def drone_altitude() -> StateSpacePlant:
    """Drone altitude discrete model, ``Ts = 0.04`` s."""
    return StateSpacePlant(
        A=[[0.9634, 0.0332], [-0.9142, 0.8306]],
        B=[[0.0347], [0.8680]],
        C=[[1.0, 0.0]],
        D=[[0.0]],
        ts=0.04,
        name="drone_altitude",
    )


def electronic_board_mimo(variant: int = 1) -> StateSpacePlant:
    """2x2 electronic board ("plaquinha") identified models, ``Ts = 0.3`` s.

    Three identified variants of the same board.

    Parameters
    ----------
    variant : {1, 2, 3}
    """
    if variant == 1:
        A = [
            [0.8749, -0.0750, -0.3543, 0.2446],
            [-0.0402, 0.8725, -0.3154, -0.3221],
            [0.1201, 0.1259, 0.8838, -0.0150],
            [-0.0367, 0.0529, 0.0057, 0.9753],
        ]
        B = [[-0.0300, -0.2107], [0.0878, -0.1575], [-0.0367, 0.6044], [-0.2201, -0.0301]]
        C = [
            [-0.1958, 0.2433, 0.0026, 0.1215],
            [-0.2838, -0.1994, -0.1505, 0.0039],
        ]
        D = [[-0.0043, -0.0085], [0.0001, -0.0005]]
    elif variant == 2:
        A = [
            [1.133200860586127, -1.525380603997092, 1.965507467746352, 0.175121356457251],
            [-1.445755559962677, 1.049114221755001, 0.668838689727442, 1.858494314419312],
            [-1.178677495812213, 0.276050980958070, 1.228145845360156, 1.459038230268082],
            [0.600425291432320, -1.284304560450916, 1.400946960809218, 0.514399877481985],
        ]
        B = [
            [0.025084691686247, 0.071523743188806],
            [0.091857531269632, -0.053507104655609],
            [0.134634841300172, 0.002866283089593],
            [0.089042563929904, 0.030863639720469],
        ]
        C = [
            [-0.039716579388816, 0.069667182295804, -0.078854492898814, 0.055175389967154],
            [0.126005141712626, 0.070837464248347, -0.108353537448751, -0.153193889105289],
        ]
        D = [[-0.0043, -0.0085], [0.0001, -0.0005]]
    elif variant == 3:
        A = [
            [1.106482904031239, -1.468478297738037, 1.705570901917891, 0.115628692898545],
            [-1.376175272043804, 0.820861705288331, 0.628632492048269, 1.718146365494365],
            [-1.298315410240969, 0.196081714619043, 1.159209249839356, 1.507865682209287],
            [0.512111838350406, -1.283131056954889, 1.351298558487851, 0.613345861911804],
        ]
        B = [
            [-0.007025166194932, 0.147534247179471],
            [-0.042712876300739, -0.107089214007218],
            [-0.072000866969060, 0.002813599327581],
            [-0.050784105371209, 0.061745608734993],
        ]
        C = [
            [-0.029974061655317, -0.056007709284417, -0.089570307959850, -0.055921744430851],
            [0.273182227164649, -0.279311417006241, 0.190019597057410, 0.042958745713117],
        ]
        D = [
            [-0.007891218357081, 0.000669962599970],
            [-0.000972079246648, 0.002024281585146],
        ]
    else:
        raise ValueError("variant must be 1, 2 or 3.")
    return StateSpacePlant(A, B, C, D, ts=0.3, name=f"electronic_board_mimo_v{variant}")


def _fopdt(gain: float, tau: float, delay: float, name: str = "") -> ContinuousTransferFunction:
    return ContinuousTransferFunction(num=[gain], den=[tau, 1.0], delay=delay, name=name)


def wood_berry_column() -> DelayedTransferMatrix:
    """Wood--Berry binary distillation column (Wood & Berry, 1973).

    .. math::
        G(s) = \\begin{bmatrix}
        \\frac{12.8 e^{-s}}{16.7 s + 1} & \\frac{-18.9 e^{-3s}}{21 s + 1} \\\\
        \\frac{6.6 e^{-7s}}{10.9 s + 1} & \\frac{-19.4 e^{-3s}}{14.4 s + 1}
        \\end{bmatrix},\\quad
        G_d(s) = \\begin{bmatrix}
        \\frac{-3.8 e^{-8s}}{14.9 s + 1} \\\\ \\frac{4.9 e^{-3s}}{13.2 s + 1}
        \\end{bmatrix}

    Time constants and delays are in minutes; ``Ts = 1`` min is a typical
    sampling period. Discretize with :meth:`DelayedTransferMatrix.discretize`
    or :meth:`DelayedTransferMatrix.to_state_space`.
    """
    return DelayedTransferMatrix(
        elements=(
            (_fopdt(12.8, 16.7, 1.0), _fopdt(-18.9, 21.0, 3.0)),
            (_fopdt(6.6, 10.9, 7.0), _fopdt(-19.4, 14.4, 3.0)),
        ),
        disturbance=((_fopdt(-3.8, 14.9, 8.0),), (_fopdt(4.9, 13.2, 3.0),)),
        name="wood_berry_column",
    )


def shell_heavy_oil_fractionator() -> DelayedTransferMatrix:
    """Shell heavy-oil fractionator, 2x3 subset (Prett & Morari, 1987).

    Elements (gain, time constant, delay):
    ``G11 = 4.05 e^{-81s}/(50s+1)``, ``G12 = 1.77 e^{-84s}/(60s+1)``,
    ``G13 = 5.88 e^{-81s}/(50s+1)``, ``G21 = 5.39 e^{-54s}/(50s+1)``,
    ``G22 = 5.72 e^{-42s}/(60s+1)``, ``G23 = 6.90 e^{-45s}/(40s+1)``.


    """
    return DelayedTransferMatrix(
        elements=(
            (_fopdt(4.05, 50.0, 81.0), _fopdt(1.77, 60.0, 84.0), _fopdt(5.88, 50.0, 81.0)),
            (_fopdt(5.39, 50.0, 54.0), _fopdt(5.72, 60.0, 42.0), _fopdt(6.90, 40.0, 45.0)),
        ),
        name="shell_heavy_oil_fractionator",
    )


def coupled_loops_2dof() -> StateSpacePlant:
    """Two coupled loops (2x2) identified model, ``Ts = 0.05`` s."""
    return StateSpacePlant(
        A=[
            [1.6281, -1.6334, 0.4433, 0.2155],
            [0.1884, 0.5132, 0.1324, 0.0661],
            [-0.5482, 1.7130, 0.4156, 0.2198],
            [-0.3385, 0.1674, 0.1795, -0.0160],
        ],
        B=[[0.0484, 0.3549], [0.0678, -0.1449], [0.0990, -0.1378], [0.0292, -0.0480]],
        C=[[-0.0617, 0.3811, -0.0348, 0.0470], [0.1272, -0.3033, 0.0991, 0.0467]],
        D=[[-0.4231, 1.9010], [-0.1218, 0.5580]],
        ts=0.05,
        name="coupled_loops_2dof",
    )


def quanser_2dof_continuous() -> ContinuousStateSpace:
    """Quanser 2-DOF helicopter "normal" model (continuous time).

    These matrices are *continuous-time* (two integrators, poles at 0, 0,
    -9.2751, -3.4955); they must be discretized before use in a discrete
    design. Use :func:`quanser_2dof` for the ZOH-discretized version.
    """
    return ContinuousStateSpace(
        A=[[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, -9.2751, 0], [0, 0, 0, -3.4955]],
        B=[[0, 0], [0, 0], [2.3667, 0.0790], [0.2410, 0.7913]],
        C=[[1, 0, 0, 0], [0, 1, 0, 0]],
        D=[[0, 0], [0, 0]],
        name="quanser_2dof",
    )


def quanser_2dof(ts: float = 0.05) -> StateSpacePlant:
    """ZOH discretization of :func:`quanser_2dof_continuous`, default ``Ts = 0.05`` s."""
    return quanser_2dof_continuous().discretize(ts)


def quanser_2dof_discrete_alternative() -> StateSpacePlant:
    """Alternative identified discrete Quanser 2-DOF model.

    ``D`` is zero.
    ``Ts = 0.05`` s.
    """
    return StateSpacePlant(
        A=[
            [1.5667, -0.5685, 0, 0],
            [1.0000, 0, 0, 0],
            [0, 0, 0.6623, 0.6589],
            [0, 0, 0.5000, 0],
        ],
        B=[[0.2500, 0], [0, 0], [0, 0.5000], [0, 0]],
        C=[[0.1178, -0.1151, 0.0531, -0.1135], [-0.0206, 0.1046, 0.1542, -0.3316]],
        D=[[0, 0], [0, 0]],
        ts=0.05,
        name="quanser_2dof_discrete_alternative",
    )


def ball_and_beam(ts: float = 0.05) -> tuple[ContinuousStateSpace, StateSpacePlant]:
    """Ball and beam, motor at the beam end.

    Parameters ``m = 0.005``, ``R = 0.8``, ``g = -9.8`` (sign convention of the
    beam angle), ``L = 3``, ``d = 0.12``, ``J = 9.99e-6``;
    ``H = -m g / (J/R^2 + m)`` and

    ``A = [[0,1,0,0],[0,0,H,0],[0,0,0,1],[0,0,0,0]]``, ``B = [0,0,0,1]^T``,
    ``C = [1,0,0,0]``, ``D = 0``.

    ``Ts = 0.05`` s by default, as for the other rigs.

    Returns
    -------
    continuous : ContinuousStateSpace
    discrete : StateSpacePlant
        ZOH discretization with period ``ts``.
    """
    m, R, g, J = 0.0050, 0.8, -9.8, 9.99e-6
    H = -m * g / (J / (R**2) + m)
    cont = ContinuousStateSpace(
        A=[[0, 1, 0, 0], [0, 0, H, 0], [0, 0, 0, 1], [0, 0, 0, 0]],
        B=[[0], [0], [0], [1]],
        C=[[1, 0, 0, 0]],
        D=[[0]],
        name="ball_and_beam",
    )
    return cont, cont.discretize(ts)


def inverted_pendulum_cart(
    M: float = 0.5, m: float = 0.1, l: float = 0.7, g: float = 9.8, ts: float = 0.05
) -> tuple[ContinuousStateSpace, StateSpacePlant]:
    """Linearized inverted pendulum on a cart (frictionless).

    State ``[p, dp/dt, theta, dtheta/dt]``, input force, outputs ``p, theta``.
    Upright linearization: ``A[3, 2] = (m + M) g / (M l)`` and
    ``B[3] = -1 / (M l)`` (Ogata, 2010). With the defaults ``A[3, 2] = 16.8``
    and ``B[3] = -2.857``.

    Returns
    -------
    continuous : ContinuousStateSpace
    discrete : StateSpacePlant
        ZOH discretization (default ``Ts = 0.05`` s).
    """
    cont = ContinuousStateSpace(
        A=[
            [0, 1, 0, 0],
            [0, 0, -(m * g) / M, 0],
            [0, 0, 0, 1],
            [0, 0, (m + M) * g / (M * l), 0],
        ],
        B=[[0], [1 / M], [0], [-1 / (M * l)]],
        C=[[1, 0, 0, 0], [0, 0, 1, 0]],
        D=[[0], [0]],
        name="inverted_pendulum_cart",
    )
    return cont, cont.discretize(ts)


def cart_pendulum_rhs(
    x: np.ndarray,
    u: float,
    M: float = 0.5,
    m: float = 0.1,
    l: float = 0.7,
    g: float = 9.8,
) -> np.ndarray:
    """Right-hand side of the nonlinear cart-pendulum (frictionless, point mass).

    State ``[p, dp/dt, theta, dtheta/dt]`` with ``theta`` measured from the
    upright position (``theta = pi`` hangs at rest), input ``u`` the force on
    the cart:

    ``(M + m) p'' + m l theta'' cos(theta) - m l theta'^2 sin(theta) = u``
    ``l theta'' + p'' cos(theta) = g sin(theta)``

    Its Jacobian at the upright equilibrium is the model of
    :func:`inverted_pendulum_cart`, which has the same default parameters.

    Parameters
    ----------
    x : np.ndarray, shape (4,)
        Real or complex (complex values allow complex-step differentiation).
    u : float
        Force [N].

    Returns
    -------
    dx : np.ndarray, shape (4,)
    """
    _, v, theta, w = x
    s, c = np.sin(theta), np.cos(theta)
    accel = (u + m * l * w * w * s - m * g * s * c) / (M + m * s * s)
    return np.array([v, accel, w, (g * s - accel * c) / l])


def inverted_pendulum_cart_friction(
    M: float = 0.5,
    m: float = 0.1,
    l: float = 0.7,
    g: float = 9.8,
    d: float = 1.0,
    ts: float = 0.05,
) -> tuple[ContinuousStateSpace, StateSpacePlant]:
    """Inverted pendulum on a cart with cart friction ``d``.

    Upright linearization of ``dv/dt = (F - d v - m g theta) / M``,
    ``dw/dt = ((M + m) g theta - F + d v) / (M l)`` (Ogata, 2010); with
    ``d = 0`` it reduces to :func:`inverted_pendulum_cart`. The upright
    equilibrium is unstable (one positive real eigenvalue).

    Returns
    -------
    continuous : ContinuousStateSpace
    discrete : StateSpacePlant
    """
    cont = ContinuousStateSpace(
        A=[
            [0, 1, 0, 0],
            [0, -d / M, -g * m / M, 0],
            [0, 0, 0, 1],
            [0, d / (l * M), g * (M + m) / (l * M), 0],
        ],
        B=[[0], [1 / M], [0], [-1 / (l * M)]],
        C=[[1, 0, 0, 0], [0, 0, 1, 0]],
        D=[[0], [0]],
        name="inverted_pendulum_cart_friction",
    )
    return cont, cont.discretize(ts)


def cstr_narx() -> CstrParameters:
    """Exothermic CSTR benchmark parameters (``Da = Gamma = 0.072, B = 8, Beta = 0.3, Ts = 0.1``)."""
    return CstrParameters()


def cstr_narx_input(n_samples: int = 1200) -> np.ndarray:
    """Multilevel open-loop test input for the CSTR.

    ``u = 1, 2, 4, 0, -1`` on samples ``[0, 300)``, ``[300, 600)``,
    ``[600, 900)``, ``[900, 1100)`` and ``[1100, n_samples)``.

    Returns
    -------
    u : np.ndarray, shape (n_samples,)
    """
    u = np.zeros(n_samples)
    u[0:300] = 1.0
    u[300:600] = 2.0
    u[600:900] = 4.0
    u[900:1100] = 0.0
    u[1100:] = -1.0
    return u


def simulate_cstr(
    u: np.ndarray,
    params: CstrParameters | None = None,
    x0: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-Euler CSTR recursion (``y = x2``, temperature).

    .. math::
        \\begin{aligned}
        E_k &= \\exp\\!\\big(x_2(k-1) / (1 + x_2(k-1)/\\Gamma)\\big)\\\\
        x_1(k) &= x_1(k-1) + T_s\\big(-x_1(k-1) + D_a (1 - x_1(k-1)) E_k\\big)\\\\
        x_2(k) &= x_2(k-1) - T_s x_2(k-1)(1+\\beta)
                 + T_s\\big(B D_a (1 - x_1(k-1)) E_k + \\beta u(k-1)\\big)
        \\end{aligned}

    Parameters
    ----------
    u : np.ndarray, shape (N,)
    params : CstrParameters, optional
        Defaults to :func:`cstr_narx`.
    x0 : tuple of float
        Initial state ``(x1(0), x2(0))`` (zeros: ``y(0) = 0``).

    Returns
    -------
    y : np.ndarray, shape (N,)
        Output ``x2``.
    x : np.ndarray, shape (N, 2)
        States ``[x1, x2]``.
    """
    p = params if params is not None else cstr_narx()
    u = np.asarray(u, dtype=float).ravel()
    n = u.size
    x = np.zeros((n, 2))
    x[0] = x0
    for k in range(1, n):
        x1, x2 = x[k - 1]
        e_k = np.exp(x2 / (1.0 + x2 / p.gamma))
        x[k, 0] = x1 + p.ts * (-x1 + p.damkohler * (1.0 - x1) * e_k)
        x[k, 1] = (
            x2
            - p.ts * x2 * (1.0 + p.heat_transfer)
            + p.ts * (p.heat_of_reaction * p.damkohler * (1.0 - x1) * e_k + p.heat_transfer * u[k - 1])
        )
    y = x[:, 1].copy()
    return y, x


_FOPDT_VARIANTS: dict[str, tuple[list[float], list[float], float]] = {
    # 15 (s + 2.5) / ((s+1)(s+3)^2(s+5))
    "default": (
        [15.0, 37.5],
        list(np.polymul(np.polymul([1.0, 1.0], np.polymul([1.0, 3.0], [1.0, 3.0])), [1.0, 5.0])),
        0.0,
    ),
    # 1 / ((s+1)(0.1 s+1)) e^{-s}
    "second_order_lag_delay": ([1.0], list(np.polymul([1.0, 1.0], [0.1, 1.0])), 1.0),
    # 2 / (s^2 + 2*0.2*3 s + 9) e^{-s}
    "underdamped_delay": ([2.0], [1.0, 2 * 0.2 * 3, 9.0], 1.0),
    # 2 / ((6s+1)(4s+1)(2s+1)) e^{-s}
    "third_order_lag_delay": ([2.0], list(np.polymul(np.polymul([6.0, 1.0], [4.0, 1.0]), [2.0, 1.0])), 1.0),
    # 2 / ((6s+1)(4s+1)(2s+1))
    "third_order_lag": ([2.0], list(np.polymul(np.polymul([6.0, 1.0], [4.0, 1.0]), [2.0, 1.0])), 0.0),
}


def fopdt_test_plant(variant: str = "default") -> ContinuousTransferFunction:
    """Continuous test plants for step-response (FOPDT/SOPDT) identification.

    Parameters
    ----------
    variant : str
        ``"default"`` -- ``15 (s+2.5) / ((s+1)(s+3)^2(s+5))``;
        alternatives: ``"second_order_lag_delay"``
        (``e^{-s}/((s+1)(0.1s+1))``), ``"underdamped_delay"``
        (``2 e^{-s}/(s^2+1.2s+9)``), ``"third_order_lag_delay"``
        (``2 e^{-s}/((6s+1)(4s+1)(2s+1))``), ``"third_order_lag"`` (same,
        no delay).
    """
    if variant not in _FOPDT_VARIANTS:
        raise ValueError(f"variant must be one of {sorted(_FOPDT_VARIANTS)}.")
    num, den, delay = _FOPDT_VARIANTS[variant]
    return ContinuousTransferFunction(num=num, den=den, delay=delay, name=f"fopdt_test_{variant}")


def armax_pulse_test_plant() -> TransferFunctionPlant:
    """ARMAX model used for the pulse test, ``Ts = 0.01`` s.

    ``y(k) = -a1 y(k-1) - a2 y(k-2) + b0 u(k-1) + b1 u(k-2) + C(q^-1) e(k)``,
    ``C(q^-1) = 1 - 0.2497 q^-1 + 0.0151 q^-2``. Pulse input:
    ``step_sequence(60, [(20, 5), (30, 0)])``.
    """
    return TransferFunctionPlant(
        a=[1.0, -1.532625442703579, 0.532678866672802],
        b=[0.001483489659956, 0.038737494593873],
        ts=0.01,
        nk=1,
        c=[1.0, -0.2497, 0.0151],
        name="armax_pulse_test_plant",
    )


def laguerre_demo_plant() -> TransferFunctionPlant:
    """Second-order example plant for Laguerre modelling (after Wang, 2009).

    ``G(z) = (z - 0.1) / ((z - 0.8)(z - 0.9)) = (q^-1 - 0.1 q^-2) / (1 - 1.7 q^-1 + 0.72 q^-2)``
    Only its impulse response is used, so ``ts = 1`` (time in samples).
    """
    return TransferFunctionPlant(
        a=np.convolve([1.0, -0.8], [1.0, -0.9]),
        b=[1.0, -0.1],
        ts=1.0,
        nk=1,
        name="laguerre_demo_plant",
    )


def integrating_servo_plant() -> TransferFunctionPlant:
    """Identified second-order model with an integrator (servo benchmark), ``Ts = 0.02`` s.

    ``A(q^-1) = (1 - q^-1)(1 - 0.4662 q^-1) = 1 - 1.4662 q^-1 + 0.4662 q^-2``,
    ``B(q^-1) = 0.006341 + 0.01433 q^-1`` (``nk = 1``, zero at ``z = -2.26``),
    noise polynomial ``C(q^-1) = 1 - 0.2497 q^-1 + 0.0151 q^-2``.
    """
    return TransferFunctionPlant(
        a=[1.0, -1.4662, 0.4662],
        b=[0.006341, 0.01433],
        ts=0.02,
        nk=1,
        c=[1.0, -0.2497, 0.0151],
        name="integrating_servo_plant",
    )


def underdamped_second_order_plant() -> ContinuousTransferFunction:
    """Underdamped second-order test plant ``G(s) = 4 / (s^2 + 1.2 s + 4)``.

    Unit static gain, ``omega_n = 2`` rad/s, ``zeta = 0.3``; discretize with
    :meth:`ContinuousTransferFunction.discretize` (``Ts = 0.05`` s in the PID notebooks).
    """
    return ContinuousTransferFunction(num=[4.0], den=[1.0, 1.2, 4.0], name="underdamped_second_order_plant")


# ---------------------------------------------------------------------------
# Propofol anesthesia (nonlinear patient model)
# ---------------------------------------------------------------------------
@dataclass
class PropofolPatient:
    """Effect of a propofol infusion on the WAV_CNS depth-of-hypnosis index.

    FOPTD structure of van Heusden et al. (2013), Fig. 1(b), followed by the
    monitor trending filter of the same paper:

    ``u --> k/(s + k) e^{-T_d s} --> E_LTI --> Hill --> E --> 1/(tau_m s + 1)^2 --> WAV``

    with the Hill function ``E = E0 - E0 E_LTI^gamma / (E50^gamma + E_LTI^gamma)``.
    ``u`` and ``E_LTI`` are in ug/kg/min, ``E`` and ``WAV`` in index units
    (about 90 awake, 40-60 general anesthesia). Simulated with step ``dt`` and
    the input held constant over each step (exact for the linear blocks).

    Parameters
    ----------
    e0, td_s, k_per_min, e50, gamma : float
        Table I parameters (``T_d`` in seconds, ``k`` in 1/min).
    dt : float, default 1.0
        Internal step [s]; the delay is rounded to a multiple of it.
    monitor_tau : float, default 8.0
        Time constant of each of the two monitor lags [s].
    """

    e0: float
    td_s: float
    k_per_min: float
    e50: float
    gamma: float
    dt: float = 1.0
    monitor_tau: float = 8.0
    _x: float = field(init=False, repr=False)
    _m: np.ndarray = field(init=False, repr=False)
    _buf: list[float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.k_per_min <= 0.0 or self.e50 <= 0.0:
            raise ValueError("k and E50 must be positive (integrating models are not supported).")
        self.reset()

    def reset(self) -> None:
        """No drug in the body: ``E_LTI = 0`` and ``WAV = E0``."""
        self._x = 0.0
        self._m = np.array([self.e0, self.e0])
        self._buf = [0.0] * int(round(self.td_s / self.dt))

    @property
    def u50(self) -> float:
        """Steady infusion [ug/kg/min] that holds ``WAV = 50``."""
        return float(self.e50 * ((self.e0 - 50.0) / 50.0) ** (1.0 / self.gamma))

    @property
    def gain_at_50(self) -> float:
        """Linearized gain ``(E0 - 50)/u50`` from ``u`` to ``100 - WAV`` (2013, footnote 7)."""
        return float((self.e0 - 50.0) / self.u50)

    def hill(self, e_lti: float) -> float:
        """Static Hill nonlinearity ``E(E_LTI)``."""
        x = max(e_lti, 0.0) ** self.gamma
        return float(self.e0 - self.e0 * x / (self.e50**self.gamma + x))

    def linear_model(self) -> ContinuousTransferFunction:
        """Linearization from ``u`` to ``100 - WAV``: ``K k/(s + k) / (tau_m s + 1)^2 e^{-T_d s}`` (time in s)."""
        k = self.k_per_min / 60.0
        den = np.convolve([1.0, k], np.convolve([self.monitor_tau, 1.0], [self.monitor_tau, 1.0]))
        return ContinuousTransferFunction(num=[self.gain_at_50 * k], den=den, delay=self.td_s, name="propofol_linear")

    def output(self) -> float:
        """Current WAV_CNS value."""
        return float(self._m[1])

    def advance(self, u: float, duration: float) -> None:
        """Hold the infusion ``u`` [ug/kg/min] for ``duration`` seconds."""
        a = np.exp(-self.k_per_min / 60.0 * self.dt)
        am = np.exp(-self.dt / self.monitor_tau)
        for _ in range(int(round(duration / self.dt))):
            if self._buf:
                self._buf.append(float(u))
                u_del = self._buf.pop(0)
            else:
                u_del = float(u)
            self._x = a * self._x + (1.0 - a) * u_del
            e = self.hill(self._x)
            m1 = am * self._m[0] + (1.0 - am) * e
            m2 = am * self._m[1] + (1.0 - am) * self._m[0]
            self._m = np.array([m1, m2])
