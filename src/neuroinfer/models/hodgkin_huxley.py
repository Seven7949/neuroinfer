"""Batched single-compartment Hodgkin-Huxley neuron model.

The parameterisation follows the reduced cortical-neuron model of Pospischil
et al. (2008) as used for simulation-based inference by Goncalves et al. (2020):
fast sodium, delayed-rectifier potassium, a slow non-inactivating potassium
(M-type) current, and a passive leak, driven by a step current injection.

All simulations are vectorised over the parameter batch: a call with ``n``
parameter sets integrates ``n`` independent neurons simultaneously with NumPy
array operations, which is what makes the 10^4-10^5 simulation budgets used by
neural posterior estimation tractable on a laptop.

Parameters (8), in the order expected by :func:`simulate`:

======  ==========  ============  ==================================
Index   Symbol      Unit          Meaning
======  ==========  ============  ==================================
0       gbar_Na     mS/cm^2       Max. sodium conductance
1       gbar_K      mS/cm^2       Max. delayed-rectifier conductance
2       g_leak      mS/cm^2       Leak conductance
3       gbar_M      mS/cm^2       Max. M-type potassium conductance
4       tau_max     ms            Max. time constant of the M current
5       V_t         mV            Spike-threshold offset of the gates
6       sigma       uA/cm^2       Intrinsic current-noise amplitude
7       E_leak      mV            Leak reversal potential
======  ==========  ============  ==================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["PARAM_NAMES", "PRIOR_BOUNDS", "HHConfig", "HHSimulator", "simulate"]

PARAM_NAMES: tuple[str, ...] = (
    "gbar_Na",
    "gbar_K",
    "g_leak",
    "gbar_M",
    "tau_max",
    "V_t",
    "sigma",
    "E_leak",
)

#: Biologically plausible prior support, after Goncalves et al. (2020), Table 1.
PRIOR_BOUNDS: dict[str, tuple[float, float]] = {
    "gbar_Na": (0.5, 80.0),
    "gbar_K": (1e-4, 15.0),
    "g_leak": (1e-4, 0.6),
    "gbar_M": (1e-4, 0.6),
    "tau_max": (50.0, 3000.0),
    "V_t": (-90.0, -40.0),
    "sigma": (1e-4, 0.15),
    "E_leak": (-100.0, -35.0),
}


@dataclass(frozen=True)
class HHConfig:
    """Numerical and stimulus settings for the Hodgkin-Huxley simulator."""

    dt: float = 0.01          # integration step (ms)
    duration: float = 120.0   # total simulated time (ms)
    stim_start: float = 10.0  # current-step onset (ms)
    stim_end: float = 110.0   # current-step offset (ms)
    i_inj: float = 5.0        # injected current density during the step (uA/cm^2)
    v_init: float = -70.0     # initial membrane potential (mV)
    c_m: float = 1.0          # specific membrane capacitance (uF/cm^2)
    e_na: float = 53.0        # sodium reversal potential (mV)
    e_k: float = -107.0       # potassium reversal potential (mV)
    spike_threshold: float = -10.0  # upward crossing used for spike detection (mV)

    @property
    def n_steps(self) -> int:
        """Number of integration steps in a run."""
        return round(self.duration / self.dt)

    @property
    def time(self) -> np.ndarray:
        """Time axis of a run, in milliseconds."""
        return np.arange(self.n_steps) * self.dt


def _exprel(x: np.ndarray) -> np.ndarray:
    """Numerically stable ``(exp(x) - 1) / x``.

    The Pospischil rate functions contain removable singularities of the form
    ``x / (exp(x) - 1)``. Evaluating them naively produces 0/0 at the singular
    voltage; the series expansion is used in a small neighbourhood instead.
    """
    out = np.empty_like(x)
    small = np.abs(x) < 1e-6
    out[small] = 1.0 + x[small] / 2.0 + x[small] ** 2 / 6.0
    xl = x[~small]
    out[~small] = np.expm1(xl) / xl
    return out


class HHSimulator:
    """Vectorised Hodgkin-Huxley simulator.

    Example
    -------
    >>> sim = HHSimulator()
    >>> theta = np.array([[50.0, 5.0, 0.1, 0.07, 1000.0, -60.0, 0.01, -70.0]])
    >>> trace = sim.run(theta)
    >>> trace.shape[0]
    1
    """

    def __init__(self, config: HHConfig | None = None, seed: int | None = None) -> None:
        self.config = config or HHConfig()
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    # core integration
    # ------------------------------------------------------------------ #
    def run(self, theta: np.ndarray) -> np.ndarray:
        """Integrate the model for a batch of parameter sets.

        Parameters
        ----------
        theta
            Array of shape ``(n_sims, 8)`` in the order given by
            :data:`PARAM_NAMES`.

        Returns
        -------
        np.ndarray
            Membrane-potential traces of shape ``(n_sims, n_steps)`` in mV.
        """
        theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        if theta.shape[1] != len(PARAM_NAMES):
            raise ValueError(
                f"expected {len(PARAM_NAMES)} parameters, received {theta.shape[1]}"
            )

        cfg = self.config
        n_sims = theta.shape[0]
        n_steps = cfg.n_steps
        dt = cfg.dt

        gbar_na, gbar_k, g_leak, gbar_m, tau_max, v_t, sigma, e_leak = (
            theta[:, i] for i in range(8)
        )

        # Stimulus waveform (shared across the batch).
        stim = np.zeros(n_steps)
        i0, i1 = int(cfg.stim_start / dt), int(cfg.stim_end / dt)
        stim[i0:i1] = cfg.i_inj

        v = np.full(n_sims, cfg.v_init)
        # Gating variables start at their steady-state values for v_init.
        m = self._x_inf(*self._rates_m(v, v_t))
        h = self._x_inf(*self._rates_h(v, v_t))
        n = self._x_inf(*self._rates_n(v, v_t))
        p = 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))

        out = np.empty((n_sims, n_steps), dtype=np.float32)
        noise = self._rng.standard_normal((n_sims, n_steps)) * (sigma / np.sqrt(dt))[:, None]

        for t in range(n_steps):
            a_m, b_m = self._rates_m(v, v_t)
            a_h, b_h = self._rates_h(v, v_t)
            a_n, b_n = self._rates_n(v, v_t)

            # Exponential-Euler update for the gates: unconditionally stable and
            # keeps every gate inside [0, 1] regardless of dt.
            m = self._step_gate(m, a_m, b_m, dt)
            h = self._step_gate(h, a_h, b_h, dt)
            n = self._step_gate(n, a_n, b_n, dt)

            p_inf = 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))
            tau_p = tau_max / (
                3.3 * np.exp((v + 35.0) / 20.0) + np.exp(-(v + 35.0) / 20.0)
            )
            p = p_inf + (p - p_inf) * np.exp(-dt / np.maximum(tau_p, dt))

            i_na = gbar_na * (m**3) * h * (v - cfg.e_na)
            i_k = gbar_k * (n**4) * (v - cfg.e_k)
            i_m = gbar_m * p * (v - cfg.e_k)
            i_l = g_leak * (v - e_leak)

            dv = (stim[t] + noise[:, t] - i_na - i_k - i_m - i_l) / cfg.c_m
            v = v + dt * dv
            # Guard against blow-up for extreme prior draws.
            v = np.clip(v, -150.0, 100.0)
            out[:, t] = v

        return out

    # ------------------------------------------------------------------ #
    # gating kinetics (Pospischil et al., 2008)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _step_gate(x: np.ndarray, alpha: np.ndarray, beta: np.ndarray, dt: float) -> np.ndarray:
        tau = 1.0 / np.maximum(alpha + beta, 1e-12)
        x_inf = alpha * tau
        return x_inf + (x - x_inf) * np.exp(-dt / tau)

    @staticmethod
    def _x_inf(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
        return alpha / np.maximum(alpha + beta, 1e-12)

    @staticmethod
    def _rates_m(v: np.ndarray, v_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x1 = -(v - v_t - 13.0) / 4.0
        alpha = 0.32 * 4.0 / _exprel(x1)
        x2 = (v - v_t - 40.0) / 5.0
        beta = 0.28 * 5.0 / _exprel(x2)
        return alpha, beta

    @staticmethod
    def _rates_h(v: np.ndarray, v_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        alpha = 0.128 * np.exp(-(v - v_t - 17.0) / 18.0)
        beta = 4.0 / (1.0 + np.exp(-(v - v_t - 40.0) / 5.0))
        return alpha, beta

    @staticmethod
    def _rates_n(v: np.ndarray, v_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x1 = -(v - v_t - 15.0) / 5.0
        alpha = 0.032 * 5.0 / _exprel(x1)
        beta = 0.5 * np.exp(-(v - v_t - 10.0) / 40.0)
        return alpha, beta


def simulate(theta: np.ndarray, config: HHConfig | None = None, seed: int | None = None) -> np.ndarray:
    """Functional entry point mirroring :meth:`HHSimulator.run`."""
    return HHSimulator(config=config, seed=seed).run(theta)
