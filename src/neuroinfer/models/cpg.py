"""Two-cell half-centre central pattern generator (CPG).

A half-centre oscillator is the canonical minimal CPG: two tonically excitable
neurons coupled by reciprocal inhibition, which alternate in bursts even though
neither neuron bursts in isolation. The implementation here follows the
rhythm-generating motif studied extensively in the crustacean stomatogastric
system (Marder & Bucher, 2001; Prinz et al., 2004): each cell carries fast
spiking currents, a hyperpolarisation-activated inward current ``I_h`` that
provides the post-inhibitory rebound, an M-type potassium current that supplies
the spike-frequency adaptation needed to terminate a burst, and a passive leak;
the two cells inhibit one another through graded synapses.

The model is deliberately degenerate - many conductance combinations produce
very similar rhythms - which makes it a useful stress test for posterior
inference: a well-calibrated posterior should reveal that degeneracy rather
than collapse onto a single point estimate.

Parameters (7), in the order expected by :func:`simulate`:

======  ==========  ============  ===========================================
Index   Symbol      Unit          Meaning
======  ==========  ============  ===========================================
0       gbar_Na     mS/cm^2       Max. sodium conductance (both cells)
1       gbar_K      mS/cm^2       Max. potassium conductance (both cells)
2       g_leak      mS/cm^2       Leak conductance
3       gbar_h      mS/cm^2       Max. h-current conductance (rebound)
4       gbar_M      mS/cm^2       Max. M-type (adaptation) conductance
5       g_syn       mS/cm^2       Reciprocal inhibitory synaptic conductance
6       tau_syn     ms            Synaptic activation time constant
======  ==========  ============  ===========================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hodgkin_huxley import HHSimulator

__all__ = ["PARAM_NAMES", "PRIOR_BOUNDS", "CPGConfig", "CPGSimulator", "simulate"]

PARAM_NAMES: tuple[str, ...] = (
    "gbar_Na",
    "gbar_K",
    "g_leak",
    "gbar_h",
    "gbar_M",
    "g_syn",
    "tau_syn",
)

#: Prior support centred on the rhythm-generating regime. Roughly a quarter of
#: prior draws produce alternating bursts; the remainder are silent, tonic or
#: winner-take-all, so the prior genuinely spans regime boundaries.
PRIOR_BOUNDS: dict[str, tuple[float, float]] = {
    "gbar_Na": (20.0, 120.0),
    "gbar_K": (2.0, 40.0),
    "g_leak": (0.01, 0.5),
    "gbar_h": (0.2, 1.5),
    "gbar_M": (0.05, 0.8),
    "g_syn": (1.0, 8.0),
    "tau_syn": (20.0, 120.0),
}


@dataclass(frozen=True)
class CPGConfig:
    """Numerical and stimulus settings for the half-centre oscillator."""

    dt: float = 0.05            # integration step (ms)
    duration: float = 3000.0    # total simulated time (ms)
    downsample: int = 4         # store every k-th sample (0.2 ms at default dt)
    i_inj: float = 12.0         # constant drive to both cells (uA/cm^2)
    v_init: tuple[float, float] = (-65.0, -60.0)  # asymmetric start breaks symmetry
    c_m: float = 1.0
    e_na: float = 53.0
    e_k: float = -107.0
    e_leak: float = -65.0
    e_h: float = -20.0          # h-current reversal potential (mV)
    e_syn: float = -80.0        # inhibitory synaptic reversal potential (mV)
    v_half_syn: float = -45.0   # half-activation of the graded synapse (mV)
    k_syn: float = 5.0          # slope of the synaptic activation curve (mV)
    v_t: float = -60.0          # fixed gate threshold offset
    tau_max_m: float = 1000.0   # max. time constant of the M current (ms)
    spike_threshold: float = -10.0
    transient: float = 500.0    # discarded start-up time (ms)

    @property
    def n_steps(self) -> int:
        """Number of integration steps in a run."""
        return round(self.duration / self.dt)

    @property
    def dt_stored(self) -> float:
        """Time step of the returned traces, after downsampling."""
        return self.dt * self.downsample


class CPGSimulator:
    """Vectorised two-cell half-centre oscillator."""

    def __init__(self, config: CPGConfig | None = None, seed: int | None = None) -> None:
        self.config = config or CPGConfig()
        self._rng = np.random.default_rng(seed)

    def run(self, theta: np.ndarray) -> np.ndarray:
        """Integrate the half-centre for a batch of parameter sets.

        Returns
        -------
        np.ndarray
            Array of shape ``(n_sims, 2, n_stored)`` holding the membrane
            potential of both cells, after the start-up transient has been
            discarded.
        """
        theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        if theta.shape[1] != len(PARAM_NAMES):
            raise ValueError(
                f"expected {len(PARAM_NAMES)} parameters, received {theta.shape[1]}"
            )

        cfg = self.config
        n_sims = theta.shape[0]
        dt = cfg.dt
        gbar_na, gbar_k, g_leak, gbar_h, gbar_m, g_syn, tau_syn = (
            theta[:, i] for i in range(7)
        )

        # State: axis 0 = batch, axis 1 = cell index.
        v = np.tile(np.asarray(cfg.v_init), (n_sims, 1))
        v_t = np.full((n_sims, 2), cfg.v_t)
        a_m, b_m = HHSimulator._rates_m(v, v_t)
        a_h, b_h = HHSimulator._rates_h(v, v_t)
        a_n, b_n = HHSimulator._rates_n(v, v_t)
        m = HHSimulator._x_inf(a_m, b_m)
        h = HHSimulator._x_inf(a_h, b_h)
        n = HHSimulator._x_inf(a_n, b_n)
        r = self._h_inf(v)                      # h-current activation
        p = np.zeros((n_sims, 2))               # M-current activation
        s = np.zeros((n_sims, 2))               # synaptic activation

        gna = gbar_na[:, None]
        gk = gbar_k[:, None]
        gl = g_leak[:, None]
        gh = gbar_h[:, None]
        gm = gbar_m[:, None]
        gs = g_syn[:, None]
        ts = np.maximum(tau_syn[:, None], dt)

        n_stored = cfg.n_steps // cfg.downsample
        out = np.empty((n_sims, 2, n_stored), dtype=np.float32)

        store = 0
        for t in range(cfg.n_steps):
            a_m, b_m = HHSimulator._rates_m(v, v_t)
            a_h, b_h = HHSimulator._rates_h(v, v_t)
            a_n, b_n = HHSimulator._rates_n(v, v_t)
            m = HHSimulator._step_gate(m, a_m, b_m, dt)
            h = HHSimulator._step_gate(h, a_h, b_h, dt)
            n = HHSimulator._step_gate(n, a_n, b_n, dt)

            # h-current: slow, voltage dependent activation.
            r_inf = self._h_inf(v)
            tau_r = self._h_tau(v)
            r = r_inf + (r - r_inf) * np.exp(-dt / tau_r)

            # M-type adaptation: builds up during a burst and terminates it.
            p_inf = 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))
            tau_p = cfg.tau_max_m / (
                3.3 * np.exp((v + 35.0) / 20.0) + np.exp(-(v + 35.0) / 20.0)
            )
            p = p_inf + (p - p_inf) * np.exp(-dt / np.maximum(tau_p, dt))

            # Graded reciprocal inhibition: cell 0 is inhibited by cell 1.
            s_inf = 1.0 / (1.0 + np.exp(-(v - cfg.v_half_syn) / cfg.k_syn))
            s = s_inf + (s - s_inf) * np.exp(-dt / ts)
            s_pre = s[:, ::-1]  # swap the two cells

            i_na = gna * (m**3) * h * (v - cfg.e_na)
            i_k = gk * (n**4) * (v - cfg.e_k)
            i_h = gh * r * (v - cfg.e_h)
            i_m = gm * p * (v - cfg.e_k)
            i_l = gl * (v - cfg.e_leak)
            i_syn = gs * s_pre * (v - cfg.e_syn)

            dv = (cfg.i_inj - i_na - i_k - i_h - i_m - i_l - i_syn) / cfg.c_m
            v = np.clip(v + dt * dv, -150.0, 100.0)

            if (t + 1) % cfg.downsample == 0 and store < n_stored:
                out[:, :, store] = v
                store += 1

        skip = int(cfg.transient / cfg.dt_stored)
        return out[:, :, skip:]

    # ------------------------------------------------------------------ #
    # h-current kinetics
    # ------------------------------------------------------------------ #
    @staticmethod
    def _h_inf(v: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp((v + 75.0) / 5.5))

    @staticmethod
    def _h_tau(v: np.ndarray) -> np.ndarray:
        return 1.0 / (np.exp(-14.59 - 0.086 * v) + np.exp(-1.87 + 0.0701 * v))


def simulate(theta: np.ndarray, config: CPGConfig | None = None, seed: int | None = None) -> np.ndarray:
    """Functional entry point mirroring :meth:`CPGSimulator.run`."""
    return CPGSimulator(config=config, seed=seed).run(theta)
