"""Optional JAX trajectory integration for analytical flows.

The functions in this module import JAX lazily so the base package remains a
NumPy/SciPy install.  They use fixed-step RK4 over all particles in a batch,
which is a better fit for GPUs than launching one adaptive SciPy solve per
particle.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def integrate_trajectories_jax(
    flow,
    initial_conditions: np.ndarray,
    time_vector: np.ndarray,
    *,
    substeps_per_interval: int = 1,
    batch_size: int | None = None,
    dtype: str | np.dtype = "float32",
    wrap_periodic: bool = False,
) -> np.ndarray:
    """Integrate an analytical flow with batched JAX RK4.

    Parameters
    ----------
    flow
        Flow instance. Supported names are ``double_gyre``, ``bickley_jet``,
        and ``abc_flow``.
    initial_conditions
        Initial particle positions, shape ``(n_particles, dim)``.
    time_vector
        Output times, shape ``(n_times,)``.
    substeps_per_interval
        Number of RK4 substeps between consecutive saved output times.
    batch_size
        Optional particle batch size. Use this to keep dense HPC runs within
        GPU memory while still vectorizing each batch.
    dtype
        Floating-point dtype for device computation and returned positions.
    wrap_periodic
        If ``True``, wrap periodic coordinates into the flow domain during
        integration and for saved output positions.
    """

    if substeps_per_interval < 1:
        raise ValueError("substeps_per_interval must be at least 1")

    jax, jnp = _require_jax()
    compute_dtype = jnp.dtype(dtype)
    ics = np.asarray(initial_conditions, dtype=np.dtype(dtype))
    times = np.asarray(time_vector, dtype=np.dtype(dtype))
    n_particles = ics.shape[0]
    if batch_size is None or batch_size <= 0:
        batch_size = n_particles

    params = dict(getattr(flow, "parameters", {}) or {})
    rhs = _rhs_for_flow(flow.name, params, getattr(flow, "_nondimensional", False))
    wrap = _periodic_wrapper(flow, jnp) if wrap_periodic else None

    def rk4_step(state, t, h):
        state0 = wrap(state) if wrap is not None else state
        k1 = rhs(state0, t)
        k2_state = state0 + 0.5 * h * k1
        k2 = rhs(wrap(k2_state) if wrap is not None else k2_state, t + 0.5 * h)
        k3_state = state0 + 0.5 * h * k2
        k3 = rhs(wrap(k3_state) if wrap is not None else k3_state, t + 0.5 * h)
        k4_state = state0 + h * k3
        k4 = rhs(wrap(k4_state) if wrap is not None else k4_state, t + h)
        state_next = state0 + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return wrap(state_next) if wrap is not None else state_next

    def integrate_interval(state, pair):
        t0, t1 = pair
        h = (t1 - t0) / substeps_per_interval

        def substep(carry, sub_idx):
            t = t0 + h * sub_idx
            return rk4_step(carry, t, h), None

        state_next, _ = jax.lax.scan(
            substep,
            state,
            jnp.arange(substeps_per_interval, dtype=compute_dtype),
        )
        return state_next, state_next

    @jax.jit
    def integrate_batch(batch_ics, t_vec):
        if wrap is not None:
            batch_ics = wrap(batch_ics)
        intervals = jnp.stack([t_vec[:-1], t_vec[1:]], axis=1)
        _, saved = jax.lax.scan(integrate_interval, batch_ics, intervals)
        return jnp.concatenate([batch_ics[None, :, :], saved], axis=0)

    output = np.empty((n_particles, times.size, ics.shape[1]), dtype=np.dtype(dtype))
    device_times = jnp.asarray(times, dtype=compute_dtype)
    for start in range(0, n_particles, batch_size):
        stop = min(start + batch_size, n_particles)
        batch = jnp.asarray(ics[start:stop], dtype=compute_dtype)
        batch_out = integrate_batch(batch, device_times)
        output[start:stop] = np.asarray(jnp.moveaxis(batch_out, 0, 1))
    return output


def _periodic_wrapper(flow, jnp):
    domain = flow.domain or {}
    ranges = domain.get("domain")
    periodic = domain.get("periodic")
    if ranges is None or periodic is None or not any(periodic):
        return None
    bounds = jnp.asarray(ranges)
    periodic_mask = jnp.asarray(periodic, dtype=bool)
    lows = bounds[:, 0]
    widths = bounds[:, 1] - bounds[:, 0]
    valid = periodic_mask & jnp.isfinite(widths) & (widths > 0)

    def wrap(state):
        wrapped = (state - lows) % widths + lows
        return jnp.where(valid, wrapped, state)

    return wrap


def _require_jax():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError(
            "JAX is required for backend='jax'. Install with `pip install "
            "lgr[gpu]` on CUDA systems or `pip install lgr[jax]` for CPU JAX."
        ) from exc
    return jax, jnp


def _rhs_for_flow(flow_name: str, parameters: dict[str, Any], nondimensional: bool):
    _, jnp = _require_jax()
    name = flow_name.lower()
    if name == "double_gyre":
        A = float(parameters.get("A", 0.1))
        epsilon = float(parameters.get("epsilon", 0.1))
        omega = float(parameters.get("omega", 2.0 * np.pi / 10.0))

        def rhs(state, t):
            x = state[:, 0]
            y = state[:, 1]
            a = epsilon * jnp.sin(omega * t)
            b = 1.0 - 2.0 * epsilon * jnp.sin(omega * t)
            f = a * x**2 + b * x
            dfdx = 2.0 * a * x + b
            u = -jnp.pi * A * jnp.sin(jnp.pi * f) * jnp.cos(jnp.pi * y)
            v = jnp.pi * A * jnp.cos(jnp.pi * f) * jnp.sin(jnp.pi * y) * dfdx
            return jnp.stack([u, v], axis=1)

        return rhs

    if name == "bickley_jet":
        U0 = float(parameters.get("U0", 62.66))
        L = float(parameters.get("L", 1.77e6))
        r0 = float(parameters.get("r0", 6.371e6))
        c_ratios = parameters.get("c", [0.1446, 0.205, 0.461])
        amplitudes = parameters.get("A", [0.0075, 0.15, 0.3])
        k_vals = [2.0 * (idx + 1) / r0 for idx in range(3)]
        c_vals = [float(c_ratios[idx]) * U0 for idx in range(3)]
        if nondimensional:
            k_vals = [k * L for k in k_vals]
            c_vals = [c / U0 for c in c_vals]
            L = 1.0
            U0 = 1.0
        k = jnp.asarray(k_vals)
        c = jnp.asarray(c_vals)
        amp = jnp.asarray(amplitudes)

        def rhs(state, t):
            x = state[:, 0]
            y = state[:, 1]
            phase = k[None, :] * (x[:, None] - c[None, :] * t)
            sech2 = 1.0 / jnp.cosh(y / L) ** 2
            tanh_y = jnp.tanh(y / L)
            wave_cos = jnp.sum(amp[None, :] * jnp.cos(phase), axis=1)
            wave_sin = jnp.sum(amp[None, :] * k[None, :] * jnp.sin(phase), axis=1)
            u = U0 * sech2 * (1.0 + 2.0 * tanh_y * wave_cos)
            v = -U0 * L * sech2 * wave_sin
            return jnp.stack([u, v], axis=1)

        return rhs

    if name == "abc_flow":
        A = float(parameters.get("A", np.sqrt(3.0)))
        B = float(parameters.get("B", np.sqrt(2.0)))
        C = float(parameters.get("C", 1.0))

        def rhs(state, t):
            del t
            x = state[:, 0]
            y = state[:, 1]
            z = state[:, 2]
            u = A * jnp.sin(z) + C * jnp.cos(y)
            v = B * jnp.sin(x) + A * jnp.cos(z)
            w = C * jnp.sin(y) + B * jnp.cos(x)
            return jnp.stack([u, v, w], axis=1)

        return rhs

    raise ValueError(f"JAX trajectory integration does not support flow {flow_name!r}")
