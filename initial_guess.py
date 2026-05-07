"""Initial-guess construction for the double-track lap-time NLP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vehicle_model import VehicleParameters, aerodynamic_drag


@dataclass
class InitialGuessProfile:
    s: np.ndarray
    states: np.ndarray
    controls: np.ndarray
    speed_limit: np.ndarray
    net_longitudinal_force: np.ndarray


def _moving_average_periodic(values, window):
    if window <= 1:
        return values.copy()
    pad = window // 2
    kernel = np.ones(window) / window
    padded = np.concatenate([values[-pad:], values, values[:pad]])
    return np.convolve(padded, kernel, mode="valid")[: len(values)]


def build_doubletrack_initial_guess(
    track,
    p: VehicleParameters = VehicleParameters(),
    v_floor=10.0,
    v_ceiling=18.0,
    friction_margin=0.35,
    smooth_window=9,
) -> InitialGuessProfile:
    """Build a conservative periodic initial guess from centerline curvature.

    States are ordered ``[v, beta, omega_z, n, xi]`` and controls are ordered
    ``[delta, F_drive, F_brake, Gamma_y]``.
    """

    s = np.asarray(track.s, dtype=float)
    kappa = np.asarray(track.kappa, dtype=float)
    kappa_abs = np.maximum(np.abs(kappa), 1.0e-5)
    ay_limit = friction_margin * p.front_tire.mu * p.g
    speed_limit = np.sqrt(ay_limit / kappa_abs)
    speed_limit = np.clip(speed_limit, v_floor, v_ceiling)
    v = _moving_average_periodic(
        speed_limit, min(smooth_window, len(speed_limit) // 2 * 2 + 1)
    )
    v = np.clip(v, v_floor, v_ceiling)

    ds = np.gradient(s)
    dv_ds = np.gradient(v, s)
    ax_target = v * dv_ds
    drag = aerodynamic_drag(v, p)
    rolling = p.f_r * p.m * p.g
    net_force = p.m * ax_target + drag + rolling
    F_drive = np.clip(net_force, 0.0, min(0.35 * p.F_drive_max, p.F_drive_max))
    F_brake = -np.clip(
        -net_force, 0.0, min(0.20 * abs(p.F_brake_min), abs(p.F_brake_min))
    )

    beta = np.zeros_like(v)
    n = np.zeros_like(v)
    xi = np.zeros_like(v)
    omega_z = np.clip(v * kappa, -1.5, 1.5)
    delta = np.clip(
        np.arctan(p.wheelbase * kappa), -0.6 * p.delta_max, 0.6 * p.delta_max
    )
    Gamma_y = np.clip(
        p.m * v * v * kappa * p.h_cog / (0.5 * (p.t_w_f + p.t_w_r)),
        -2.0 * 3000.0,
        2.0 * 3000.0,
    )

    # Start with no simultaneous drive/brake. The sign split above leaves only
    # one active unless clipping hits zero.
    overlap = (F_drive > 1.0e-9) & (F_brake < -1.0e-9)
    F_brake[overlap] = 0.0

    for arr in (v, beta, omega_z, n, xi, delta, F_drive, F_brake, Gamma_y):
        arr[-1] = arr[0]

    states = np.column_stack([v, beta, omega_z, n, xi])
    controls = np.column_stack([delta, F_drive, F_brake, Gamma_y])
    return InitialGuessProfile(
        s=s,
        states=states,
        controls=controls,
        speed_limit=speed_limit,
        net_longitudinal_force=net_force,
    )
