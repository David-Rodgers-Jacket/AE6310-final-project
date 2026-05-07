"""Double-track race car model for the AE 6310 minimum lap-time project.

The formulas are written as scalar operations so the same implementation can be
used with floats, NumPy arrays, or Amigo expression objects.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Mapping, Tuple

STATE_NAMES = ("v", "beta", "omega_z", "n", "xi")
CONTROL_NAMES = ("delta", "F_drive", "F_brake", "Gamma_y")
WHEEL_NAMES = ("fl", "fr", "rl", "rr")


@dataclass(frozen=True)
class TireParameters:
    B: float
    C: float
    E: float
    F_z0: float
    epsilon: float
    mu: float


@dataclass(frozen=True)
class VehicleParameters:
    m: float = 1200.0
    l_f: float = 1.5
    l_r: float = 1.4
    t_w_f: float = 1.6
    t_w_r: float = 1.5
    b_veh: float = 2.0
    h_cog: float = 0.4
    J_zz: float = 1260.0
    A: float = 1.0
    c_d: float = 1.4
    c_L_f: float = 2.4
    c_L_r: float = 3.0
    f_r: float = 0.010
    rho: float = 1.2041
    P_max: float = 270_000.0
    F_drive_max: float = 7100.0
    F_brake_min: float = -20_000.0
    delta_max: float = 0.4
    v_max: float = 42.5
    k_drive: float = 0.0
    k_brake: float = 0.7
    k_roll: float = 0.5
    g: float = 9.81
    front_tire: TireParameters = TireParameters(
        B=9.62,
        C=2.59,
        E=1.0,
        F_z0=3000.0,
        epsilon=-0.0813,
        mu=1.0,
    )
    rear_tire: TireParameters = TireParameters(
        B=8.62,
        C=2.65,
        E=1.0,
        F_z0=3000.0,
        epsilon=-0.1263,
        mu=1.0,
    )

    @property
    def wheelbase(self) -> float:
        return self.l_f + self.l_r


def _sin(x: Any) -> Any:
    return _dispatch("sin", x)


def _cos(x: Any) -> Any:
    return _dispatch("cos", x)


def _atan(x: Any) -> Any:
    return _dispatch("atan", x)


def _dispatch(name: str, x: Any) -> Any:
    module = getattr(type(x), "__module__", "")
    if module.startswith("amigo") or "amigo" in module:
        import amigo as am

        return getattr(am, name)(x)
    try:
        return getattr(math, name)(x)
    except TypeError:
        import numpy as np

        return getattr(np, name)(x)


def _tan_inv_ratio(num: Any, den: Any, eps: float = 1.0e-9) -> Any:
    return _atan(num / (den + eps))


def unpack_state(x: Mapping[str, Any] | Tuple[Any, ...] | list[Any]) -> Dict[str, Any]:
    if isinstance(x, Mapping):
        return {name: x[name] for name in STATE_NAMES}
    return dict(zip(STATE_NAMES, x))


def unpack_control(
    u: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
) -> Dict[str, Any]:
    if isinstance(u, Mapping):
        return {name: u[name] for name in CONTROL_NAMES}
    return dict(zip(CONTROL_NAMES, u))


def aerodynamic_drag(v: Any, p: VehicleParameters = VehicleParameters()) -> Any:
    return 0.5 * p.c_d * p.rho * p.A * v * v


def dynamic_pressure_area(v: Any, p: VehicleParameters = VehicleParameters()) -> Any:
    """Return q_dyn = 0.5*rho*A*v^2 used by the aero load model."""

    return 0.5 * p.rho * p.A * v * v


def aerodynamic_downforce(
    v: Any, p: VehicleParameters = VehicleParameters()
) -> Dict[str, Any]:
    q_dyn = dynamic_pressure_area(v, p)
    return {
        "front": p.c_L_f * q_dyn,
        "rear": p.c_L_r * q_dyn,
    }


def longitudinal_accel_estimate(
    v: Any,
    F_drive: Any,
    F_brake: Any,
    p: VehicleParameters = VehicleParameters(),
) -> Any:
    return (F_drive + F_brake - aerodynamic_drag(v, p) - p.f_r * p.m * p.g) / p.m


def longitudinal_forces(
    v: Any,
    F_drive: Any,
    F_brake: Any,
    p: VehicleParameters = VehicleParameters(),
) -> Dict[str, Any]:
    """Return wheel longitudinal forces in the tire x-directions.

    ``F_brake`` follows the project convention: braking is negative.
    Rolling resistance is modeled as a speed-opposing negative force and split
    by the static front/rear normal-load fractions from the project statement.
    """

    L = p.wheelbase
    F_roll = -p.f_r * p.m * p.g
    front_drive = p.k_drive * F_drive
    rear_drive = (1.0 - p.k_drive) * F_drive
    front_brake = p.k_brake * F_brake
    rear_brake = (1.0 - p.k_brake) * F_brake
    front_roll = (p.l_r / L) * F_roll
    rear_roll = (p.l_f / L) * F_roll
    return {
        "fl": 0.5 * (front_drive + front_brake + front_roll),
        "fr": 0.5 * (front_drive + front_brake + front_roll),
        "rl": 0.5 * (rear_drive + rear_brake + rear_roll),
        "rr": 0.5 * (rear_drive + rear_brake + rear_roll),
    }


def normal_loads(
    v: Any,
    F_drive: Any,
    F_brake: Any,
    Gamma_y: Any,
    p: VehicleParameters = VehicleParameters(),
) -> Dict[str, Any]:
    """Compute vertical loads with static, aero, longitudinal, and lateral terms.

    ``Gamma_y`` is positive for load transfer from left to right. The front and
    rear axle portions follow the roll distribution ``k_roll``.
    """

    L = p.wheelbase
    down = aerodynamic_downforce(v, p)
    ax = longitudinal_accel_estimate(v, F_drive, F_brake, p)
    front_static_each = p.m * p.g * p.l_r / (2.0 * L)
    rear_static_each = p.m * p.g * p.l_f / (2.0 * L)
    front_long_each = -p.m * ax * p.h_cog / (2.0 * L)
    rear_long_each = p.m * ax * p.h_cog / (2.0 * L)
    front_aero_each = 0.5 * down["front"]
    rear_aero_each = 0.5 * down["rear"]
    front_lat = p.k_roll * Gamma_y
    rear_lat = (1.0 - p.k_roll) * Gamma_y
    return {
        "fl": front_static_each + front_long_each - front_lat + front_aero_each,
        "fr": front_static_each + front_long_each + front_lat + front_aero_each,
        "rl": rear_static_each + rear_long_each - rear_lat + rear_aero_each,
        "rr": rear_static_each + rear_long_each + rear_lat + rear_aero_each,
    }


def slip_angles(
    v: Any,
    beta: Any,
    omega_z: Any,
    delta: Any,
    p: VehicleParameters = VehicleParameters(),
) -> Dict[str, Any]:
    vx = v * _cos(beta)
    vy = v * _sin(beta)
    return {
        "fl": delta
        - _tan_inv_ratio(vy + p.l_f * omega_z, vx - 0.5 * p.t_w_f * omega_z),
        "fr": delta
        - _tan_inv_ratio(vy + p.l_f * omega_z, vx + 0.5 * p.t_w_f * omega_z),
        "rl": -_tan_inv_ratio(vy - p.l_r * omega_z, vx - 0.5 * p.t_w_r * omega_z),
        "rr": -_tan_inv_ratio(vy - p.l_r * omega_z, vx + 0.5 * p.t_w_r * omega_z),
    }


def pacejka_lateral_force(alpha: Any, F_z: Any, tire: TireParameters) -> Any:
    D = tire.mu * F_z * (1.0 + tire.epsilon * F_z / tire.F_z0)
    phi = tire.B * alpha - tire.E * (tire.B * alpha - _atan(tire.B * alpha))
    return D * _sin(tire.C * _atan(phi))


def lateral_forces(
    alphas: Mapping[str, Any],
    F_z: Mapping[str, Any],
    p: VehicleParameters = VehicleParameters(),
) -> Dict[str, Any]:
    return {
        "fl": pacejka_lateral_force(alphas["fl"], F_z["fl"], p.front_tire),
        "fr": pacejka_lateral_force(alphas["fr"], F_z["fr"], p.front_tire),
        "rl": pacejka_lateral_force(alphas["rl"], F_z["rl"], p.rear_tire),
        "rr": pacejka_lateral_force(alphas["rr"], F_z["rr"], p.rear_tire),
    }


def tire_forces(
    x: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    u: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    p: VehicleParameters = VehicleParameters(),
) -> Dict[str, Dict[str, Any]]:
    state = unpack_state(x)
    control = unpack_control(u)
    Fx = longitudinal_forces(state["v"], control["F_drive"], control["F_brake"], p)
    Fz = normal_loads(
        state["v"], control["F_drive"], control["F_brake"], control["Gamma_y"], p
    )
    alpha = slip_angles(
        state["v"], state["beta"], state["omega_z"], control["delta"], p
    )
    Fy = lateral_forces(alpha, Fz, p)
    return {"Fx": Fx, "Fy": Fy, "Fz": Fz, "alpha": alpha}


def time_domain_dynamics(
    x: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    u: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    p: VehicleParameters = VehicleParameters(),
) -> Tuple[Any, Any, Any, Any, Any]:
    state = unpack_state(x)
    control = unpack_control(u)
    v = state["v"]
    beta = state["beta"]
    omega_z = state["omega_z"]
    xi = state["xi"]
    delta = control["delta"]
    forces = tire_forces(state, control, p)
    Fx = forces["Fx"]
    Fy = forces["Fy"]

    Fx_front = Fx["fl"] + Fx["fr"]
    Fx_rear = Fx["rl"] + Fx["rr"]
    Fy_front = Fy["fl"] + Fy["fr"]
    Fy_rear = Fy["rl"] + Fy["rr"]
    cos_delta = _cos(delta)
    sin_delta = _sin(delta)

    F_x_body = (
        Fx_rear + Fx_front * cos_delta - Fy_front * sin_delta - aerodynamic_drag(v, p)
    )
    F_y_body = Fy_rear + Fx_front * sin_delta + Fy_front * cos_delta
    v_dot = (F_x_body * _cos(beta) + F_y_body * _sin(beta)) / p.m
    beta_dot = (F_y_body * _cos(beta) - F_x_body * _sin(beta)) / (p.m * v) - omega_z
    omega_dot = (
        p.l_f * (Fx_front * sin_delta + Fy_front * cos_delta)
        - p.l_r * Fy_rear
        + 0.5
        * p.t_w_f
        * ((Fx["fr"] - Fx["fl"]) * cos_delta - (Fy["fr"] - Fy["fl"]) * sin_delta)
        + 0.5 * p.t_w_r * (Fx["rr"] - Fx["rl"])
    ) / p.J_zz
    n_dot = v * _sin(xi + beta)
    xi_dot = omega_z
    return v_dot, beta_dot, omega_dot, n_dot, xi_dot


def slowness_factor(
    x: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    kappa: Any,
) -> Any:
    state = unpack_state(x)
    return (1.0 - state["n"] * kappa) / (state["v"] * _cos(state["xi"] + state["beta"]))


def arc_length_dynamics(
    x: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    u: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    kappa: Any,
    p: VehicleParameters = VehicleParameters(),
) -> Tuple[Any, Any, Any, Any, Any]:
    sf = slowness_factor(x, kappa)
    vals = tuple(sf * val for val in time_domain_dynamics(x, u, p))
    return vals[:4] + (vals[4] - kappa,)


def lateral_load_transfer_residual(
    x: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    u: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    p: VehicleParameters = VehicleParameters(),
) -> Any:
    state = unpack_state(x)
    control = unpack_control(u)
    forces = tire_forces(state, control, p)
    delta = control["delta"]
    front_body_lateral = (forces["Fx"]["fl"] + forces["Fx"]["fr"]) * _sin(delta) + (
        forces["Fy"]["fl"] + forces["Fy"]["fr"]
    ) * _cos(delta)
    rear_lateral = forces["Fy"]["rl"] + forces["Fy"]["rr"]
    expected = (
        p.h_cog * (rear_lateral + front_body_lateral) / (0.5 * (p.t_w_f + p.t_w_r))
    )
    return control["Gamma_y"] - expected


def node_constraints(
    x: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    u: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    p: VehicleParameters = VehicleParameters(),
) -> Dict[str, Any]:
    state = unpack_state(x)
    control = unpack_control(u)
    forces = tire_forces(state, control, p)
    out: Dict[str, Any] = {}
    for name in WHEEL_NAMES:
        tire = p.front_tire if name[0] == "f" else p.rear_tire
        denom = tire.mu * forces["Fz"][name]
        out[f"kamm_{name}"] = (forces["Fx"][name] / denom) ** 2 + (
            forces["Fy"][name] / denom
        ) ** 2
    out["power"] = state["v"] * control["F_drive"]
    out["drive_brake_product"] = control["F_drive"] * (-control["F_brake"])
    out["lateral_load_transfer_residual"] = lateral_load_transfer_residual(
        state, control, p
    )
    return out


def trapezoid_defect(
    x0: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    u0: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    kappa0: Any,
    x1: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    u1: Mapping[str, Any] | Tuple[Any, ...] | list[Any],
    kappa1: Any,
    ds: float,
    p: VehicleParameters = VehicleParameters(),
) -> Tuple[Any, Any, Any, Any, Any]:
    q0 = unpack_state(x0)
    q1 = unpack_state(x1)
    f0 = arc_length_dynamics(q0, u0, kappa0, p)
    f1 = arc_length_dynamics(q1, u1, kappa1, p)
    return tuple(
        q1[name] - q0[name] - 0.5 * ds * (f0[i] + f1[i])
        for i, name in enumerate(STATE_NAMES)
    )
