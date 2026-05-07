"""Numerical smoke checks for vehicle_model.py.

Run with:
    scripts\run_ucrt_python.bat scripts\verify_vehicle_model.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vehicle_model import (  # noqa: E402
    VehicleParameters,
    arc_length_dynamics,
    aerodynamic_drag,
    aerodynamic_downforce,
    lateral_load_transfer_residual,
    longitudinal_forces,
    node_constraints,
    normal_loads,
    tire_forces,
    trapezoid_defect,
)


def main() -> None:
    p = VehicleParameters()
    x = [28.0, 0.025, 0.22, 0.15, 0.01]
    u = [0.055, 1600.0, -250.0, 420.0]
    kappa = 0.012

    loads = normal_loads(x[0], u[1], u[2], u[3], p)
    long_forces = longitudinal_forces(x[0], u[1], u[2], p)
    forces = tire_forces(x, u, p)
    constraints = node_constraints(x, u, p)
    f_s = arc_length_dynamics(x, u, kappa, p)
    defect = trapezoid_defect(x, u, kappa, x, u, kappa, 2.0, p)

    print("Normal loads [N]")
    for name, value in loads.items():
        print(f"  {name}: {value:9.3f}")

    print("\nLongitudinal forces [N]")
    for name, value in long_forces.items():
        print(f"  {name}: {value:9.3f}")

    print("\nSlip angles and lateral forces")
    for name in ("fl", "fr", "rl", "rr"):
        print(
            f"  {name}: alpha={forces['alpha'][name]: .5f} rad, "
            f"Fx={forces['Fx'][name]: .2f} N, Fy={forces['Fy'][name]: .2f} N"
        )

    print("\nArc-length dynamics dx/ds")
    for name, value in zip(("v", "beta", "omega_z", "n", "xi"), f_s):
        print(f"  {name}: {value: .8f}")

    print("\nConstraint quantities")
    for name, value in constraints.items():
        print(f"  {name}: {value: .8f}")

    print("\nStationary trapezoid defect with identical endpoints")
    for name, value in zip(("v", "beta", "omega_z", "n", "xi"), defect):
        print(f"  {name}: {value: .8f}")

    if min(loads.values()) <= 0.0:
        raise SystemExit("normal load check failed")
    expected_vertical = p.m * p.g + sum(aerodynamic_downforce(x[0], p).values())
    if abs(sum(loads.values()) - expected_vertical) > 1.0e-8 * expected_vertical:
        raise SystemExit("normal-load sum check failed")
    front_drive = long_forces["fl"] + long_forces["fr"]
    rear_drive = long_forces["rl"] + long_forces["rr"]
    front_no_drive = p.k_brake * u[2] - p.f_r * p.m * p.g * p.l_r / p.wheelbase
    rear_no_drive = (1.0 - p.k_brake) * u[2] - p.f_r * p.m * p.g * p.l_f / p.wheelbase
    if abs(front_drive - front_no_drive) > 1.0e-8:
        raise SystemExit("front longitudinal force split check failed")
    if abs(rear_drive - (u[1] + rear_no_drive)) > 1.0e-8:
        raise SystemExit("rear longitudinal force split check failed")
    if aerodynamic_drag(x[0], p) <= 0.0:
        raise SystemExit("drag check failed")
    if constraints["power"] > p.P_max:
        raise SystemExit("power check failed")
    residual = lateral_load_transfer_residual(x, u, p)
    if abs(residual) > 10_000.0:
        raise SystemExit("load-transfer residual is unexpectedly large")

    print("\nVehicle model smoke checks passed.")


if __name__ == "__main__":
    main()
