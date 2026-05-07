"""Print initial-guess residual diagnostics for the double-track model."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "amigo" / "examples" / "racesingletrack"))

from f1_track_processing import monza_1922  # noqa: E402
from initial_guess import build_doubletrack_initial_guess  # noqa: E402
from tracks import berlin_2018, oval_dymos  # noqa: E402
from vehicle_model import (  # noqa: E402
    VehicleParameters,
    node_constraints,
    slowness_factor,
    trapezoid_defect,
)


def load_track(name, nodes):
    if name == "berlin":
        return berlin_2018(nodes)
    if name == "monza":
        return monza_1922(nodes)
    return oval_dymos(nodes)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["berlin", "monza", "oval"], default="berlin")
    parser.add_argument("--intervals", type=int, default=20)
    args = parser.parse_args()

    p = VehicleParameters()
    track = load_track(args.track, args.intervals + 1)
    profile = build_doubletrack_initial_guess(track, p)
    states = profile.states
    controls = profile.controls
    ds = track.s_total / args.intervals

    defects = []
    rates = []
    kamm = {name: [] for name in ("fl", "fr", "rl", "rr")}
    power = []
    drive_brake = []
    load_transfer = []
    for i in range(args.intervals):
        defects.append(
            np.asarray(
                trapezoid_defect(
                    states[i],
                    controls[i],
                    track.kappa[i],
                    states[i + 1],
                    controls[i + 1],
                    track.kappa[i + 1],
                    ds,
                    p,
                ),
                dtype=float,
            )
        )
        sf = slowness_factor(states[i], 0.5 * (track.kappa[i] + track.kappa[i + 1]))
        dt = ds * sf
        rates.append(
            [
                (controls[i + 1, 0] - controls[i, 0]) / dt / 0.45,
                (controls[i + 1, 1] - controls[i, 1]) / dt / 25_000.0,
                (controls[i + 1, 2] - controls[i, 2]) / dt / 60_000.0,
            ]
        )
    for i in range(args.intervals + 1):
        cons = node_constraints(states[i], controls[i], p)
        for wheel in kamm:
            kamm[wheel].append(float(cons[f"kamm_{wheel}"]))
        power.append(float(cons["power"] / p.P_max))
        drive_brake.append(float(cons["drive_brake_product"]))
        load_transfer.append(float(cons["lateral_load_transfer_residual"] / 3000.0))

    defects = np.asarray(defects)
    rates = np.asarray(rates)
    print(f"Track: {track.name}, intervals={args.intervals}, ds={ds:.2f} m")
    print("Max abs collocation defects by state [v, beta, omega_z, n, xi]:")
    print("  " + " ".join(f"{v:.3e}" for v in np.max(np.abs(defects), axis=0)))
    print(f"Max abs normalized actuator rates [delta, drive, brake]: {np.max(np.abs(rates), axis=0)}")
    for wheel, values in kamm.items():
        print(f"Max Kamm {wheel}: {max(values):.3f}")
    print(f"Max power ratio: {max(power):.3f}")
    print(f"Max drive*brake product: {max(drive_brake):.3e}")
    print(f"Max abs load-transfer residual/scaling: {max(abs(v) for v in load_transfer):.3f}")


if __name__ == "__main__":
    main()

