"""Build and plot initial guesses for Berlin and Monza."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "amigo" / "examples" / "racesingletrack"))

from f1_track_processing import monza_1922  # noqa: E402
from initial_guess import build_doubletrack_initial_guess  # noqa: E402
from tracks import berlin_2018  # noqa: E402
from vehicle_model import VehicleParameters  # noqa: E402


def check_guess(name, track, profile, p):
    states = profile.states
    controls = profile.controls
    v = states[:, 0]
    beta = states[:, 1]
    omega = states[:, 2]
    n = states[:, 3]
    xi = states[:, 4]
    delta = controls[:, 0]
    drive = controls[:, 1]
    brake = controls[:, 2]
    gamma = controls[:, 3]

    checks = [
        (np.all(v >= 1.0), "speed lower bound"),
        (np.all(v <= p.v_max), "speed upper bound"),
        (np.all(np.abs(beta) <= 0.5 * np.pi), "beta bound"),
        (np.all(np.abs(omega) <= 2.0), "omega bound"),
        (np.all(np.abs(xi) <= 0.5 * np.pi), "xi bound"),
        (np.all(np.abs(delta) <= p.delta_max), "delta bound"),
        (np.all(drive >= -1.0e-9), "drive nonnegative"),
        (np.all(drive <= p.F_drive_max), "drive upper bound"),
        (np.all(brake <= 1.0e-9), "brake nonpositive"),
        (np.all(brake >= p.F_brake_min), "brake lower bound"),
        (np.all(drive * (-brake) <= 1.0e-8), "drive/brake exclusivity"),
        (np.all(n >= -track.w_right + 0.5 * p.b_veh), "right boundary"),
        (np.all(n <= track.w_left - 0.5 * p.b_veh), "left boundary"),
        (np.all(np.isfinite(gamma)), "Gamma_y finite"),
    ]
    failed = [label for ok, label in checks if not ok]
    if failed:
        raise SystemExit(f"{name} initial guess failed: {', '.join(failed)}")

    print(f"{name}:")
    print(f"  speed range: {v.min():.2f} to {v.max():.2f} m/s")
    print(
        f"  steering range: {np.degrees(delta.min()):.2f} to {np.degrees(delta.max()):.2f} deg"
    )
    print(f"  drive range: {drive.min():.1f} to {drive.max():.1f} N")
    print(f"  brake range: {brake.min():.1f} to {brake.max():.1f} N")
    print(f"  Gamma_y range: {gamma.min():.1f} to {gamma.max():.1f} N")
    print(f"  periodic speed mismatch: {abs(v[0] - v[-1]):.3e} m/s")


def plot_guess(name, track, profile, out_dir):
    s = profile.s
    states = profile.states
    controls = profile.controls
    fig, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
    axes[0].plot(s, states[:, 0], lw=1.5)
    axes[0].plot(s, profile.speed_limit, color="0.6", ls="--", lw=1.0)
    axes[0].set_ylabel("v [m/s]")
    axes[1].plot(s, track.kappa, lw=1.2)
    axes[1].set_ylabel("kappa [1/m]")
    axes[2].plot(s, controls[:, 0], lw=1.5)
    axes[2].set_ylabel("delta [rad]")
    axes[3].plot(s, controls[:, 1], label="drive", lw=1.5)
    axes[3].plot(s, controls[:, 2], label="brake", lw=1.5)
    axes[3].legend(loc="best")
    axes[3].set_ylabel("force [N]")
    axes[4].plot(s, states[:, 2], lw=1.5)
    axes[4].set_ylabel("omega_z [rad/s]")
    axes[5].plot(s, controls[:, 3], lw=1.5)
    axes[5].set_ylabel("Gamma_y [N]")
    axes[5].set_xlabel("s [m]")
    fig.suptitle(f"{name} Initial Guess")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path = out_dir / f"{name.lower()}_initial_guess.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"  saved {path}")


def main() -> None:
    p = VehicleParameters()
    out_dir = ROOT / "outputs" / "initial_guesses"
    out_dir.mkdir(parents=True, exist_ok=True)

    tracks = {
        "Berlin": berlin_2018(num_nodes=301),
        "Monza": monza_1922(num_nodes=301),
    }
    for name, track in tracks.items():
        profile = build_doubletrack_initial_guess(track, p)
        check_guess(name, track, profile, p)
        plot_guess(name, track, profile, out_dir)

    print("Initial guess checks passed.")


if __name__ == "__main__":
    main()
