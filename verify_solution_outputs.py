"""Verify saved solution geometry and generate final result plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from f1_track_processing import monza_1922
from tracks import berlin_2018
from vehicle_model import VehicleParameters, WHEEL_NAMES, node_constraints


P = VehicleParameters()
SOLUTION_FILES = {
    "berlin": Path("outputs/solutions/berlin_full_5_acceptable.json"),
    "monza": Path("outputs/solutions/monza_full_5.json"),
}
OUT_DIR = Path("outputs/results")


def _load_solution(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing solution file: {path}")
    return json.loads(path.read_text())


def _track_for_solution(track_name: str, num_nodes: int):
    if track_name == "berlin":
        return berlin_2018(num_nodes)
    if track_name == "monza":
        return monza_1922(num_nodes)
    raise ValueError(f"unknown track key: {track_name}")


def _centerline_heading(track) -> np.ndarray:
    dx_ds = np.gradient(track.x, track.s)
    dy_ds = np.gradient(track.y, track.s)
    return np.arctan2(dy_ds, dx_ds)


def _racing_line(track, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    theta = _centerline_heading(track)
    return track.x - n * np.sin(theta), track.y + n * np.cos(theta)


def _metrics(track_name: str, payload: dict) -> dict:
    states = np.asarray(payload["states"], dtype=float)
    controls = np.asarray(payload["controls"], dtype=float)
    s = np.asarray(payload["s"], dtype=float)
    track = _track_for_solution(track_name, len(s))
    n = states[:, 3]

    boundary_lower = -np.asarray(track.w_right) + 0.5 * P.b_veh
    boundary_upper = np.asarray(track.w_left) - 0.5 * P.b_veh
    lower_margin = n - boundary_lower
    upper_margin = boundary_upper - n
    periodic_state_error = states[-1] - states[0]
    periodic_control_error = controls[-1] - controls[0]

    kamm = {wheel: [] for wheel in WHEEL_NAMES}
    power_ratio = []
    drive_brake_ratio = []
    for state, control in zip(states, controls):
        constraints = node_constraints(state, control, P)
        for wheel in WHEEL_NAMES:
            kamm[wheel].append(float(constraints[f"kamm_{wheel}"]))
        power_ratio.append(float(constraints["power"] / P.P_max))
        drive_brake_ratio.append(float(constraints["drive_brake_product"] / 1000.0))

    kamm = {wheel: np.asarray(values) for wheel, values in kamm.items()}
    x_race, y_race = _racing_line(track, n)
    return {
        "track": track,
        "states": states,
        "controls": controls,
        "s": s,
        "boundary_lower": boundary_lower,
        "boundary_upper": boundary_upper,
        "lower_margin": lower_margin,
        "upper_margin": upper_margin,
        "periodic_state_error": periodic_state_error,
        "periodic_control_error": periodic_control_error,
        "kamm": kamm,
        "max_kamm": np.maximum.reduce([kamm[wheel] for wheel in WHEEL_NAMES]),
        "power_ratio": np.asarray(power_ratio),
        "drive_brake_ratio": np.asarray(drive_brake_ratio),
        "x_race": x_race,
        "y_race": y_race,
    }


def _write_boundary_csv(track_name: str, item: dict) -> Path:
    out_path = OUT_DIR / f"{track_name}_boundary_periodicity.csv"
    with out_path.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            ["s_m", "n_m", "lower_bound_m", "upper_bound_m", "lower_margin_m", "upper_margin_m"]
        )
        for i, s_i in enumerate(item["s"]):
            writer.writerow(
                [
                    f"{s_i:.10g}",
                    f"{item['states'][i, 3]:.10g}",
                    f"{item['boundary_lower'][i]:.10g}",
                    f"{item['boundary_upper'][i]:.10g}",
                    f"{item['lower_margin'][i]:.10g}",
                    f"{item['upper_margin'][i]:.10g}",
                ]
            )
    return out_path


def _plot_racing_line(track_name: str, item: dict) -> Path:
    out_path = OUT_DIR / f"{track_name}_racing_line.png"
    track = item["track"]
    fig, ax = plt.subplots(figsize=(7.0, 7.0), constrained_layout=True)
    ax.plot(track.x, track.y, color="0.55", linewidth=1.5, label="centerline")
    ax.plot(item["x_race"], item["y_race"], color="#d62728", linewidth=2.2, marker="o", label="solution")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"{track_name.capitalize()} optimal racing line")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _plot_telemetry(track_name: str, item: dict) -> Path:
    out_path = OUT_DIR / f"{track_name}_telemetry.png"
    s = item["s"]
    states = item["states"]
    controls = item["controls"]
    fig, axes = plt.subplots(4, 1, figsize=(9.0, 9.0), sharex=True, constrained_layout=True)
    axes[0].plot(s, states[:, 0], marker="o")
    axes[0].set_ylabel("speed [m/s]")
    axes[1].plot(s, states[:, 3], marker="o", label="n")
    axes[1].plot(s, item["boundary_lower"], color="black", linestyle="--", linewidth=1.0)
    axes[1].plot(s, item["boundary_upper"], color="black", linestyle="--", linewidth=1.0)
    axes[1].set_ylabel("offset [m]")
    axes[2].plot(s, np.rad2deg(controls[:, 0]), marker="o")
    axes[2].set_ylabel("steer [deg]")
    axes[3].plot(s, controls[:, 1], marker="o", label="drive")
    axes[3].plot(s, controls[:, 2], marker="o", label="brake")
    axes[3].set_ylabel("force [N]")
    axes[3].set_xlabel("arc length s [m]")
    axes[3].legend()
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"{track_name.capitalize()} state and control telemetry")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _plot_constraints(track_name: str, item: dict) -> Path:
    out_path = OUT_DIR / f"{track_name}_constraint_usage.png"
    s = item["s"]
    fig, axes = plt.subplots(3, 1, figsize=(9.0, 7.0), sharex=True, constrained_layout=True)
    axes[0].plot(s, item["max_kamm"], marker="o")
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_ylabel("max Kamm")
    axes[1].plot(s, item["power_ratio"], marker="o")
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_ylabel("power ratio")
    axes[2].plot(s, item["drive_brake_ratio"], marker="o")
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[2].set_ylabel("drive/brake")
    axes[2].set_xlabel("arc length s [m]")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"{track_name.capitalize()} constraint usage")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _plot_curvature(track_name: str, item: dict) -> Path:
    out_path = OUT_DIR / f"{track_name}_curvature.png"
    track = item["track"]
    fig, ax = plt.subplots(figsize=(8.0, 4.6), constrained_layout=True)
    ax.plot(track.s, track.kappa, marker="o")
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xlabel("arc length s [m]")
    ax.set_ylabel("curvature [1/m]")
    ax.set_title(f"{track_name.capitalize()} smoothed curvature profile")
    ax.grid(True, alpha=0.3)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for track_name, solution_path in SOLUTION_FILES.items():
        payload = _load_solution(solution_path)
        item = _metrics(track_name, payload)
        csv_path = _write_boundary_csv(track_name, item)
        line_plot = _plot_racing_line(track_name, item)
        telemetry_plot = _plot_telemetry(track_name, item)
        constraints_plot = _plot_constraints(track_name, item)
        curvature_plot = _plot_curvature(track_name, item)
        max_state_periodic = float(np.max(np.abs(item["periodic_state_error"])))
        max_control_periodic = float(np.max(np.abs(item["periodic_control_error"])))
        min_boundary_margin = float(min(np.min(item["lower_margin"]), np.min(item["upper_margin"])))
        summary[track_name] = {
            "solution": str(solution_path),
            "boundary_periodicity_csv": str(csv_path),
            "racing_line_plot": str(line_plot),
            "telemetry_plot": str(telemetry_plot),
            "constraint_usage_plot": str(constraints_plot),
            "curvature_plot": str(curvature_plot),
            "lap_time_s": float(payload["lap_time"]),
            "solver_iterations": int(payload["iterations"]),
            "solver_converged": bool(payload["converged"]),
            "min_boundary_margin_m": min_boundary_margin,
            "max_abs_state_periodicity_error": max_state_periodic,
            "max_abs_control_periodicity_error": max_control_periodic,
            "boundary_passes": bool(min_boundary_margin >= -1.0e-8),
            "state_periodicity_passes": bool(max_state_periodic <= 1.0e-8),
        }

    summary_path = OUT_DIR / "solution_output_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    for track_name, item in summary.items():
        print(
            f"{track_name}: boundary margin = {item['min_boundary_margin_m']:.6f} m, "
            f"state periodicity error = {item['max_abs_state_periodicity_error']:.3e}, "
            f"plots = {item['racing_line_plot']}, {item['telemetry_plot']}"
        )
    print(f"summary = {summary_path}")


if __name__ == "__main__":
    main()
