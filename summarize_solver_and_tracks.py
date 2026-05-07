"""Record solver statistics and compare the two optimized tracks."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from f1_track_processing import monza_1922
from tracks import berlin_2018


SOLUTION_FILES = {
    "berlin": Path("outputs/solutions/berlin_full_5_acceptable.json"),
    "monza": Path("outputs/solutions/monza_full_5.json"),
}
OUT_DIR = Path("outputs/comparison")


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing required file: {path}")
    return json.loads(path.read_text())


def _track_for_solution(track_name: str, num_nodes: int):
    if track_name == "berlin":
        return berlin_2018(num_nodes)
    if track_name == "monza":
        return monza_1922(num_nodes)
    raise ValueError(f"unknown track: {track_name}")


def _solution_metrics(track_name: str, solution: dict, result_summary: dict) -> dict:
    states = np.asarray(solution["states"], dtype=float)
    controls = np.asarray(solution["controls"], dtype=float)
    track = _track_for_solution(track_name, len(states))
    speed = states[:, 0]
    drive = controls[:, 1]
    brake = controls[:, 2]
    kappa = np.asarray(track.kappa, dtype=float)

    return {
        "track": track_name,
        "solution_file": str(SOLUTION_FILES[track_name]),
        "solver_converged": bool(solution["converged"]),
        "solver_iterations": int(solution["iterations"]),
        "solver_wall_time_s": None,
        "solver_wall_time_note": (
            "Original wall-clock solve time was not embedded in the saved "
            "solution JSON. Iteration counts are recorded from the solver output."
        ),
        "lap_time_s": float(solution["lap_time"]),
        "track_length_m": float(track.s_total),
        "average_speed_m_per_s": float(track.s_total / solution["lap_time"]),
        "lap_time_s_per_km": float(solution["lap_time"] / (track.s_total / 1000.0)),
        "min_speed_m_per_s": float(np.min(speed)),
        "max_speed_m_per_s": float(np.max(speed)),
        "speed_range_m_per_s": float(np.max(speed) - np.min(speed)),
        "max_abs_curvature_1_per_m": float(np.max(np.abs(kappa))),
        "mean_abs_curvature_1_per_m": float(np.mean(np.abs(kappa))),
        "rms_curvature_1_per_m": float(np.sqrt(np.mean(kappa * kappa))),
        "max_drive_force_N": float(np.max(drive)),
        "min_brake_force_N": float(np.min(brake)),
        "min_boundary_margin_m": float(result_summary[track_name]["min_boundary_margin_m"]),
        "state_periodicity_error": float(
            result_summary[track_name]["max_abs_state_periodicity_error"]
        ),
    }


def _write_csv(rows: list[dict]) -> Path:
    out_path = OUT_DIR / "solver_track_comparison.csv"
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def _write_markdown(rows: list[dict]) -> Path:
    out_path = OUT_DIR / "solver_track_comparison.md"
    berlin = next(row for row in rows if row["track"] == "berlin")
    monza = next(row for row in rows if row["track"] == "monza")
    lap_ratio = monza["lap_time_s"] / berlin["lap_time_s"]
    length_ratio = monza["track_length_m"] / berlin["track_length_m"]

    lines = [
        "# Solver Statistics and Track Comparison",
        "",
        "## Solver Records",
        "",
        "| Track | Lap time [s] | Iterations | Converged | Wall time |",
        "|---|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['track']} | {row['lap_time_s']:.4f} | "
            f"{row['solver_iterations']} | {row['solver_converged']} | "
            "not stored in solution JSON |"
        )

    lines += [
        "",
        "The saved solution files record iteration counts and convergence status. "
        "Wall-clock solve time was not embedded when the final solves were saved, "
        "so the table does not invent a retrospective timing value.",
        "",
        "## Track Comparison",
        "",
        "| Track | Length [m] | Avg speed [m/s] | Lap time [s/km] | Max |kappa| [1/m] | Mean |kappa| [1/m] |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['track']} | {row['track_length_m']:.2f} | "
            f"{row['average_speed_m_per_s']:.2f} | "
            f"{row['lap_time_s_per_km']:.2f} | "
            f"{row['max_abs_curvature_1_per_m']:.5f} | "
            f"{row['mean_abs_curvature_1_per_m']:.5f} |"
        )

    lines += [
        "",
        "## Interpretation",
        "",
        f"Monza is {length_ratio:.2f} times longer than Berlin in the processed data "
        f"and its optimized coarse-mesh lap is {lap_ratio:.2f} times longer. "
        "The Monza solution has a lower average speed because the coarse F1 geometry "
        "contains large curvature changes and the optimizer selects a conservative "
        "speed profile while staying comfortably inside tire, power, and boundary "
        "limits.",
        "",
        "Berlin uses more of the tire envelope and engine power. Its maximum Kamm "
        "utilization and power ratio are higher in the verification summaries, and "
        "its minimum boundary margin is much tighter, indicating the optimized line "
        "uses the track width more aggressively.",
        "",
    ]
    out_path.write_text("\n".join(lines))
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result_summary = _load_json(Path("outputs/results/solution_output_summary.json"))
    rows = []
    for track_name, solution_path in SOLUTION_FILES.items():
        rows.append(_solution_metrics(track_name, _load_json(solution_path), result_summary))

    summary = {"tracks": rows}
    summary_path = OUT_DIR / "solver_track_comparison.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = _write_csv(rows)
    md_path = _write_markdown(rows)

    for row in rows:
        print(
            f"{row['track']}: iterations={row['solver_iterations']}, "
            f"lap={row['lap_time_s']:.4f}s, avg speed={row['average_speed_m_per_s']:.2f}m/s"
        )
    print(f"summary = {summary_path}")
    print(f"csv = {csv_path}")
    print(f"markdown = {md_path}")


if __name__ == "__main__":
    main()
