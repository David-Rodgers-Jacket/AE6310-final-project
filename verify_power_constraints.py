"""Verify engine power constraints for saved race-car solutions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vehicle_model import VehicleParameters


P = VehicleParameters()
SOLUTION_FILES = {
    "berlin": Path("outputs/solutions/berlin_full_5_acceptable.json"),
    "monza": Path("outputs/solutions/monza_full_5.json"),
}
OUT_DIR = Path("outputs/verification")


def _load_solution(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing solution file: {path}")
    return json.loads(path.read_text())


def _compute_power_metrics(payload: dict) -> dict:
    states = np.asarray(payload["states"], dtype=float)
    controls = np.asarray(payload["controls"], dtype=float)
    s = np.asarray(payload["s"], dtype=float)
    speed = states[:, 0]
    drive_force = controls[:, 1]
    power = speed * drive_force
    power_ratio = power / P.P_max
    return {
        "s": s,
        "speed": speed,
        "drive_force": drive_force,
        "power": power,
        "power_ratio": power_ratio,
    }


def _write_csv(track_name: str, metrics: dict) -> Path:
    out_path = OUT_DIR / f"{track_name}_power_usage.csv"
    with out_path.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            ["s_m", "speed_m_per_s", "drive_force_N", "power_W", "power_ratio"]
        )
        for i, s_i in enumerate(metrics["s"]):
            writer.writerow(
                [
                    f"{s_i:.10g}",
                    f"{metrics['speed'][i]:.10g}",
                    f"{metrics['drive_force'][i]:.10g}",
                    f"{metrics['power'][i]:.10g}",
                    f"{metrics['power_ratio'][i]:.10g}",
                ]
            )
    return out_path


def _plot_power(track_name: str, metrics: dict) -> Path:
    out_path = OUT_DIR / f"{track_name}_power_usage.png"
    fig, ax = plt.subplots(figsize=(8.0, 4.6), constrained_layout=True)
    ax.plot(metrics["s"], metrics["power_ratio"], marker="o", label="power / Pmax")
    ax.axhline(1.0, color="black", linewidth=1.2, linestyle="--", label="limit")
    ax.set_xlabel("arc length s [m]")
    ax.set_ylabel("engine power ratio")
    ax.set_title(f"{track_name.capitalize()} power constraint verification")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    for track_name, solution_path in SOLUTION_FILES.items():
        payload = _load_solution(solution_path)
        metrics = _compute_power_metrics(payload)
        csv_path = _write_csv(track_name, metrics)
        plot_path = _plot_power(track_name, metrics)
        max_power = float(np.max(metrics["power"]))
        max_power_ratio = float(np.max(metrics["power_ratio"]))
        summary[track_name] = {
            "solution": str(solution_path),
            "csv": str(csv_path),
            "plot": str(plot_path),
            "max_power_W": max_power,
            "max_power_ratio": max_power_ratio,
            "passes": bool(max_power_ratio <= 1.0 + 1.0e-8),
        }

    summary_path = OUT_DIR / "power_constraint_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    for track_name, item in summary.items():
        status = "PASS" if item["passes"] else "FAIL"
        print(
            f"{track_name}: {status}, max power ratio = "
            f"{item['max_power_ratio']:.6f}, plot = {item['plot']}"
        )
    print(f"summary = {summary_path}")


if __name__ == "__main__":
    main()
