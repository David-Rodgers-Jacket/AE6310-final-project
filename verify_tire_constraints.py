"""Verify tire utilization constraints for saved race-car solutions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vehicle_model import VehicleParameters, WHEEL_NAMES, node_constraints, tire_forces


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


def _compute_tire_metrics(payload: dict) -> dict:
    states = np.asarray(payload["states"], dtype=float)
    controls = np.asarray(payload["controls"], dtype=float)
    s = np.asarray(payload["s"], dtype=float)
    kamm = {wheel: [] for wheel in WHEEL_NAMES}
    normal_loads = {wheel: [] for wheel in WHEEL_NAMES}

    for state, control in zip(states, controls):
        constraints = node_constraints(state, control, P)
        forces = tire_forces(state, control, P)
        for wheel in WHEEL_NAMES:
            kamm[wheel].append(float(constraints[f"kamm_{wheel}"]))
            normal_loads[wheel].append(float(forces["Fz"][wheel]))

    return {
        "s": s,
        "kamm": {name: np.asarray(values) for name, values in kamm.items()},
        "normal_loads": {
            name: np.asarray(values) for name, values in normal_loads.items()
        },
    }


def _write_csv(track_name: str, metrics: dict) -> Path:
    out_path = OUT_DIR / f"{track_name}_tire_utilization.csv"
    with out_path.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "s_m",
                "kamm_fl",
                "kamm_fr",
                "kamm_rl",
                "kamm_rr",
                "Fz_fl_N",
                "Fz_fr_N",
                "Fz_rl_N",
                "Fz_rr_N",
            ]
        )
        for i, s_i in enumerate(metrics["s"]):
            writer.writerow(
                [f"{s_i:.10g}"]
                + [f"{metrics['kamm'][wheel][i]:.10g}" for wheel in WHEEL_NAMES]
                + [
                    f"{metrics['normal_loads'][wheel][i]:.10g}"
                    for wheel in WHEEL_NAMES
                ]
            )
    return out_path


def _plot_kamm(track_name: str, metrics: dict) -> Path:
    out_path = OUT_DIR / f"{track_name}_kamm_utilization.png"
    fig, ax = plt.subplots(figsize=(8.0, 4.6), constrained_layout=True)
    for wheel in WHEEL_NAMES:
        ax.plot(metrics["s"], metrics["kamm"][wheel], marker="o", label=wheel.upper())
    ax.axhline(1.0, color="black", linewidth=1.2, linestyle="--", label="limit")
    ax.set_xlabel("arc length s [m]")
    ax.set_ylabel("Kamm utilization")
    ax.set_title(f"{track_name.capitalize()} tire constraint verification")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    for track_name, solution_path in SOLUTION_FILES.items():
        payload = _load_solution(solution_path)
        metrics = _compute_tire_metrics(payload)
        csv_path = _write_csv(track_name, metrics)
        plot_path = _plot_kamm(track_name, metrics)
        max_by_wheel = {
            wheel: float(np.max(metrics["kamm"][wheel])) for wheel in WHEEL_NAMES
        }
        summary[track_name] = {
            "solution": str(solution_path),
            "csv": str(csv_path),
            "plot": str(plot_path),
            "max_kamm_by_wheel": max_by_wheel,
            "max_kamm_overall": float(max(max_by_wheel.values())),
            "passes": bool(max(max_by_wheel.values()) <= 1.0 + 1.0e-8),
        }

    summary_path = OUT_DIR / "tire_constraint_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    for track_name, item in summary.items():
        status = "PASS" if item["passes"] else "FAIL"
        print(
            f"{track_name}: {status}, max Kamm = "
            f"{item['max_kamm_overall']:.6f}, plot = {item['plot']}"
        )
    print(f"summary = {summary_path}")


if __name__ == "__main__":
    main()
