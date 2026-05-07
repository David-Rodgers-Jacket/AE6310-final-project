"""Verify F1 GeoJSON processing for the selected Monza track."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from f1_track_processing import monza_1922  # noqa: E402


def build_track_edges(x_c, y_c, s_c, w_right, w_left):
    dx = np.gradient(x_c, s_c)
    dy = np.gradient(y_c, s_c)
    mag = np.sqrt(dx * dx + dy * dy)
    nx = -dy / mag
    ny = dx / mag
    return x_c + w_left * nx, y_c + w_left * ny, x_c - w_right * nx, y_c - w_right * ny


def roughness(kappa):
    return float(np.sqrt(np.mean(np.diff(kappa, n=2) ** 2)))


def main() -> None:
    track = monza_1922(num_nodes=301, width_total=12.0, smooth_factor=600.0)
    out_dir = ROOT / "outputs" / "track_processing"
    out_dir.mkdir(parents=True, exist_ok=True)

    if abs(track.s_total - 5793.0) / 5793.0 > 0.15:
        raise SystemExit("processed Monza length is not close to the GeoJSON metadata")
    if not np.all(np.isfinite(track.kappa)):
        raise SystemExit("Monza smoothed curvature contains non-finite values")
    if track.width_total != 12.0:
        raise SystemExit("Monza width assumption check failed")

    raw_rms = roughness(track.raw_kappa)
    smooth_rms = roughness(track.smooth_kappa)
    print(f"Track: {track.name} ({track.location})")
    print(f"Source: {track.source_path}")
    print(f"Length from GeoJSON coordinates: {track.s_total:.2f} m")
    print("Width assumption: 12.0 m total, 6.0 m left/right half-widths")
    print(
        f"Raw curvature range: [{track.raw_kappa.min():.5f}, {track.raw_kappa.max():.5f}] 1/m"
    )
    print(
        f"Spline curvature range: [{track.kappa.min():.5f}, {track.kappa.max():.5f}] 1/m"
    )
    print(f"Curvature roughness raw/spline: {raw_rms:.6e} / {smooth_rms:.6e}")

    x_left, y_left, x_right, y_right = build_track_edges(
        track.x, track.y, track.s, track.w_right, track.w_left
    )

    fig, ax = plt.subplots(figsize=(8, 9))
    ax.plot(track.raw_x, track.raw_y, color="0.70", lw=1.0, label="raw GeoJSON")
    ax.fill(
        np.append(x_left, x_right[::-1]),
        np.append(y_left, y_right[::-1]),
        color="0.92",
        zorder=0,
        label="12 m track surface",
    )
    ax.plot(track.x, track.y, "k-", lw=1.4, label="processed centerline")
    ax.plot(x_left, y_left, color="tab:blue", lw=0.8, label="left boundary")
    ax.plot(x_right, y_right, color="tab:red", lw=0.8, label="right boundary")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Autodromo Nazionale Monza Processed Track")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    layout_path = out_dir / "monza_1922_layout.png"
    fig.savefig(layout_path, dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(track.raw_s, track.raw_kappa, color="0.65", lw=1.0, label="raw curvature")
    ax.plot(
        track.raw_s,
        track.smooth_kappa,
        color="tab:orange",
        lw=1.8,
        label="spline-smoothed curvature",
    )
    ax.plot(track.s, track.kappa, "k.", ms=2.5, alpha=0.45, label="optimizer nodes")
    ax.set_xlabel("arc length s [m]")
    ax.set_ylabel("curvature kappa [1/m]")
    ax.set_title("Monza Curvature Smoothing")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    curvature_path = out_dir / "monza_1922_curvature_spline.png"
    fig.savefig(curvature_path, dpi=200)
    plt.close(fig)

    print(f"Saved {layout_path}")
    print(f"Saved {curvature_path}")
    print("F1 track processing checks passed.")


if __name__ == "__main__":
    main()
