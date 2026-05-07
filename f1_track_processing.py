"""Formula 1 GeoJSON track processing for the AE 6310 project."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


@dataclass
class ProcessedTrack:
    name: str
    location: str
    source_path: Path
    width_total: float
    s_total: float
    s: np.ndarray
    kappa: np.ndarray
    x: np.ndarray
    y: np.ndarray
    w_right: np.ndarray
    w_left: np.ndarray
    raw_lon: np.ndarray
    raw_lat: np.ndarray
    raw_x: np.ndarray
    raw_y: np.ndarray
    raw_s: np.ndarray
    raw_kappa: np.ndarray
    smooth_kappa: np.ndarray


def lonlat_to_local_xy(lon_deg, lat_deg):
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    lon0 = float(np.mean(lon))
    lat0 = float(np.mean(lat))
    x = EARTH_RADIUS_M * (lon - lon0) * np.cos(lat0)
    y = EARTH_RADIUS_M * (lat - lat0)
    return x, y


def close_loop_xy(x, y):
    if np.hypot(x[0] - x[-1], y[0] - y[-1]) < 1.0e-9:
        return x.copy(), y.copy()
    return np.append(x, x[0]), np.append(y, y[0])


def cumulative_arc_length(x, y):
    ds = np.hypot(np.diff(x), np.diff(y))
    return np.concatenate([[0.0], np.cumsum(ds)])


def curvature_from_xy_s(x, y, s):
    dxds = np.gradient(x, s)
    dyds = np.gradient(y, s)
    d2xds2 = np.gradient(dxds, s)
    d2yds2 = np.gradient(dyds, s)
    denom = np.maximum((dxds * dxds + dyds * dyds) ** 1.5, 1.0e-12)
    return (dxds * d2yds2 - dyds * d2xds2) / denom


def smooth_periodic_curvature_spline(s_raw, kappa_raw, s_total, smooth_factor=3.0):
    if smooth_factor <= 0:
        return kappa_raw.copy()

    from scipy.interpolate import UnivariateSpline

    s_ext = np.concatenate([s_raw - s_total, s_raw, s_raw + s_total])
    k_ext = np.concatenate([kappa_raw, kappa_raw, kappa_raw])
    variance = max(float(np.var(kappa_raw)), 1.0e-12)
    spline_s = 1.0e-3 * float(smooth_factor) * len(s_ext) * variance
    spline = UnivariateSpline(s_ext, k_ext, k=3, s=spline_s)
    return spline(s_raw)


def resample_closed_loop(s_raw, values, s_nodes, s_total):
    s_periodic = np.append(s_raw, s_total)
    values_periodic = np.append(values, values[0])
    return np.interp(s_nodes, s_periodic, values_periodic)


def load_f1_geojson_track(
    geojson_path,
    num_nodes=301,
    width_total=12.0,
    smooth_factor=600.0,
):
    geojson_path = Path(geojson_path)
    with geojson_path.open("r", encoding="utf-8") as fp:
        data = json.load(fp)

    if data["type"] != "FeatureCollection" or not data["features"]:
        raise ValueError(f"{geojson_path} is not a nonempty FeatureCollection")

    feature = data["features"][0]
    geometry = feature["geometry"]
    if geometry["type"] != "LineString":
        raise ValueError(f"expected LineString geometry, got {geometry['type']}")

    coords = np.asarray(geometry["coordinates"], dtype=float)
    lon = coords[:, 0]
    lat = coords[:, 1]
    x, y = lonlat_to_local_xy(lon, lat)
    x_closed, y_closed = close_loop_xy(x, y)
    s_closed = cumulative_arc_length(x_closed, y_closed)
    s_total = float(s_closed[-1])

    # Use unique raw points for plotting/interpolation; the last closed point is
    # handled periodically by resample_closed_loop.
    raw_count = len(x_closed) - 1
    raw_x = x_closed[:raw_count]
    raw_y = y_closed[:raw_count]
    raw_s = s_closed[:raw_count]

    kappa_closed = curvature_from_xy_s(x_closed, y_closed, s_closed)
    raw_kappa = kappa_closed[:raw_count]
    smooth_kappa = smooth_periodic_curvature_spline(
        raw_s, raw_kappa, s_total, smooth_factor
    )

    s_nodes = np.linspace(0.0, s_total, num_nodes)
    x_nodes = resample_closed_loop(raw_s, raw_x, s_nodes, s_total)
    y_nodes = resample_closed_loop(raw_s, raw_y, s_nodes, s_total)
    kappa_nodes = resample_closed_loop(raw_s, smooth_kappa, s_nodes, s_total)
    half_width = 0.5 * float(width_total)

    props = feature.get("properties", {})
    return ProcessedTrack(
        name=props.get("Name", data.get("name", geojson_path.stem)),
        location=props.get("Location", ""),
        source_path=geojson_path,
        width_total=float(width_total),
        s_total=s_total,
        s=s_nodes,
        kappa=kappa_nodes,
        x=x_nodes,
        y=y_nodes,
        w_right=half_width * np.ones_like(s_nodes),
        w_left=half_width * np.ones_like(s_nodes),
        raw_lon=lon[:raw_count],
        raw_lat=lat[:raw_count],
        raw_x=raw_x,
        raw_y=raw_y,
        raw_s=raw_s,
        raw_kappa=raw_kappa,
        smooth_kappa=smooth_kappa,
    )


def monza_1922(num_nodes=301, width_total=12.0, smooth_factor=600.0):
    root = Path(__file__).resolve().parent
    return load_f1_geojson_track(
        root / "data" / "f1_circuits" / "it-1922.geojson",
        num_nodes=num_nodes,
        width_total=width_total,
        smooth_factor=smooth_factor,
    )
