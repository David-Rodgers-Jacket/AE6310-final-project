# AE 6310 Race Car Minimum Lap Time Project

This repository contains the code for the AE 6310 final project race car
minimum lap time problem. The implementation builds a double-track vehicle
model, processes the Berlin 2018 Formula E circuit and Monza, solves the
optimal-control problem in Amigo, and includes verification scripts for the
saved results.

## Main Files

- `vehicle_model.py`: double-track vehicle parameters, tire forces, load
  transfer, Kamm checks, power checks, and arc-length dynamics.
- `doubletrack_race_lap.py`: Amigo direct-collocation optimization model and
  solve driver.
- `tracks.py`: Berlin starter-code track loader with spline-based curvature
  smoothing, plus the oval debugging track.
- `f1_track_processing.py`: Monza GeoJSON processing and spline smoothing.
- `initial_guess.py`: centerline and curvature-based initial guess builder.
- `verify_tire_constraints.py`, `verify_power_constraints.py`, and
  `verify_solution_outputs.py`: post-solve verification and plotting scripts.
- `summarize_solver_and_tracks.py`: solver iteration and track-comparison
  summary generation.

## Data

- `tracks/berlin_2018.csv`: Berlin 2018 track data used by `tracks.py`.
- `data/f1_circuits/it-1922.geojson`: Monza GeoJSON geometry.

## Environment

The project was run with the MSYS2 UCRT64 Python environment used for Amigo.
The local helper script is:

```powershell
scripts\run_ucrt_python.bat
```

The main Python dependencies are:

- `amigo`
- `numpy`
- `scipy`
- `matplotlib`

Amigo must be installed separately before running the optimization scripts.

## Typical Commands

Build the Amigo generated component module the first time:

```powershell
scripts\run_ucrt_python.bat doubletrack_race_lap.py --track berlin --nodes 5 --stage full --build
```

Run the Berlin solve:

```powershell
scripts\run_ucrt_python.bat doubletrack_race_lap.py --track berlin --nodes 5 --stage full
```

Run the Monza solve:

```powershell
scripts\run_ucrt_python.bat doubletrack_race_lap.py --track monza --nodes 5 --stage full
```

Run verification after solution files have been generated:

```powershell
scripts\run_ucrt_python.bat verify_tire_constraints.py
scripts\run_ucrt_python.bat verify_power_constraints.py
scripts\run_ucrt_python.bat verify_solution_outputs.py
scripts\run_ucrt_python.bat summarize_solver_and_tracks.py
```

Generated plots, solution JSON files, and reports are written under `outputs/`
and are intentionally ignored by git.
