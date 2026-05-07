"""Double-track minimum lap-time model for the AE 6310 race car project.

This is a fresh implementation of the project formulation, using the
``examples/racesingletrack`` starter as an Amigo transcription template.
The vehicle physics live in ``vehicle_model.py`` so the model can be tested
outside the optimizer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import amigo as am
import numpy as np

from vehicle_model import (
    VehicleParameters,
    arc_length_dynamics,
    node_constraints,
    slowness_factor,
)
from f1_track_processing import monza_1922
from initial_guess import build_doubletrack_initial_guess
from tracks import berlin_2018, oval_dymos


P = VehicleParameters()

STATE = {"v": 0, "beta": 1, "omega_z": 2, "n": 3, "xi": 4}
CONTROL = {"delta": 0, "F_drive": 1, "F_brake": 2, "Gamma_y": 3}

scaling = {
    "v": 40.0,
    "beta": 0.10,
    "omega_z": 0.50,
    "n": 5.0,
    "xi": 0.15,
    "delta": 0.10,
    "F_drive": 5000.0,
    "F_brake": 15000.0,
    "Gamma_y": 3000.0,
}

REG_STEER = 1.0e-3
REG_LONG = 1.0e-9
REG_LONG_EFFORT = 2.0e-2
REG_DRIVE_BRAKE_OVERLAP = 5.0
EPS_DRIVE_BRAKE = 1000.0
MAX_DELTA_RATE = 0.45
MAX_DRIVE_RATE = 25_000.0
MAX_BRAKE_RATE = 60_000.0
GAMMA_Y_MAX = 6000.0
BETA_MAX = 0.35
XI_MAX = 0.80

STAGE_CONFIGS = {
    "full": {
        "enforce_complementarity": True,
        "enforce_rates": True,
        "complementarity_epsilon": EPS_DRIVE_BRAKE,
        "drive_brake_penalty": 5.0,
    },
    "loose-comp": {
        "enforce_complementarity": True,
        "enforce_rates": False,
        "complementarity_epsilon": 1.0e5,
        "drive_brake_penalty": 200.0,
    },
    "no-rates": {
        "enforce_complementarity": True,
        "enforce_rates": False,
        "complementarity_epsilon": EPS_DRIVE_BRAKE,
        "drive_brake_penalty": 20.0,
    },
    "relaxed": {
        "enforce_complementarity": False,
        "enforce_rates": False,
        "complementarity_epsilon": 1.0e9,
        "drive_brake_penalty": 200.0,
    },
}


def _unscale_state(q):
    return [
        scaling["v"] * q[STATE["v"]],
        scaling["beta"] * q[STATE["beta"]],
        scaling["omega_z"] * q[STATE["omega_z"]],
        scaling["n"] * q[STATE["n"]],
        scaling["xi"] * q[STATE["xi"]],
    ]


def _unscale_control(u):
    return [
        scaling["delta"] * u[CONTROL["delta"]],
        scaling["F_drive"] * u[CONTROL["F_drive"]],
        scaling["F_brake"] * u[CONTROL["F_brake"]],
        scaling["Gamma_y"] * u[CONTROL["Gamma_y"]],
    ]


def _scale_dynamics(f_phys):
    return (
        f_phys[0] / scaling["v"],
        f_phys[1] / scaling["beta"],
        f_phys[2] / scaling["omega_z"],
        f_phys[3] / scaling["n"],
        f_phys[4] / scaling["xi"],
    )


class DoubleTrackCollocation(am.Component):
    """Trapezoidal collocation for the five-state double-track model."""

    def __init__(self, ds):
        super().__init__()
        self.add_constant("ds", value=ds)
        self.add_data("kappa1", value=0.0)
        self.add_data("kappa2", value=0.0)
        self.add_input("q1", shape=5)
        self.add_input("q2", shape=5)
        self.add_input("u1", shape=4)
        self.add_input("u2", shape=4)
        self.add_constraint("res", shape=5)

    def _dynamics(self, q, u, kappa):
        return _scale_dynamics(
            arc_length_dynamics(_unscale_state(q), _unscale_control(u), kappa, P)
        )

    def compute(self):
        f1 = self._dynamics(self.inputs["q1"], self.inputs["u1"], self.data["kappa1"])
        f2 = self._dynamics(self.inputs["q2"], self.inputs["u2"], self.data["kappa2"])
        ds = self.constants["ds"]
        self.constraints["res"] = [
            self.inputs["q2"][i] - self.inputs["q1"][i] - 0.5 * ds * (f1[i] + f2[i])
            for i in range(5)
        ]


class DoubleTrackNodeConstraints(am.Component):
    """Per-node tire, power, complementarity, and load-transfer constraints."""

    def __init__(
        self, enforce_complementarity=True, complementarity_epsilon=EPS_DRIVE_BRAKE
    ):
        super().__init__()
        self.complementarity_epsilon = complementarity_epsilon
        self.add_input("q", shape=5)
        self.add_input("u", shape=4)
        self.add_constraint("kamm_fl", lower=float("-inf"), upper=1.0)
        self.add_constraint("kamm_fr", lower=float("-inf"), upper=1.0)
        self.add_constraint("kamm_rl", lower=float("-inf"), upper=1.0)
        self.add_constraint("kamm_rr", lower=float("-inf"), upper=1.0)
        self.add_constraint("power", lower=float("-inf"), upper=1.0)
        if enforce_complementarity:
            self.add_constraint("drive_brake", lower=float("-inf"), upper=1.0)
        self.add_constraint("load_transfer", shape=1)

    def compute(self):
        cons = node_constraints(
            _unscale_state(self.inputs["q"]), _unscale_control(self.inputs["u"]), P
        )
        self.constraints["kamm_fl"] = cons["kamm_fl"]
        self.constraints["kamm_fr"] = cons["kamm_fr"]
        self.constraints["kamm_rl"] = cons["kamm_rl"]
        self.constraints["kamm_rr"] = cons["kamm_rr"]
        self.constraints["power"] = cons["power"] / P.P_max
        if "drive_brake" in self.constraints:
            self.constraints["drive_brake"] = (
                cons["drive_brake_product"] / self.complementarity_epsilon
            )
        self.constraints["load_transfer"] = [
            cons["lateral_load_transfer_residual"] / scaling["Gamma_y"]
        ]


class LapTimeObjective(am.Component):
    """Trapezoidal integration of dt/ds over one interval."""

    def __init__(self, ds):
        super().__init__()
        self.add_constant("ds", value=ds)
        self.add_data("kappa1", value=0.0)
        self.add_data("kappa2", value=0.0)
        self.add_input("q1", shape=5)
        self.add_input("q2", shape=5)
        self.add_objective("obj")

    def compute(self):
        sf1 = slowness_factor(_unscale_state(self.inputs["q1"]), self.data["kappa1"])
        sf2 = slowness_factor(_unscale_state(self.inputs["q2"]), self.data["kappa2"])
        self.objective["obj"] = 0.5 * self.constants["ds"] * (sf1 + sf2)


class ControlSmoothing(am.Component):
    """Small regularization on steering and net longitudinal force changes."""

    def __init__(self):
        super().__init__()
        self.add_input("u1", shape=4)
        self.add_input("u2", shape=4)
        self.add_objective("reg")

    def compute(self):
        d_delta = scaling["delta"] * (self.inputs["u2"][0] - self.inputs["u1"][0])
        f1 = (
            scaling["F_drive"] * self.inputs["u1"][1]
            + scaling["F_brake"] * self.inputs["u1"][2]
        )
        f2 = (
            scaling["F_drive"] * self.inputs["u2"][1]
            + scaling["F_brake"] * self.inputs["u2"][2]
        )
        self.objective["reg"] = REG_STEER * d_delta * d_delta + REG_LONG * (f2 - f1) * (
            f2 - f1
        )


class LongitudinalCommandPenalty(am.Component):
    """Softly discourage redundant simultaneous drive and brake commands."""

    def __init__(self, overlap_weight):
        super().__init__()
        self.add_constant("overlap_weight", value=overlap_weight)
        self.add_input("u", shape=4)
        self.add_objective("reg")

    def compute(self):
        drive_norm = (
            scaling["F_drive"] * self.inputs["u"][CONTROL["F_drive"]]
        ) / P.F_drive_max
        brake_norm = (
            -scaling["F_brake"] * self.inputs["u"][CONTROL["F_brake"]]
        ) / (-P.F_brake_min)
        overlap = drive_norm * brake_norm
        effort = drive_norm * drive_norm + brake_norm * brake_norm
        self.objective["reg"] = (
            REG_LONG_EFFORT * effort
            + self.constants["overlap_weight"]
            * REG_DRIVE_BRAKE_OVERLAP
            * overlap
            * overlap
        )


class ActuatorRateConstraints(am.Component):
    """Arc-length actuator rate limits converted to approximate time rates."""

    def __init__(self, ds):
        super().__init__()
        self.add_data("kappa", value=0.0)
        self.add_constant("ds", value=ds)
        self.add_input("q_mid", shape=5)
        self.add_input("u1", shape=4)
        self.add_input("u2", shape=4)
        self.add_constraint("delta_rate", lower=-1.0, upper=1.0)
        self.add_constraint("drive_rate", lower=-1.0, upper=1.0)
        self.add_constraint("brake_rate", lower=-1.0, upper=1.0)

    def compute(self):
        sf = slowness_factor(_unscale_state(self.inputs["q_mid"]), self.data["kappa"])
        dt = self.constants["ds"] * sf
        self.constraints["delta_rate"] = (
            scaling["delta"]
            * (self.inputs["u2"][0] - self.inputs["u1"][0])
            / dt
            / MAX_DELTA_RATE
        )
        self.constraints["drive_rate"] = (
            scaling["F_drive"]
            * (self.inputs["u2"][1] - self.inputs["u1"][1])
            / dt
            / MAX_DRIVE_RATE
        )
        self.constraints["brake_rate"] = (
            scaling["F_brake"]
            * (self.inputs["u2"][2] - self.inputs["u1"][2])
            / dt
            / MAX_BRAKE_RATE
        )


def create_doubletrack_model(module_name, num_intervals, ds, stage="full", config=None):
    if config is None:
        config = STAGE_CONFIGS[stage]
    model = am.Model(module_name)
    model.add_component("colloc", num_intervals, DoubleTrackCollocation(ds))
    model.add_component(
        "nc",
        num_intervals + 1,
        DoubleTrackNodeConstraints(
            enforce_complementarity=config["enforce_complementarity"],
            complementarity_epsilon=config["complementarity_epsilon"],
        ),
    )
    model.add_component("time_obj", num_intervals, LapTimeObjective(ds))
    model.add_component("smooth", num_intervals, ControlSmoothing())
    model.add_component(
        "long_cmd",
        num_intervals + 1,
        LongitudinalCommandPenalty(config["drive_brake_penalty"]),
    )
    if config["enforce_rates"]:
        model.add_component("rate", num_intervals, ActuatorRateConstraints(ds))

    for i in range(5):
        model.link(f"colloc.q2[:{num_intervals-1}, {i}]", f"colloc.q1[1:, {i}]")
        model.link(f"colloc.q2[{num_intervals-1}, {i}]", f"colloc.q1[0, {i}]")
        model.link(f"colloc.q1[:, {i}]", f"nc.q[:{num_intervals}, {i}]")
        model.link(f"colloc.q2[{num_intervals-1}, {i}]", f"nc.q[{num_intervals}, {i}]")
        model.link(f"colloc.q1[:, {i}]", f"time_obj.q1[:, {i}]")
        model.link(f"colloc.q2[:, {i}]", f"time_obj.q2[:, {i}]")
        if config["enforce_rates"]:
            model.link(f"colloc.q1[:, {i}]", f"rate.q_mid[:, {i}]")

    for i in range(4):
        model.link(f"colloc.u2[:{num_intervals-1}, {i}]", f"colloc.u1[1:, {i}]")
        model.link(f"colloc.u2[{num_intervals-1}, {i}]", f"colloc.u1[0, {i}]")
        model.link(f"colloc.u1[:, {i}]", f"nc.u[:{num_intervals}, {i}]")
        model.link(f"colloc.u2[{num_intervals-1}, {i}]", f"nc.u[{num_intervals}, {i}]")
        model.link(f"colloc.u1[:, {i}]", f"long_cmd.u[:{num_intervals}, {i}]")
        model.link(
            f"colloc.u2[{num_intervals-1}, {i}]",
            f"long_cmd.u[{num_intervals}, {i}]",
        )
        model.link(f"colloc.u1[:, {i}]", f"smooth.u1[:, {i}]")
        model.link(f"colloc.u2[:, {i}]", f"smooth.u2[:, {i}]")
        if config["enforce_rates"]:
            model.link(f"colloc.u1[:, {i}]", f"rate.u1[:, {i}]")
            model.link(f"colloc.u2[:, {i}]", f"rate.u2[:, {i}]")

    return model


def set_default_alias_bounds(model, lower, upper, include_rates=True):
    for name in ("colloc.q1", "colloc.q2", "colloc.u1", "colloc.u2", "nc.q", "nc.u"):
        lower[name] = -float("inf")
        upper[name] = float("inf")
    alias_names = [
        "time_obj.q1",
        "time_obj.q2",
        "smooth.u1",
        "smooth.u2",
        "long_cmd.u",
    ]
    if include_rates:
        alias_names += ["rate.q_mid", "rate.u1", "rate.u2"]
    for name in alias_names:
        lower[name] = -float("inf")
        upper[name] = float("inf")


def apply_bounds(lower, upper, track, kappa_nodes, num_intervals):
    for end in ("1", "2"):
        lower[f"colloc.q{end}[:, {STATE['v']}]"] = 1.0 / scaling["v"]
        upper[f"colloc.q{end}[:, {STATE['v']}]"] = P.v_max / scaling["v"]
        lower[f"colloc.q{end}[:, {STATE['beta']}]"] = -BETA_MAX / scaling["beta"]
        upper[f"colloc.q{end}[:, {STATE['beta']}]"] = BETA_MAX / scaling["beta"]
        lower[f"colloc.q{end}[:, {STATE['omega_z']}]"] = -2.0 / scaling["omega_z"]
        upper[f"colloc.q{end}[:, {STATE['omega_z']}]"] = 2.0 / scaling["omega_z"]
        lower[f"colloc.q{end}[:, {STATE['xi']}]"] = -XI_MAX / scaling["xi"]
        upper[f"colloc.q{end}[:, {STATE['xi']}]"] = XI_MAX / scaling["xi"]
        lower[f"colloc.u{end}[:, {CONTROL['delta']}]"] = -P.delta_max / scaling["delta"]
        upper[f"colloc.u{end}[:, {CONTROL['delta']}]"] = P.delta_max / scaling["delta"]
        lower[f"colloc.u{end}[:, {CONTROL['F_drive']}]"] = 0.0
        upper[f"colloc.u{end}[:, {CONTROL['F_drive']}]"] = (
            P.F_drive_max / scaling["F_drive"]
        )
        lower[f"colloc.u{end}[:, {CONTROL['F_brake']}]"] = (
            P.F_brake_min / scaling["F_brake"]
        )
        upper[f"colloc.u{end}[:, {CONTROL['F_brake']}]"] = 0.0
        lower[f"colloc.u{end}[:, {CONTROL['Gamma_y']}]"] = (
            -GAMMA_Y_MAX / scaling["Gamma_y"]
        )
        upper[f"colloc.u{end}[:, {CONTROL['Gamma_y']}]"] = (
            GAMMA_Y_MAX / scaling["Gamma_y"]
        )

    kappa_margin = 0.9
    for end, w_r, w_l, kn in [
        (
            "1",
            track.w_right[:num_intervals],
            track.w_left[:num_intervals],
            kappa_nodes[:num_intervals],
        ),
        ("2", track.w_right[1:], track.w_left[1:], kappa_nodes[1:]),
    ]:
        n_lo = (-w_r + 0.5 * P.b_veh) / scaling["n"]
        n_hi = (w_l - 0.5 * P.b_veh) / scaling["n"]
        for i, k in enumerate(kn):
            if abs(k) > 1.0e-6:
                n_sing = kappa_margin / (k * scaling["n"])
                if k > 0:
                    n_hi[i] = min(n_hi[i], n_sing)
                else:
                    n_lo[i] = max(n_lo[i], n_sing)
        lower[f"colloc.q{end}[:, {STATE['n']}]"] = n_lo
        upper[f"colloc.q{end}[:, {STATE['n']}]"] = n_hi


def initial_guess(model, track, kappa_nodes, num_intervals):
    x = model.create_vector()
    x[:] = 0.0
    profile = build_doubletrack_initial_guess(track, P)
    states = profile.states
    controls = profile.controls

    x[f"colloc.q1[:, {STATE['v']}]"] = states[:num_intervals, 0] / scaling["v"]
    x[f"colloc.q2[:, {STATE['v']}]"] = states[1:, 0] / scaling["v"]
    x[f"colloc.q1[:, {STATE['omega_z']}]"] = (
        states[:num_intervals, 2] / scaling["omega_z"]
    )
    x[f"colloc.q2[:, {STATE['omega_z']}]"] = states[1:, 2] / scaling["omega_z"]
    x[f"colloc.u1[:, {CONTROL['delta']}]"] = (
        controls[:num_intervals, 0] / scaling["delta"]
    )
    x[f"colloc.u2[:, {CONTROL['delta']}]"] = controls[1:, 0] / scaling["delta"]
    x[f"colloc.u1[:, {CONTROL['F_drive']}]"] = (
        controls[:num_intervals, 1] / scaling["F_drive"]
    )
    x[f"colloc.u2[:, {CONTROL['F_drive']}]"] = controls[1:, 1] / scaling["F_drive"]
    x[f"colloc.u1[:, {CONTROL['F_brake']}]"] = (
        controls[:num_intervals, 2] / scaling["F_brake"]
    )
    x[f"colloc.u2[:, {CONTROL['F_brake']}]"] = controls[1:, 2] / scaling["F_brake"]
    x[f"colloc.u1[:, {CONTROL['Gamma_y']}]"] = (
        controls[:num_intervals, 3] / scaling["Gamma_y"]
    )
    x[f"colloc.u2[:, {CONTROL['Gamma_y']}]"] = controls[1:, 3] / scaling["Gamma_y"]
    return x


def _scale_state_matrix(states):
    out = np.asarray(states, dtype=float).copy()
    out[:, STATE["v"]] /= scaling["v"]
    out[:, STATE["beta"]] /= scaling["beta"]
    out[:, STATE["omega_z"]] /= scaling["omega_z"]
    out[:, STATE["n"]] /= scaling["n"]
    out[:, STATE["xi"]] /= scaling["xi"]
    return out


def _scale_control_matrix(controls):
    out = np.asarray(controls, dtype=float).copy()
    out[:, CONTROL["delta"]] /= scaling["delta"]
    out[:, CONTROL["F_drive"]] /= scaling["F_drive"]
    out[:, CONTROL["F_brake"]] /= scaling["F_brake"]
    out[:, CONTROL["Gamma_y"]] /= scaling["Gamma_y"]
    return out


def _resample_periodic(values, old_s, new_s):
    values = np.asarray(values, dtype=float)
    old_s = np.asarray(old_s, dtype=float)
    new_s = np.asarray(new_s, dtype=float)
    out = np.empty((len(new_s), values.shape[1]))
    for j in range(values.shape[1]):
        out[:, j] = np.interp(new_s, old_s, values[:, j])
    out[-1, :] = out[0, :]
    return out


def apply_warm_start(x, warm_start_path, track, num_intervals):
    payload = json.loads(Path(warm_start_path).read_text())
    states = np.asarray(payload["states"], dtype=float)
    controls = np.asarray(payload["controls"], dtype=float)
    old_s = np.asarray(payload.get("s", np.linspace(0.0, track.s_total, len(states))))
    new_s = np.linspace(0.0, track.s_total, num_intervals + 1)
    if len(states) != num_intervals + 1:
        states = _resample_periodic(states, old_s, new_s)
        controls = _resample_periodic(controls, old_s, new_s)
    states = _scale_state_matrix(states)
    controls = _scale_control_matrix(controls)
    x["colloc.q1"] = states[:num_intervals, :]
    x["colloc.q2"] = states[1:, :]
    x["colloc.u1"] = controls[:num_intervals, :]
    x["colloc.u2"] = controls[1:, :]


def save_solution(path, track, q, u, opt_data, lap_time, args):
    payload = {
        "track": track.name,
        "s_total": float(track.s_total),
        "s": np.linspace(0.0, track.s_total, len(q)).tolist(),
        "states": [
            [
                float(row[STATE["v"]] * scaling["v"]),
                float(row[STATE["beta"]] * scaling["beta"]),
                float(row[STATE["omega_z"]] * scaling["omega_z"]),
                float(row[STATE["n"]] * scaling["n"]),
                float(row[STATE["xi"]] * scaling["xi"]),
            ]
            for row in q
        ],
        "controls": [
            [
                float(row[CONTROL["delta"]] * scaling["delta"]),
                float(row[CONTROL["F_drive"]] * scaling["F_drive"]),
                float(row[CONTROL["F_brake"]] * scaling["F_brake"]),
                float(row[CONTROL["Gamma_y"]] * scaling["Gamma_y"]),
            ]
            for row in u
        ],
        "lap_time": float(lap_time),
        "converged": bool(opt_data.get("converged", False)),
        "iterations": len(opt_data.get("iterations", [])),
        "stage": args.stage,
        "intervals": args.intervals,
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--track", choices=["berlin", "monza", "oval"], default="oval")
    parser.add_argument("--stage", choices=sorted(STAGE_CONFIGS), default="full")
    parser.add_argument("--intervals", type=int, default=100)
    parser.add_argument("--max-iterations", type=int, default=300)
    parser.add_argument("--initial-barrier", type=float, default=1.0e-1)
    parser.add_argument(
        "--drive-brake-penalty",
        type=float,
        default=None,
        help="Override the stage default soft drive/brake overlap penalty.",
    )
    parser.add_argument(
        "--complementarity-epsilon",
        type=float,
        default=None,
        help="Override the stage default drive/brake complementarity epsilon.",
    )
    parser.add_argument(
        "--barrier-strategy",
        choices=["monotone", "quality_function"],
        default="monotone",
    )
    parser.add_argument(
        "--init-least-squares-multipliers",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--convergence-tolerance", type=float, default=1.0e-6)
    parser.add_argument("--acceptable-tol", type=float, default=1.0e-6)
    parser.add_argument("--acceptable-iter", type=int, default=15)
    parser.add_argument("--acceptable-dual-inf-tol", type=float, default=1.0e10)
    parser.add_argument("--acceptable-constr-viol-tol", type=float, default=1.0e-2)
    parser.add_argument("--acceptable-compl-inf-tol", type=float, default=1.0e-2)
    parser.add_argument("--max-line-search-iterations", type=int, default=30)
    parser.add_argument(
        "--verbose-barrier",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--warm-start", type=Path, default=None)
    parser.add_argument("--save-solution", type=Path, default=None)
    args = parser.parse_args()

    num_intervals = args.intervals
    num_nodes = num_intervals + 1
    if args.track == "berlin":
        track = berlin_2018(num_nodes)
    elif args.track == "monza":
        track = monza_1922(num_nodes)
    else:
        track = oval_dymos(num_nodes)
    ds = track.s_total / num_intervals
    print(
        f"Track: {track.name}, length={track.s_total:.2f} m, intervals={num_intervals}"
    )

    config = dict(STAGE_CONFIGS[args.stage])
    if args.drive_brake_penalty is not None:
        config["drive_brake_penalty"] = args.drive_brake_penalty
    if args.complementarity_epsilon is not None:
        config["complementarity_epsilon"] = args.complementarity_epsilon
    penalty_tag = ""
    if args.drive_brake_penalty is not None:
        penalty_tag = f"_dbp{args.drive_brake_penalty:g}".replace(".", "p")
    comp_tag = ""
    if args.complementarity_epsilon is not None:
        comp_tag = f"_eps{args.complementarity_epsilon:g}".replace(".", "p")
    module_name = (
        f"doubletrack_racecar_{args.stage.replace('-', '_')}_{num_intervals}"
        f"{penalty_tag}{comp_tag}"
    )
    model = create_doubletrack_model(
        module_name, num_intervals, ds, stage=args.stage, config=config
    )
    if args.build:
        model.build_module(source_dir=Path(__file__).resolve().parent)
    model.initialize(order_type=am.OrderingType.AMD)
    print(f"Variables: {model.num_variables}, Constraints: {model.num_constraints}")

    data = model.get_data_vector()
    for i in range(num_intervals):
        data[f"colloc.kappa1[{i}]"] = track.kappa[i]
        data[f"colloc.kappa2[{i}]"] = track.kappa[i + 1]
        data[f"time_obj.kappa1[{i}]"] = track.kappa[i]
        data[f"time_obj.kappa2[{i}]"] = track.kappa[i + 1]
        if config["enforce_rates"]:
            data[f"rate.kappa[{i}]"] = 0.5 * (track.kappa[i] + track.kappa[i + 1])

    x = initial_guess(model, track, track.kappa, num_intervals)
    if args.warm_start is not None:
        apply_warm_start(x, args.warm_start, track, num_intervals)
    lower = model.create_vector()
    upper = model.create_vector()
    set_default_alias_bounds(model, lower, upper, include_rates=config["enforce_rates"])
    apply_bounds(lower, upper, track, track.kappa, num_intervals)

    opt = am.Optimizer(model, x, lower=lower, upper=upper, solver="amigo")
    try:
        opt_data = opt.optimize(
            {
                "initial_barrier_param": args.initial_barrier,
                "max_iterations": args.max_iterations,
                "max_line_search_iterations": args.max_line_search_iterations,
                "convergence_tolerance": args.convergence_tolerance,
                "init_least_squares_multipliers": args.init_least_squares_multipliers,
                "barrier_strategy": args.barrier_strategy,
                "filter_line_search": True,
                "verbose_barrier": args.verbose_barrier,
                "acceptable_tol": args.acceptable_tol,
                "acceptable_iter": args.acceptable_iter,
                "acceptable_dual_inf_tol": args.acceptable_dual_inf_tol,
                "acceptable_constr_viol_tol": args.acceptable_constr_viol_tol,
                "acceptable_compl_inf_tol": args.acceptable_compl_inf_tol,
            }
        )
    except RuntimeError as err:
        print(f"\nOptimizer stopped with RuntimeError: {err}")
        opt_data = {"converged": False, "iterations": []}

    q = np.vstack([np.array(x["colloc.q1[0]"]).reshape(1, 5), np.array(x["colloc.q2"])])
    u = np.vstack([np.array(x["colloc.u1[0]"]).reshape(1, 4), np.array(x["colloc.u2"])])
    v = q[:, STATE["v"]] * scaling["v"]
    beta = q[:, STATE["beta"]] * scaling["beta"]
    n = q[:, STATE["n"]] * scaling["n"]
    xi = q[:, STATE["xi"]] * scaling["xi"]
    delta = u[:, CONTROL["delta"]] * scaling["delta"]
    drive = u[:, CONTROL["F_drive"]] * scaling["F_drive"]
    brake = u[:, CONTROL["F_brake"]] * scaling["F_brake"]
    path_factor = 1.0 - n * track.kappa
    heading_factor = np.cos(beta + xi)
    kamm = {wheel: [] for wheel in ("fl", "fr", "rl", "rr")}
    power_ratio = []
    drive_brake_ratio = []
    load_transfer = []
    for q_node, u_node in zip(q, u):
        state = _unscale_state(q_node)
        control = _unscale_control(u_node)
        cons = node_constraints(state, control, P)
        for wheel in kamm:
            kamm[wheel].append(float(cons[f"kamm_{wheel}"]))
        power_ratio.append(float(cons["power"] / P.P_max))
        drive_brake_ratio.append(
            float(cons["drive_brake_product"] / EPS_DRIVE_BRAKE)
        )
        load_transfer.append(
            float(cons["lateral_load_transfer_residual"] / scaling["Gamma_y"])
        )
    lap_time = 0.0
    for i in range(num_intervals):
        q1 = q[i, :]
        q2 = q[i + 1, :]
        state1 = [
            q1[STATE["v"]] * scaling["v"],
            q1[STATE["beta"]] * scaling["beta"],
            q1[STATE["omega_z"]] * scaling["omega_z"],
            q1[STATE["n"]] * scaling["n"],
            q1[STATE["xi"]] * scaling["xi"],
        ]
        state2 = [
            q2[STATE["v"]] * scaling["v"],
            q2[STATE["beta"]] * scaling["beta"],
            q2[STATE["omega_z"]] * scaling["omega_z"],
            q2[STATE["n"]] * scaling["n"],
            q2[STATE["xi"]] * scaling["xi"],
        ]
        sf1 = slowness_factor(state1, track.kappa[i])
        sf2 = slowness_factor(state2, track.kappa[i + 1])
        lap_time += 0.5 * ds * (sf1 + sf2)

    print(f"\nConverged: {opt_data['converged']}")
    print(f"Iterations: {len(opt_data['iterations'])}")
    print(f"Lap time: {lap_time:.4f} s")
    print(f"Speed: [{v.min():.2f}, {v.max():.2f}] m/s")
    print(f"beta: [{np.degrees(beta.min()):.2f}, {np.degrees(beta.max()):.2f}] deg")
    print(f"n: [{n.min():.3f}, {n.max():.3f}] m")
    print(f"xi: [{np.degrees(xi.min()):.2f}, {np.degrees(xi.max()):.2f}] deg")
    print(f"delta: [{np.degrees(delta.min()):.2f}, {np.degrees(delta.max()):.2f}] deg")
    print(f"drive: [{drive.min():.1f}, {drive.max():.1f}] N")
    print(f"brake: [{brake.min():.1f}, {brake.max():.1f}] N")
    print(f"min(1 - n*kappa): {path_factor.min():.6f}")
    print(f"min(cos(beta + xi)): {heading_factor.min():.6f}")
    for wheel in ("fl", "fr", "rl", "rr"):
        print(f"max Kamm {wheel}: {max(kamm[wheel]):.3f}")
    print(f"max power ratio: {max(power_ratio):.3f}")
    print(f"max drive/brake ratio: {max(drive_brake_ratio):.3f}")
    print(f"max |load-transfer residual|: {max(abs(vv) for vv in load_transfer):.3e}")
    print("Periodicity:")
    for name, idx, scale in [
        ("v", STATE["v"], scaling["v"]),
        ("beta", STATE["beta"], scaling["beta"]),
        ("omega_z", STATE["omega_z"], scaling["omega_z"]),
        ("n", STATE["n"], scaling["n"]),
        ("xi", STATE["xi"], scaling["xi"]),
    ]:
        print(f"  {name}: {q[0, idx] * scale:.8f} vs {q[-1, idx] * scale:.8f}")

    with open("doubletrack_opt_data.json", "w") as fp:
        json.dump(opt_data, fp, indent=2)
    if args.save_solution is not None:
        save_solution(args.save_solution, track, q, u, opt_data, lap_time, args)


if __name__ == "__main__":
    main()
