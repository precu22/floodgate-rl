import numpy as np
from gymnasium.utils.env_checker import check_env

from floodrl import FloodGateEnv, Design, make_storm
from floodrl.env import hydraulics
from floodrl.controllers import act


def test_gym_api():
    check_env(FloodGateEnv(), skip_render_check=True)


def test_storms_are_reproducible():
    a, b = make_storm(5), make_storm(5)
    assert np.array_equal(a.sea, b.sea) and np.array_equal(a.inflow_forecast, b.inflow_forecast)


def test_water_balance_closed_gate():
    d = Design()
    level, _ = hydraulics(0.0, 0.0, 0.0, 10.0, 0.0, 0, d)
    assert np.isclose(level, 10.0 * 3600 / d.basin_area)


def test_gate_flows_toward_lower_side():
    d = Design()
    out, back_out = hydraulics(1.0, 0.0, 0.0, 0.0, 1.0, 0, d)
    in_, back_in = hydraulics(0.0, 1.0, 1.0, 0.0, 1.0, 0, d)
    assert out < 1.0 and back_out == 0
    assert in_ > 0.0 and back_in > 0


def test_gate_never_overshoots_equilibrium():
    level, _ = hydraulics(0.01, 0.0, 0.0, 0.0, 1.0, 0, Design(gate_area=1000))
    assert np.isclose(level, 0.0, atol=1e-9)


def test_shield_blocks_opening_into_high_sea():
    env = FloodGateEnv(shield=True)
    env.reset(options={"storm_seed": 1})
    env.level = -0.7
    env.storm.sea[:] = 2.0
    env.storm.sea_forecast[:] = 2.0
    _, _, _, _, info = env.step(act(1.0, 0))
    assert info["shielded"] and info["backflow"] == 0