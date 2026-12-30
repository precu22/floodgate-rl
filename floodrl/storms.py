"""Synthetic compound-flood storms (hourly). Idealized, not calibrated to any real site."""
from dataclasses import dataclass
import numpy as np

HOURS = 72          # episode length
LEADS = (1, 3, 6, 12)
PAD = max(LEADS) + 1

# Ranges are (low, high) of uniform distributions.
SCENARIOS = {
    "nominal":  dict(surge=(0.3, 2.2), rain=(5, 40),  river=(5, 40),  lag=(-12, 12), slr=0.0),
    "extreme":  dict(surge=(2.2, 3.2), rain=(40, 60), river=(40, 60), lag=(-12, 12), slr=0.0),
    "compound": dict(surge=(1.5, 2.2), rain=(30, 40), river=(30, 40), lag=(-2, 2),   slr=0.0),
    "sea_level_rise": dict(surge=(0.3, 2.2), rain=(5, 40), river=(5, 40), lag=(-12, 12), slr=0.5),
}


@dataclass
class Storm:
    sea: np.ndarray            # sea level [m], length HOURS + PAD
    inflow: np.ndarray         # rain runoff + river [m^3/s]
    sea_forecast: np.ndarray   # [hour, lead] noisy forecasts
    inflow_forecast: np.ndarray
    start_level: float         # initial interior water level [m]


def _pulse(t, peak_time, width):
    return np.exp(-0.5 * ((t - peak_time) / width) ** 2)


def make_storm(seed: int, scenario: str = "nominal") -> Storm:
    """The same (seed, scenario) always gives the same storm AND the same forecast errors,
    so every controller is compared on identical conditions."""
    p = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    n = HOURS + PAD
    t = np.arange(n, dtype=float)

    t_surge = rng.uniform(28, 48)
    tide = 0.6 * np.sin(2 * np.pi * t / 12.42 + rng.uniform(0, 2 * np.pi))
    surge = rng.uniform(*p["surge"]) * _pulse(t, t_surge, rng.uniform(4, 10))
    sea = tide + surge + p["slr"]

    rain_mm = rng.uniform(*p["rain"]) * _pulse(t, t_surge + rng.uniform(*p["lag"]), rng.uniform(3, 8))
    rain_q = 0.7 * (rain_mm / 1000 / 3600) * 6e6   # runoff coefficient 0.7, 6 km^2 catchment
    river_q = 5 + rng.uniform(*p["river"]) * _pulse(t, t_surge + rng.uniform(0, 18), rng.uniform(8, 16))
    inflow = np.clip((rain_q + river_q) * np.exp(rng.normal(0, 0.1, n)), 0, None)

    # Forecast error grows with the square root of lead time.
    sea_fc = np.zeros((HOURS, len(LEADS)))
    in_fc = np.zeros((HOURS, len(LEADS)))
    for j, lead in enumerate(LEADS):
        sea_fc[:, j] = sea[lead:lead + HOURS] + rng.normal(0, 0.05 * np.sqrt(lead), HOURS)
        in_fc[:, j] = inflow[lead:lead + HOURS] * np.exp(rng.normal(0, 0.12 * np.sqrt(lead), HOURS))

    return Storm(sea, inflow, sea_fc, in_fc, float(rng.uniform(0.0, 0.4)))