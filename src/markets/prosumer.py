"""Prosumer model: household with load, PV, battery, and optional EV."""
import numpy as np
from dataclasses import dataclass, field


@dataclass
class BatteryParams:
    capacity_kwh: float = 10.0
    max_charge_kw: float = 3.0
    max_discharge_kw: float = 3.0
    efficiency: float = 0.95
    soc_min: float = 0.1
    soc_max: float = 0.9


@dataclass
class Prosumer:
    id: int
    load_profile: np.ndarray  # shape (n_intervals,) kW demand
    pv_profile: np.ndarray    # shape (n_intervals,) kW generation
    battery: BatteryParams = field(default_factory=BatteryParams)
    has_ev: bool = False
    ev_deadline: int = 7       # interval by which EV must be charged
    ev_demand_kwh: float = 0.0
    # State
    soc: float = 0.5          # current battery state of charge (fraction)
    cost_per_kwh: float = 0.0 # private marginal cost/value

    def reset(self, rng: np.random.Generator):
        self.soc = rng.uniform(0.3, 0.7)
        self.cost_per_kwh = rng.uniform(0.05, 0.25)
        if self.has_ev:
            self.ev_demand_kwh = rng.uniform(5.0, 20.0)
            self.ev_deadline = rng.integers(4, 8)

    def net_load(self, interval: int) -> float:
        """Positive = needs to buy, negative = can sell."""
        return self.load_profile[interval] - self.pv_profile[interval]

    def feasible_actions(self, interval: int) -> dict:
        """Return bounds on bid_quantity (kW) and charge/discharge."""
        net = self.net_load(interval)
        max_charge = min(self.battery.max_charge_kw,
                         (self.battery.soc_max - self.soc) * self.battery.capacity_kwh)
        max_discharge = min(self.battery.max_discharge_kw,
                            (self.soc - self.battery.soc_min) * self.battery.capacity_kwh)
        return {
            "net_load_kw": net,
            "max_buy_kw": max(0, net) + max_charge,
            "max_sell_kw": max(0, -net) + max_discharge,
            "soc": self.soc,
            "battery_capacity": self.battery.capacity_kwh,
        }

    def apply_action(self, charge_kw: float, dt_hours: float = 0.5):
        """Update battery SOC. charge_kw > 0 = charging, < 0 = discharging."""
        energy = charge_kw * dt_hours
        if charge_kw > 0:
            energy *= self.battery.efficiency
        else:
            energy /= self.battery.efficiency
        self.soc += energy / self.battery.capacity_kwh
        self.soc = np.clip(self.soc, self.battery.soc_min, self.battery.soc_max)


def generate_synthetic_traces(n_prosumers: int, n_intervals: int = 8,
                              seed: int = 42) -> list[Prosumer]:
    """Generate synthetic prosumer profiles for simulation."""
    rng = np.random.default_rng(seed)
    prosumers = []
    load_pattern = _resample_pattern(
        np.array([0.6, 0.5, 0.7, 1.0, 1.2, 1.5, 1.3, 0.8]),
        n_intervals,
    )
    solar_pattern = _resample_pattern(
        np.array([0.0, 0.2, 0.6, 1.0, 1.0, 0.6, 0.2, 0.0]),
        n_intervals,
    )
    for i in range(n_prosumers):
        # Residential load: 1-4 kW with daily pattern
        base_load = rng.uniform(1.0, 4.0)
        load = base_load * load_pattern * (1 + 0.1 * rng.standard_normal(n_intervals))
        load = np.clip(load, 0.1, 8.0)

        # PV: 0-5 kW peak with solar curve
        pv_peak = rng.uniform(0, 5.0)
        pv = pv_peak * solar_pattern * (1 + 0.05 * rng.standard_normal(n_intervals))
        pv = np.clip(pv, 0, 10.0)

        has_ev = rng.random() < 0.3
        p = Prosumer(id=i, load_profile=load, pv_profile=pv, has_ev=has_ev)
        p.reset(rng)
        prosumers.append(p)
    return prosumers


def _resample_pattern(pattern: np.ndarray, n_intervals: int) -> np.ndarray:
    if n_intervals <= 0:
        raise ValueError(f"n_intervals must be positive, got {n_intervals}.")
    if n_intervals == len(pattern):
        return pattern
    old_x = np.linspace(0.0, 1.0, len(pattern))
    new_x = np.linspace(0.0, 1.0, n_intervals)
    return np.interp(new_x, old_x, pattern)
