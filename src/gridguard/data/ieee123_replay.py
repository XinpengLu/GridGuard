"""IEEE123 task-set replay adapter for the market simulator.

This adapter treats the bundled ``benchmarks/ieee123/task_set`` data as a realistic
benchmark trace source rather than a household smart-meter dataset. Each
episode draws one task folder, one load scenario, one solar scenario, one
wind scenario, one topology label, and a subset of module columns. The
resulting 96-step renewable and load trajectories are mapped into the current
``Prosumer`` interface without changing the market mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..markets.prosumer import BatteryParams, Prosumer
from ..paths import DEFAULT_IEEE123_TASK_SET_DIR

MODULE_COLUMNS = tuple(f"mod{i}" for i in range(1, 10))
DEFAULT_TASK_IDS = ("task1", "task2", "task3", "task4")
DEFAULT_TOPOLOGY_IDS = (1, 2, 3, 4, 5)


def default_task_set_root() -> Path:
    return DEFAULT_IEEE123_TASK_SET_DIR


def _load_module_matrix(path: Path, n_intervals: int) -> np.ndarray:
    data = np.genfromtxt(
        path,
        delimiter=",",
        names=True,
        dtype=np.float32,
        encoding="utf-8",
    )
    matrix = np.column_stack([data[column][:n_intervals] for column in MODULE_COLUMNS])
    return np.asarray(matrix, dtype=np.float32)


@lru_cache(maxsize=64)
def _load_task_bundle_cached(root: str, task_id: str, n_intervals: int) -> dict:
    task_dir = Path(root) / task_id
    return {
        "loads": {
            idx: _load_module_matrix(task_dir / f"load{idx}_new.csv", n_intervals)
            for idx in range(1, 6)
        },
        "solars": {
            idx: _load_module_matrix(task_dir / f"solar{idx}_new.csv", n_intervals)
            for idx in range(1, 4)
        },
        "winds": {
            idx: _load_module_matrix(task_dir / f"wind{idx}_new.csv", n_intervals)
            for idx in range(1, 3)
        },
        "prices": _load_module_matrix(task_dir / "price_new.csv", n_intervals),
    }


@dataclass(frozen=True)
class IEEE123ReplayConfig:
    root: Path = default_task_set_root()
    task_ids: tuple[str, ...] = DEFAULT_TASK_IDS
    topology_ids: tuple[int, ...] = DEFAULT_TOPOLOGY_IDS
    n_intervals: int = 96
    load_scale_range_kw: tuple[float, float] = (5.0, 9.5)
    pv_capacity_range_kw: tuple[float, float] = (1.5, 5.0)
    wind_capacity_range_kw: tuple[float, float] = (0.0, 2.5)
    battery_capacity_choices_kwh: tuple[float, ...] = (3.0, 4.0, 4.0, 6.0, 8.0, 10.0)
    pv_penetration: float = 0.65
    wind_penetration: float = 0.25
    max_load_kw: float = 15.0
    max_generation_kw: float = 10.0


class IEEE123TaskSetReplay:
    """Sample long-horizon replay episodes from the IEEE123 task bundle."""

    def __init__(self, config: IEEE123ReplayConfig | None = None):
        self.config = config or IEEE123ReplayConfig()

    def _bundle(self, task_id: str) -> dict:
        return _load_task_bundle_cached(
            str(self.config.root),
            task_id,
            self.config.n_intervals,
        )

    def _sample_indices(self, rng: np.random.Generator, n_prosumers: int) -> np.ndarray:
        replace = n_prosumers > len(MODULE_COLUMNS)
        return rng.choice(len(MODULE_COLUMNS), size=n_prosumers, replace=replace)

    def sample_episode(
        self,
        n_prosumers: int,
        n_intervals: int,
        seed: int,
    ) -> tuple[list[Prosumer], dict]:
        if n_intervals != self.config.n_intervals:
            raise ValueError(
                f"IEEE123 replay expects n_intervals={self.config.n_intervals}, got {n_intervals}."
            )

        rng = np.random.default_rng(seed)
        task_id = str(rng.choice(self.config.task_ids))
        topology_id = int(rng.choice(self.config.topology_ids))
        load_variant = int(rng.integers(1, 6))
        solar_variant = int(rng.integers(1, 4))
        wind_variant = int(rng.integers(1, 3))
        module_indices = self._sample_indices(rng, n_prosumers)

        bundle = self._bundle(task_id)
        load_matrix = bundle["loads"][load_variant]
        solar_matrix = bundle["solars"][solar_variant]
        wind_matrix = bundle["winds"][wind_variant]
        price_matrix = bundle["prices"]

        prosumers: list[Prosumer] = []
        module_names = []
        renewable_peaks = []
        avg_loads = []
        price_means = []

        for agent_id, module_idx in enumerate(module_indices):
            module_name = MODULE_COLUMNS[int(module_idx)]
            module_names.append(module_name)

            load_scale = float(
                rng.uniform(*self.config.load_scale_range_kw)
                * (1.0 + 0.05 * rng.standard_normal())
            )
            pv_capacity = (
                float(rng.uniform(*self.config.pv_capacity_range_kw))
                if rng.random() < self.config.pv_penetration
                else 0.0
            )
            wind_capacity = (
                float(rng.uniform(*self.config.wind_capacity_range_kw))
                if rng.random() < self.config.wind_penetration
                else 0.0
            )

            load_profile = np.clip(
                load_matrix[:, module_idx] * load_scale,
                0.05,
                self.config.max_load_kw,
            ).astype(np.float32)
            renewable_profile = np.clip(
                solar_matrix[:, module_idx] * pv_capacity
                + wind_matrix[:, module_idx] * wind_capacity,
                0.0,
                self.config.max_generation_kw,
            ).astype(np.float32)

            battery_capacity = float(rng.choice(self.config.battery_capacity_choices_kwh))
            battery = BatteryParams(
                capacity_kwh=battery_capacity,
                max_charge_kw=min(3.0, 0.5 * battery_capacity),
                max_discharge_kw=min(3.0, 0.5 * battery_capacity),
                efficiency=0.95,
                soc_min=0.1,
                soc_max=0.9,
            )

            prosumer = Prosumer(
                id=agent_id,
                load_profile=load_profile,
                pv_profile=renewable_profile,
                battery=battery,
                has_ev=False,
            )
            prosumer.reset(rng)
            prosumers.append(prosumer)

            renewable_peaks.append(float(np.max(renewable_profile)))
            avg_loads.append(float(np.mean(load_profile)))
            price_means.append(float(np.mean(price_matrix[:, module_idx])))

        metadata = {
            "task_id": task_id,
            "topology_id": topology_id,
            "load_variant": load_variant,
            "solar_variant": solar_variant,
            "wind_variant": wind_variant,
            "module_names": module_names,
            "module_indices": [int(idx) for idx in module_indices.tolist()],
            "mean_external_price": float(np.mean(price_means)),
            "mean_load_kw": float(np.mean(avg_loads)),
            "mean_peak_renewable_kw": float(np.mean(renewable_peaks)),
        }
        return prosumers, metadata

    def make_factory(self):
        def _factory(n_prosumers: int, n_intervals: int, seed: int) -> list[Prosumer]:
            prosumers, _ = self.sample_episode(n_prosumers, n_intervals, seed)
            return prosumers

        return _factory

    def preview(self, n_prosumers: int, seed: int) -> dict:
        prosumers, metadata = self.sample_episode(
            n_prosumers=n_prosumers,
            n_intervals=self.config.n_intervals,
            seed=seed,
        )
        return {
            "metadata": metadata,
            "agents": [
                {
                    "agent_id": prosumer.id,
                    "load_profile": prosumer.load_profile.tolist(),
                    "renewable_profile": prosumer.pv_profile.tolist(),
                    "battery_capacity_kwh": prosumer.battery.capacity_kwh,
                }
                for prosumer in prosumers
            ],
        }


def available_task_ids(root: Path | None = None) -> tuple[str, ...]:
    task_root = root or default_task_set_root()
    return tuple(
        path.name
        for path in sorted(task_root.iterdir())
        if path.is_dir() and path.name.startswith("task")
    )
