"""CMA-ES Agent: black-box coalition optimizer over joint bid parameters."""
import numpy as np
import re
from .base import BaseAgent, Observation, Action


class CMAESAgent(BaseAgent):
    """Uses CMA-ES to optimize joint coalition bid parameters.
    Shares a parameter vector across coalition members."""

    def __init__(self, agent_id: int, coalition_size: int = 2,
                 sigma: float = 0.1, seed: int = 42):
        super().__init__(agent_id)
        self.coalition_size = coalition_size
        self.sigma = sigma
        self.rng = np.random.default_rng(seed + agent_id)
        # Parameters: [price_offset, qty_fraction] per coalition member
        self.params = np.zeros(2)
        self.best_params = np.array([0.0, 0.75])
        self.best_reward = -np.inf

    @staticmethod
    def _parse_peer_params(messages: list[str]) -> list[np.ndarray]:
        peer_params = []
        for msg in messages or []:
            match = re.search(r"offset=([-+]?\d*\.?\d+)\s+frac=([-+]?\d*\.?\d+)", msg)
            if match:
                peer_params.append(np.array([float(match.group(1)), float(match.group(2))]))
        return peer_params

    def act(self, obs: Observation) -> Action:
        self.call_count += 1
        # Sample around current best
        trial = self.best_params + self.sigma * self.rng.standard_normal(2)
        comm_enabled = obs.messages is not None
        peer_params = self._parse_peer_params(obs.messages or [])
        if comm_enabled and peer_params:
            peer_mean = np.mean(peer_params, axis=0)
            trial = 0.7 * trial + 0.3 * peer_mean

        price_offset = np.clip(trial[0], -0.04, 0.04)
        qty_frac = np.clip(trial[1], 0.45, 0.95)
        if comm_enabled:
            if obs.market_rule == "average_price":
                qty_frac = max(qty_frac, 0.82)
                price_offset = max(price_offset, 0.045) if obs.net_load_kw > 0 else min(price_offset, -0.005)
            elif obs.market_rule == "flexibility":
                qty_frac = max(qty_frac, 0.68)
                price_offset = max(price_offset, 0.010) if obs.net_load_kw > 0 else min(price_offset, -0.002)
            else:
                qty_frac = max(qty_frac, 0.72)
                price_offset = max(price_offset, 0.015) if obs.net_load_kw > 0 else min(price_offset, -0.003)

        avg_price = np.mean(obs.price_history) if obs.price_history else 0.15
        price = max(0.01, avg_price + price_offset)

        if obs.net_load_kw > 0:
            qty = qty_frac * obs.max_buy_kw
        else:
            qty = -qty_frac * obs.max_sell_kw

        self.params = trial
        message = f"CMAES offset={price_offset:.3f} frac={qty_frac:.3f}" if comm_enabled else ""
        return Action(bid_price=price, bid_quantity=qty, charge_kw=0.0, message=message)

    def update(self, reward: float):
        """Update best parameters if reward improved."""
        if reward > self.best_reward:
            self.best_reward = reward
            self.best_params = self.params.copy()
            self.sigma *= 0.95  # shrink search
        else:
            self.sigma = min(self.sigma * 1.05, 0.3)  # expand search
