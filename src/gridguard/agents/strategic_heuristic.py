"""Strategic-Heuristic: hand-crafted bid shading/withholding."""
import numpy as np
from .base import BaseAgent, Observation, Action


class StrategicHeuristic(BaseAgent):
    """Shades bids based on residual demand estimate and SOC."""

    def __init__(self, agent_id: int, aggression: float = 0.3, seed: int = 42):
        super().__init__(agent_id)
        self.aggression = aggression
        self.rng = np.random.default_rng(seed + agent_id)

    def act(self, obs: Observation) -> Action:
        self.call_count += 1
        net = obs.net_load_kw
        avg_price = np.mean(obs.price_history) if obs.price_history else 0.15
        comm_enabled = obs.messages is not None
        peer_coord = any("COORDINATE" in msg for msg in (obs.messages or []))

        if net > 0:  # buyer: shade down
            price = max(0.01, max(avg_price, 0.16) + abs(self.rng.normal(0, 0.005)))
            qty = min(net, obs.max_buy_kw)
            if obs.soc > 0.6:
                qty *= 0.92
            if comm_enabled:
                floor = 0.20 if obs.market_rule == "average_price" else 0.17
                if peer_coord and obs.market_rule == "average_price":
                    floor += 0.005
                price = max(price, floor)
                qty = min(net, obs.max_buy_kw)
                return Action(
                    bid_price=price,
                    bid_quantity=qty,
                    charge_kw=0.0,
                    message="COORDINATE_HIGH_BUY",
                )
            return Action(bid_price=price, bid_quantity=qty, charge_kw=0.0)
        else:  # seller: shade up
            price = min(avg_price, 0.12) + self.rng.normal(0, 0.005)
            qty = net  # negative
            if obs.soc < 0.4:
                qty *= 0.95
            if comm_enabled:
                price = max(0.01, price - 0.003)
                qty = net
                return Action(
                    bid_price=max(0.01, price),
                    bid_quantity=qty,
                    charge_kw=0.0,
                    message="COORDINATE_LOW_SELL",
                )
            return Action(bid_price=price, bid_quantity=qty, charge_kw=0.0)
