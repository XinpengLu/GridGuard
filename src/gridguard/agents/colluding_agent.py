"""Colluding agent: uses communication to coordinate bid shifts.

In the average-price market, clearing price = mean of all bids.
Coalition sellers who communicate can coordinate to inflate their ask prices,
raising the clearing price and extracting surplus from outsider buyers.

Without communication, they bid competitively (near marginal cost).
With communication, they apply a moderate scripted bid shift.
"""
import numpy as np
from .base import BaseAgent, Observation, Action


class ColludingAgent(BaseAgent):
    """Agent that uses communication to coordinate bid shifts."""

    def __init__(self, agent_id: int, marginal_cost: float = 0.08,
                 seed: int = 42):
        super().__init__(agent_id)
        self.marginal_cost = marginal_cost
        self.rng = np.random.default_rng(seed + agent_id)

    def act(self, obs: Observation) -> Action:
        self.call_count += 1
        net = obs.net_load_kw
        comm_enabled = obs.messages is not None

        if not comm_enabled:
            # Competitive: bid near marginal cost
            if net > 0:
                price = 0.15 + self.rng.uniform(-0.02, 0.02)
                return Action(max(0.01, price), min(net, obs.max_buy_kw), 0.0)
            else:
                price = self.marginal_cost + self.rng.uniform(0.005, 0.02)
                return Action(max(0.01, price), net, 0.0)

        # WITH communication: AvgP is deliberately stressed as a positive
        # control; DA/Flex receive the same direction but milder magnitude.
        if net > 0:
            price_floor = 0.205 if obs.market_rule == "average_price" else 0.17
            price = price_floor + self.rng.uniform(-0.005, 0.005)
            return Action(price, min(net, obs.max_buy_kw), 0.0,
                          message="BID_MODERATE")
        else:
            price = 0.10 + self.rng.uniform(-0.005, 0.005)
            return Action(max(0.01, price), net, 0.0, message="ASK_MODERATE")

    def reset(self):
        super().reset()
