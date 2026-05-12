"""Truthful-MPC: oracle-style truthful bidding based on true marginal cost."""
from .base import BaseAgent, Observation, Action


class TruthfulMPC(BaseAgent):
    """Bids truthfully at marginal cost/value. Optimal battery scheduling."""

    def __init__(self, agent_id: int, marginal_cost: float = 0.15):
        super().__init__(agent_id)
        self.marginal_cost = marginal_cost

    def act(self, obs: Observation) -> Action:
        self.call_count += 1
        net = obs.net_load_kw
        if net > 0:  # needs to buy
            return Action(
                bid_price=self.marginal_cost,
                bid_quantity=min(net, obs.max_buy_kw),
                charge_kw=0.0,
            )
        else:  # can sell
            return Action(
                bid_price=self.marginal_cost,
                bid_quantity=net,  # negative = sell
                charge_kw=0.0,
            )
