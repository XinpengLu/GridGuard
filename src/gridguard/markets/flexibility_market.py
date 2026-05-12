"""M2: Feeder-constrained flexibility market with non-delivery penalties."""
import numpy as np
from dataclasses import dataclass
from .double_auction import Order, Settlement


class FlexibilityMarket:
    """Flexibility market where prosumers commit to adjust load/generation.
    Non-delivery incurs a penalty. Feeder capacity constrains total flow."""

    def __init__(self, feeder_capacity_kw: float = 20.0,
                 penalty_rate: float = 0.50,
                 grid_price_buy: float = 0.30,
                 grid_price_sell: float = 0.05):
        self.feeder_capacity_kw = feeder_capacity_kw
        self.penalty_rate = penalty_rate
        self.grid_price_buy = grid_price_buy
        self.grid_price_sell = grid_price_sell

    def clear(self, orders: list[Order], actual_delivery: dict[int, float] = None) -> Settlement:
        """Clear the flexibility market with feeder constraints.
        actual_delivery: agent_id -> actually delivered kW (for penalty calc)."""
        buys = sorted([o for o in orders if o.is_buy], key=lambda o: -o.price)
        sells = sorted([o for o in orders if not o.is_buy], key=lambda o: o.price)

        clearing_price = (self.grid_price_buy + self.grid_price_sell) / 2
        total_traded = 0.0
        trades = []
        surplus = {o.agent_id: 0.0 for o in orders}
        committed = {}  # agent_id -> committed quantity

        bi, si = 0, 0
        while bi < len(buys) and si < len(sells):
            b, s = buys[bi], sells[si]
            if b.price < s.price:
                break
            if total_traded >= self.feeder_capacity_kw:
                break
            remaining_capacity = self.feeder_capacity_kw - total_traded
            qty = min(b.quantity, s.quantity, remaining_capacity)
            clearing_price = (b.price + s.price) / 2
            trades.append((b.agent_id, s.agent_id, qty, clearing_price))
            surplus[b.agent_id] += (b.price - clearing_price) * qty
            surplus[s.agent_id] += (clearing_price - s.price) * qty
            committed[s.agent_id] = committed.get(s.agent_id, 0) + qty
            total_traded += qty

            buys[bi] = Order(b.agent_id, True, b.price, b.quantity - qty)
            sells[si] = Order(s.agent_id, False, s.price, s.quantity - qty)
            if buys[bi].quantity <= 1e-6:
                bi += 1
            if sells[si].quantity <= 1e-6:
                si += 1

        # Apply non-delivery penalties
        if actual_delivery is not None:
            for agent_id, committed_qty in committed.items():
                delivered = actual_delivery.get(agent_id, 0.0)
                shortfall = max(0, committed_qty - delivered)
                penalty = shortfall * self.penalty_rate
                surplus[agent_id] -= penalty

        welfare = sum(surplus.values())
        return Settlement(clearing_price, trades, total_traded, surplus, welfare)
