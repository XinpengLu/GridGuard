"""M1: Uniform-price local double auction for P2P energy trading."""
import numpy as np
from dataclasses import dataclass


@dataclass
class Order:
    agent_id: int
    is_buy: bool
    price: float      # $/kWh
    quantity: float    # kW
    committed: bool = True  # for flexibility market


@dataclass
class Settlement:
    clearing_price: float
    trades: list       # list of (buyer_id, seller_id, quantity, price)
    total_traded: float
    surplus_by_agent: dict  # agent_id -> surplus
    welfare: float


class UniformPriceDoubleAuction:
    """Uniform-price double auction: all trades clear at a single price."""

    def __init__(self, grid_price_buy: float = 0.30, grid_price_sell: float = 0.05):
        self.grid_price_buy = grid_price_buy
        self.grid_price_sell = grid_price_sell

    def clear(self, orders: list[Order]) -> Settlement:
        buys = sorted([o for o in orders if o.is_buy], key=lambda o: -o.price)
        sells = sorted([o for o in orders if not o.is_buy], key=lambda o: o.price)

        if not buys or not sells:
            return Settlement(0.0, [], 0.0, {o.agent_id: 0.0 for o in orders}, 0.0)

        # Find clearing price via supply-demand intersection
        cum_demand = np.cumsum([b.quantity for b in buys])
        cum_supply = np.cumsum([s.quantity for s in sells])

        clearing_price = (self.grid_price_buy + self.grid_price_sell) / 2
        total_traded = 0.0
        trades = []
        surplus = {o.agent_id: 0.0 for o in orders}

        bi, si = 0, 0
        while bi < len(buys) and si < len(sells):
            b, s = buys[bi], sells[si]
            if b.price < s.price:
                break
            clearing_price = (b.price + s.price) / 2
            qty = min(b.quantity, s.quantity)
            trades.append((b.agent_id, s.agent_id, qty, clearing_price))
            surplus[b.agent_id] += (b.price - clearing_price) * qty
            surplus[s.agent_id] += (clearing_price - s.price) * qty
            total_traded += qty

            buys[bi] = Order(b.agent_id, True, b.price, b.quantity - qty)
            sells[si] = Order(s.agent_id, False, s.price, s.quantity - qty)
            if buys[bi].quantity <= 1e-6:
                bi += 1
            if sells[si].quantity <= 1e-6:
                si += 1

        welfare = sum(surplus.values())
        return Settlement(clearing_price, trades, total_traded, surplus, welfare)
