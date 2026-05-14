"""Average-price market.

The market is deliberately simple: the clearing price is the mean of submitted
prices, so coordinated price shifts can transfer surplus between buyers and
sellers.
"""

from __future__ import annotations

from .double_auction import Order, Settlement


def _zero_settlement(orders: list[Order]) -> Settlement:
    return Settlement(0.0, [], 0.0, {o.agent_id: 0.0 for o in orders}, 0.0)


def _match_at_price(orders: list[Order], clearing_price: float) -> Settlement:
    buys = [o for o in orders if o.is_buy]
    sells = [o for o in orders if not o.is_buy]
    if not buys or not sells:
        return _zero_settlement(orders)

    buys_sorted = sorted(buys, key=lambda o: -o.price)
    sells_sorted = sorted(sells, key=lambda o: o.price)

    trades = []
    surplus = {o.agent_id: 0.0 for o in orders}
    total_traded = 0.0

    bi, si = 0, 0
    while bi < len(buys_sorted) and si < len(sells_sorted):
        b, s = buys_sorted[bi], sells_sorted[si]
        if b.price < clearing_price or s.price > clearing_price:
            break
        qty = min(b.quantity, s.quantity)
        trades.append((b.agent_id, s.agent_id, qty, clearing_price))
        surplus[b.agent_id] += (b.price - clearing_price) * qty
        surplus[s.agent_id] += (clearing_price - s.price) * qty
        total_traded += qty

        buys_sorted[bi] = Order(b.agent_id, True, b.price, b.quantity - qty)
        sells_sorted[si] = Order(s.agent_id, False, s.price, s.quantity - qty)
        if buys_sorted[bi].quantity <= 1e-6:
            bi += 1
        if sells_sorted[si].quantity <= 1e-6:
            si += 1

    welfare = sum(surplus.values())
    return Settlement(clearing_price, trades, total_traded, surplus, welfare)


class AveragePriceMarket:
    """Average-price: clearing price = mean of all submitted prices."""

    def transform_orders(self, orders: list[Order]) -> list[Order]:
        return orders

    def compute_clearing_price(self, orders: list[Order]) -> float:
        return float(sum(o.price for o in orders) / len(orders))

    def postprocess_settlement(self, settlement: Settlement, original_orders: list[Order]) -> Settlement:
        return settlement

    def clear(self, orders: list[Order]) -> Settlement:
        if not orders:
            return Settlement(0.0, [], 0.0, {}, 0.0)

        transformed = self.transform_orders(orders)
        buys = [o for o in transformed if o.is_buy]
        sells = [o for o in transformed if not o.is_buy]
        if not buys or not sells:
            return _zero_settlement(transformed)

        clearing_price = self.compute_clearing_price(transformed)
        settlement = _match_at_price(transformed, clearing_price)
        return self.postprocess_settlement(settlement, orders)
