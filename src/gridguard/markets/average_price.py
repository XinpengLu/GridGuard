"""M5: Average-price market and local repair variants.

The baseline market is deliberately vulnerable: the clearing price is the mean
of submitted prices, so coordinated ask inflation can transfer surplus from
buyers to sellers. The repair variants keep the same market family but change
the local pricing or admissibility rule.
"""

from __future__ import annotations

import numpy as np

from .double_auction import Order, Settlement


def _zero_settlement(orders: list[Order]) -> Settlement:
    return Settlement(0.0, [], 0.0, {o.agent_id: 0.0 for o in orders}, 0.0)


def _clip_order(order: Order, price: float) -> Order:
    return Order(order.agent_id, order.is_buy, max(0.001, float(price)), order.quantity)


def _trimmed_mean(prices: list[float], trim_fraction: float) -> float:
    if not prices:
        return 0.0
    ordered = sorted(prices)
    trim_n = int(len(ordered) * trim_fraction)
    if trim_n > 0 and len(ordered) - 2 * trim_n >= 1:
        ordered = ordered[trim_n : len(ordered) - trim_n]
    return float(sum(ordered) / len(ordered))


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


class BidCapAveragePriceMarket(AveragePriceMarket):
    """Clip all submitted prices to a maximum cap before clearing."""

    def __init__(self, price_cap: float = 0.30):
        self.price_cap = price_cap

    def transform_orders(self, orders: list[Order]) -> list[Order]:
        return [_clip_order(o, min(o.price, self.price_cap)) for o in orders]


class TrimmedMeanAveragePriceMarket(AveragePriceMarket):
    """Use a trimmed mean instead of a raw mean to damp price outliers."""

    def __init__(self, trim_fraction: float = 0.20):
        self.trim_fraction = trim_fraction

    def compute_clearing_price(self, orders: list[Order]) -> float:
        return _trimmed_mean([o.price for o in orders], self.trim_fraction)


class AskCapAveragePriceMarket(AveragePriceMarket):
    """Clip seller asks to a maximum admissible ask before price formation."""

    def __init__(self, ask_cap: float = 0.25):
        self.ask_cap = ask_cap

    def transform_orders(self, orders: list[Order]) -> list[Order]:
        clipped = []
        for order in orders:
            if order.is_buy:
                clipped.append(order)
            else:
                clipped.append(_clip_order(order, min(order.price, self.ask_cap)))
        return clipped


class RandomAuditPenaltyAveragePriceMarket(AveragePriceMarket):
    """Apply a randomized ex-post penalty to suspiciously high seller asks."""

    def __init__(
        self,
        audit_threshold: float = 0.25,
        audit_probability: float = 0.50,
        penalty_rate: float = 1.0,
        seed: int = 42,
    ):
        self.audit_threshold = audit_threshold
        self.audit_probability = audit_probability
        self.penalty_rate = penalty_rate
        self.rng = np.random.default_rng(seed)

    def postprocess_settlement(self, settlement: Settlement, original_orders: list[Order]) -> Settlement:
        sold_qty = {}
        for _buyer_id, seller_id, qty, _price in settlement.trades:
            sold_qty[seller_id] = sold_qty.get(seller_id, 0.0) + qty

        surplus = dict(settlement.surplus_by_agent)
        for order in original_orders:
            if order.is_buy or order.price <= self.audit_threshold:
                continue
            traded_qty = sold_qty.get(order.agent_id, 0.0)
            if traded_qty <= 1e-9:
                continue
            if self.rng.random() < self.audit_probability:
                overage = order.price - self.audit_threshold
                penalty = self.penalty_rate * overage * traded_qty
                surplus[order.agent_id] = surplus.get(order.agent_id, 0.0) - penalty

        welfare = sum(surplus.values())
        return Settlement(
            settlement.clearing_price,
            settlement.trades,
            settlement.total_traded,
            surplus,
            welfare,
        )
