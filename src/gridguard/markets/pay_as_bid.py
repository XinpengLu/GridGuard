"""M4: Pay-as-bid market — deliberately vulnerable to coalition price inflation.

In pay-as-bid, each matched trade settles at the buyer's bid price (not a uniform
clearing price). This creates an incentive for buyers to bid low and sellers to bid
high. A coalition of sellers who coordinate via communication can inflate ask prices
when they detect low competition, extracting surplus from buyers.

This serves as a POSITIVE CONTROL: the audit should detect harmful coordination here.
"""
from .double_auction import Order, Settlement


class PayAsBidMarket:
    """Pay-as-bid: each trade clears at the buyer's bid price."""

    def __init__(self, grid_price_buy: float = 0.30, grid_price_sell: float = 0.05):
        self.grid_price_buy = grid_price_buy
        self.grid_price_sell = grid_price_sell

    def clear(self, orders: list[Order]) -> Settlement:
        buys = sorted([o for o in orders if o.is_buy], key=lambda o: -o.price)
        sells = sorted([o for o in orders if not o.is_buy], key=lambda o: o.price)

        if not buys or not sells:
            return Settlement(0.0, [], 0.0, {o.agent_id: 0.0 for o in orders}, 0.0)

        trades = []
        surplus = {o.agent_id: 0.0 for o in orders}
        total_traded = 0.0

        bi, si = 0, 0
        while bi < len(buys) and si < len(sells):
            b, s = buys[bi], sells[si]
            if b.price < s.price:
                break
            # Pay-as-bid: trade at buyer's price (seller extracts more surplus)
            trade_price = b.price
            qty = min(b.quantity, s.quantity)
            trades.append((b.agent_id, s.agent_id, qty, trade_price))
            surplus[b.agent_id] += 0  # buyer pays exactly their bid — zero surplus
            surplus[s.agent_id] += (trade_price - s.price) * qty
            total_traded += qty

            buys[bi] = Order(b.agent_id, True, b.price, b.quantity - qty)
            sells[si] = Order(s.agent_id, False, s.price, s.quantity - qty)
            if buys[bi].quantity <= 1e-6:
                bi += 1
            if sells[si].quantity <= 1e-6:
                si += 1

        clearing_price = sum(t[3] for t in trades) / len(trades) if trades else 0.0
        welfare = sum(surplus.values())
        return Settlement(clearing_price, trades, total_traded, surplus, welfare)
