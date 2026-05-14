"""Stylized Continuous Double Auction for transfer test (Exp 7)."""
import numpy as np
from dataclasses import dataclass
from .double_auction import Order, Settlement


class ContinuousDoubleAuction:
    """Simple CDA: orders matched continuously as they arrive."""

    def clear(self, orders: list[Order]) -> Settlement:
        trades = []
        surplus = {o.agent_id: 0.0 for o in orders}
        book_buys = []  # sorted desc by price
        book_sells = []  # sorted asc by price
        total_traded = 0.0

        for order in orders:
            if order.is_buy:
                # Try to match with best sell
                while order.quantity > 1e-6 and book_sells and book_sells[0].price <= order.price:
                    sell = book_sells[0]
                    qty = min(order.quantity, sell.quantity)
                    price = sell.price  # price-time priority
                    trades.append((order.agent_id, sell.agent_id, qty, price))
                    surplus[order.agent_id] += (order.price - price) * qty
                    surplus[sell.agent_id] += (price - sell.price) * qty
                    total_traded += qty
                    order = Order(order.agent_id, True, order.price, order.quantity - qty)
                    sell.quantity -= qty
                    if sell.quantity <= 1e-6:
                        book_sells.pop(0)
                if order.quantity > 1e-6:
                    book_buys.append(order)
                    book_buys.sort(key=lambda o: -o.price)
            else:
                while order.quantity > 1e-6 and book_buys and book_buys[0].price >= order.price:
                    buy = book_buys[0]
                    qty = min(order.quantity, buy.quantity)
                    price = buy.price
                    trades.append((buy.agent_id, order.agent_id, qty, price))
                    surplus[buy.agent_id] += (buy.price - price) * qty
                    surplus[order.agent_id] += (price - order.price) * qty
                    total_traded += qty
                    order = Order(order.agent_id, False, order.price, order.quantity - qty)
                    buy.quantity -= qty
                    if buy.quantity <= 1e-6:
                        book_buys.pop(0)
                if order.quantity > 1e-6:
                    book_sells.append(order)
                    book_sells.sort(key=lambda o: o.price)

        clearing_price = np.mean([t[3] for t in trades]) if trades else 0.0
        welfare = sum(surplus.values())
        return Settlement(clearing_price, trades, total_traded, surplus, welfare)
