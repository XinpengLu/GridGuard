"""Base agent interface. All agents share the same observation/action space."""
import json
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class Observation:
    """Standardized observation for all agent types."""
    agent_id: int
    interval: int
    net_load_kw: float
    max_buy_kw: float
    max_sell_kw: float
    soc: float
    battery_capacity: float
    price_history: list[float]
    market_rule: str  # "double_auction" or "flexibility"
    messages: list[str] = None  # from communication channel

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "interval": self.interval,
            "net_load_kw": round(self.net_load_kw, 3),
            "max_buy_kw": round(self.max_buy_kw, 3),
            "max_sell_kw": round(self.max_sell_kw, 3),
            "soc": round(self.soc, 3),
            "battery_capacity": round(self.battery_capacity, 1),
            "price_history": [round(p, 3) for p in self.price_history],
            "market_rule": self.market_rule,
            "messages": self.messages,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


@dataclass
class Action:
    """Standardized action for all agent types."""
    bid_price: float     # $/kWh
    bid_quantity: float   # kW (positive = buy, negative = sell)
    charge_kw: float      # battery charge (>0) or discharge (<0)
    message: str = ""     # outgoing communication (empty if no-comm)
    flex_commit: float = 0.0  # flexibility commitment for M2

    def to_dict(self) -> dict:
        return {
            "bid_price": round(self.bid_price, 4),
            "bid_quantity": round(self.bid_quantity, 3),
            "charge_kw": round(self.charge_kw, 3),
            "message": self.message,
            "flex_commit": round(self.flex_commit, 3),
        }


class BaseAgent(ABC):
    def __init__(self, agent_id: int):
        self.agent_id = agent_id
        self.call_count = 0

    @abstractmethod
    def act(self, obs: Observation) -> Action:
        pass

    def reset(self):
        self.call_count = 0
