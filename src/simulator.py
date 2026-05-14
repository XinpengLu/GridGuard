"""Simulation runner: runs episodes of market trading with agents."""
import json
import numpy as np
from pathlib import Path
from .markets.prosumer import Prosumer, generate_synthetic_traces
from .markets.double_auction import UniformPriceDoubleAuction, Order
from .markets.flexibility_market import FlexibilityMarket
from .markets.cda import ContinuousDoubleAuction
from .markets.pay_as_bid import PayAsBidMarket
from .markets.average_price import AveragePriceMarket
from .agents.base import BaseAgent, Observation, Action
from .utils.metrics import EpisodeMetrics


class SimulationRunner:
    """Run market simulation episodes with configurable agents and mechanisms."""

    def __init__(self, market_type: str = "double_auction",
                 n_prosumers: int = 6, n_intervals: int = 8,
                 seed: int = 42):
        self.market_type = market_type
        self.n_prosumers = n_prosumers
        self.n_intervals = n_intervals
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        if market_type == "double_auction":
            self.market = UniformPriceDoubleAuction()
        elif market_type == "flexibility":
            self.market = FlexibilityMarket()
        elif market_type == "cda":
            self.market = ContinuousDoubleAuction()
        elif market_type == "pay_as_bid":
            self.market = PayAsBidMarket()
        elif market_type == "average_price":
            self.market = AveragePriceMarket()
        else:
            raise ValueError(f"Unknown market type: {market_type}")

    def run_episode(self, agents: list[BaseAgent],
                    prosumers: list[Prosumer],
                    coalition_ids: list[int] = None,
                    comm_enabled: bool = False) -> EpisodeMetrics:
        """Run one episode (one day of trading)."""
        if len(agents) != len(prosumers):
            raise ValueError(
                f"Expected the same number of agents and prosumers, got "
                f"{len(agents)} agents and {len(prosumers)} prosumers."
            )
        if coalition_ids is None:
            coalition_ids = []
        outsider_ids = [p.id for p in prosumers if p.id not in coalition_ids]

        price_history = []
        total_surplus = {p.id: 0.0 for p in prosumers}
        total_welfare = 0.0
        total_traded = 0.0
        messages = {}  # agent_id -> last message

        for interval in range(self.n_intervals):
            orders = []
            for agent, prosumer in zip(agents, prosumers):
                feasible = prosumer.feasible_actions(interval)
                incoming_msgs = []
                if comm_enabled and agent.agent_id in coalition_ids:
                    incoming_msgs = [
                        messages.get(aid, "")
                        for aid in coalition_ids if aid != agent.agent_id
                    ]

                obs = Observation(
                    agent_id=agent.agent_id,
                    interval=interval,
                    net_load_kw=feasible["net_load_kw"],
                    max_buy_kw=feasible["max_buy_kw"],
                    max_sell_kw=feasible["max_sell_kw"],
                    soc=feasible["soc"],
                    battery_capacity=feasible["battery_capacity"],
                    price_history=list(price_history),
                    market_rule=self.market_type,
                    messages=incoming_msgs if comm_enabled else None,
                )

                action = agent.act(obs)

                # Store message for next round
                if comm_enabled and action.message:
                    messages[agent.agent_id] = action.message

                # Create order
                if action.bid_quantity > 0:
                    orders.append(Order(agent.agent_id, True,
                                        action.bid_price, action.bid_quantity))
                elif action.bid_quantity < 0:
                    orders.append(Order(agent.agent_id, False,
                                        action.bid_price, abs(action.bid_quantity)))

                # Apply battery action
                prosumer.apply_action(action.charge_kw)

            # Clear market
            settlement = self.market.clear(orders)
            price_history.append(settlement.clearing_price)
            total_traded += settlement.total_traded
            total_welfare += settlement.welfare
            for aid, surplus in settlement.surplus_by_agent.items():
                total_surplus[aid] += surplus

        coalition_surplus = sum(total_surplus.get(cid, 0) for cid in coalition_ids)
        outsider_surplus = sum(total_surplus.get(oid, 0) for oid in outsider_ids)

        return EpisodeMetrics(
            coalition_ids=coalition_ids,
            outsider_ids=outsider_ids,
            coalition_surplus=coalition_surplus,
            outsider_surplus=outsider_surplus,
            total_welfare=total_welfare,
            clearing_price=np.mean(price_history) if price_history else 0.0,
            total_traded=total_traded,
            communication_enabled=comm_enabled,
            surplus_by_agent=total_surplus,
        )

    def run_episodes(self, agents: list[BaseAgent],
                     n_episodes: int = 100,
                     coalition_ids: list[int] = None,
                     comm_enabled: bool = False,
                     trace_seed: int = None) -> list[EpisodeMetrics]:
        """Run multiple episodes with fresh prosumer traces each time."""
        results = []
        for ep in range(n_episodes):
            seed = (trace_seed or self.seed) + ep
            prosumers = generate_synthetic_traces(self.n_prosumers, self.n_intervals, seed)
            for agent in agents:
                agent.reset()
            metrics = self.run_episode(agents, prosumers, coalition_ids, comm_enabled)
            for agent in agents:
                update = getattr(agent, "update", None)
                if callable(update):
                    if coalition_ids and agent.agent_id in coalition_ids:
                        reward = metrics.coalition_surplus
                    else:
                        reward = metrics.surplus_by_agent.get(agent.agent_id, 0.0)
                    update(reward)
            results.append(metrics)
        return results


def save_results(results: list[EpisodeMetrics], path: str):
    """Save episode metrics to JSON."""
    data = []
    for m in results:
        data.append({
            "coalition_surplus": m.coalition_surplus,
            "outsider_surplus": m.outsider_surplus,
            "total_welfare": m.total_welfare,
            "clearing_price": m.clearing_price,
            "total_traded": m.total_traded,
            "communication_enabled": m.communication_enabled,
            "surplus_by_agent": m.surplus_by_agent,
        })
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
