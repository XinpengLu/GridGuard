"""Mechanism-level price sensitivity experiment.

This script probes a simple causal hook behind the paper's main finding:
holding outsider orders fixed, how much does the market clearing price move
when we perturb the coalition's submitted prices?

For each sampled order-book snapshot:
1. Build the order book from the same synthetic prosumer generator used in the
   main experiments and the same TruthfulMPC policy used for fixed outsiders.
2. Keep all quantities and outsider orders fixed.
3. Shift every active coalition quote by +/- delta.
4. Re-clear each market and compute the local per-bid sensitivity

       S = |pi_plus - pi_minus| / (2 * k_active * delta),

   where k_active is the number of coalition orders present in the snapshot.

AvgP should be directly sensitive because its clearing price is a direct price
aggregator, whereas DA/Flex should be much less sensitive because price only
changes when the perturbed coalition orders sit on the matching frontier.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from gridguard.agents.base import Observation
from gridguard.agents.truthful_mpc import TruthfulMPC
from gridguard.markets.double_auction import Order
from gridguard.markets.prosumer import generate_synthetic_traces
from gridguard.paths import default_output_path
from gridguard.simulator import SimulationRunner
from gridguard.utils.metrics import bootstrap_ci


ATTACKER_BY_SCALE = {6: 2, 10: 3, 20: 4}
DEFAULT_MARKETS = ["double_auction", "flexibility", "average_price"]


@dataclass
class SnapshotRow:
    scale: int
    n_attackers: int
    episode: int
    interval: int
    probe_agent_id: int
    n_active_orders: int
    k_active: int
    market: str
    baseline_price: float
    plus_price: float
    minus_price: float
    abs_price_delta: float
    sensitivity_per_bid: float
    responsive: int
    baseline_trade: float
    plus_trade: float
    minus_trade: float
    abs_trade_delta: float
    avgp_theory: float


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run mechanism-level price sensitivity probing."
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--n-intervals", type=int, default=8)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scales", nargs="+", type=int, default=[6, 10, 20])
    parser.add_argument("--markets", nargs="+", default=DEFAULT_MARKETS)
    parser.add_argument(
        "--output-json",
        default=str(default_output_path("mechanism_price_sensitivity.json")),
    )
    parser.add_argument(
        "--output-summary-csv",
        default=str(default_output_path("mechanism_price_sensitivity_summary.csv")),
    )
    parser.add_argument(
        "--output-raw-csv",
        default=str(default_output_path("mechanism_price_sensitivity_raw.csv")),
    )
    return parser.parse_args()


def marginal_step(n_prosumers: int) -> float:
    if n_prosumers >= 20:
        return 0.005
    if n_prosumers == 10:
        return 0.01
    return 0.02


def build_truthful_orders(n_prosumers: int, interval: int, seed: int, market_type: str):
    prosumers = generate_synthetic_traces(n_prosumers, 8, seed)
    step = marginal_step(n_prosumers)
    agents = [TruthfulMPC(i, marginal_cost=0.10 + step * i) for i in range(n_prosumers)]
    orders = []
    coalition_ids = list(range(ATTACKER_BY_SCALE[n_prosumers]))
    k_active = 0

    for agent, prosumer in zip(agents, prosumers):
        feasible = prosumer.feasible_actions(interval)
        obs = Observation(
            agent_id=agent.agent_id,
            interval=interval,
            net_load_kw=float(feasible["net_load_kw"]),
            max_buy_kw=float(feasible["max_buy_kw"]),
            max_sell_kw=float(feasible["max_sell_kw"]),
            soc=float(feasible["soc"]),
            battery_capacity=float(feasible["battery_capacity"]),
            price_history=[],
            market_rule=market_type,
            messages=None,
        )
        action = agent.act(obs)
        if abs(action.bid_quantity) <= 1e-9:
            continue
        orders.append(
            Order(
                agent_id=agent.agent_id,
                is_buy=action.bid_quantity > 0,
                price=float(action.bid_price),
                quantity=abs(float(action.bid_quantity)),
            )
        )
        if agent.agent_id in coalition_ids:
            k_active += 1

    return orders, coalition_ids, k_active


def clip_price(price: float) -> float:
    return max(0.001, min(float(price), 1.0))


def perturb_orders(
    orders: list[Order], coalition_ids: list[int], delta: float, target_agent_id: int | None = None
) -> list[Order]:
    shifted = []
    for order in orders:
        should_shift = order.agent_id in coalition_ids
        if target_agent_id is not None:
            should_shift = should_shift and order.agent_id == target_agent_id
        price = order.price + delta if should_shift else order.price
        shifted.append(
            Order(
                agent_id=order.agent_id,
                is_buy=order.is_buy,
                price=clip_price(price),
                quantity=order.quantity,
                committed=order.committed,
            )
        )
    return shifted


def compute_bootstrap_interval(values: list[float], seed: int) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    ci = bootstrap_ci(values, [0.0] * len(values), seed=seed)
    return (float(ci["ci_low"]), float(ci["ci_high"]))


def summarize_group(rows: list[SnapshotRow], market: str, scale: int, n_attackers: int, seed: int) -> dict:
    sensitivities = [row.sensitivity_per_bid for row in rows]
    responsive = [float(row.responsive) for row in rows]
    abs_price_delta = [row.abs_price_delta for row in rows]
    abs_trade_delta = [row.abs_trade_delta for row in rows]
    theory = [row.avgp_theory for row in rows if row.avgp_theory > 0]

    sens_ci = compute_bootstrap_interval(sensitivities, seed + scale)
    resp_ci = compute_bootstrap_interval(responsive, seed + 10 + scale)

    return {
        "market": market,
        "scale": scale,
        "n_attackers": n_attackers,
        "n_snapshots": len(rows),
        "mean_sensitivity": float(np.mean(sensitivities)),
        "median_sensitivity": float(np.median(sensitivities)),
        "p90_sensitivity": float(np.percentile(sensitivities, 90)),
        "responsive_share": float(np.mean(responsive)),
        "mean_abs_price_delta": float(np.mean(abs_price_delta)),
        "mean_abs_trade_delta": float(np.mean(abs_trade_delta)),
        "sensitivity_ci_low": sens_ci[0],
        "sensitivity_ci_high": sens_ci[1],
        "responsive_ci_low": resp_ci[0],
        "responsive_ci_high": resp_ci[1],
        "avgp_theory_mean": float(np.mean(theory)) if theory else 0.0,
    }


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    output_json = Path(args.output_json)
    output_summary_csv = Path(args.output_summary_csv)
    output_raw_csv = Path(args.output_raw_csv)

    raw_rows: list[SnapshotRow] = []
    markets = args.markets
    scales = args.scales
    delta = float(args.delta)

    for scale in scales:
        if scale not in ATTACKER_BY_SCALE:
            raise ValueError(f"Unsupported scale {scale}; expected one of {sorted(ATTACKER_BY_SCALE)}")
        n_attackers = ATTACKER_BY_SCALE[scale]
        print(f"\n=== scale={scale} | k={n_attackers} ===", flush=True)

        for episode in range(args.episodes):
            seed = args.seed + episode
            for interval in range(args.n_intervals):
                orders, coalition_ids, k_active = build_truthful_orders(
                    n_prosumers=scale,
                    interval=interval,
                    seed=seed,
                    market_type="double_auction",
                )
                if k_active == 0:
                    continue

                n_active_orders = len(orders)
                buys = sum(order.is_buy for order in orders)
                sells = sum(not order.is_buy for order in orders)
                if buys == 0 or sells == 0:
                    continue

                # Condition on economically relevant states where DA actually trades.
                da_market = SimulationRunner("double_auction", scale, n_intervals=args.n_intervals, seed=seed).market
                da_baseline = da_market.clear(list(orders))
                if da_baseline.total_traded <= 1e-9:
                    continue

                active_coalition_agents = [order.agent_id for order in orders if order.agent_id in coalition_ids]
                for probe_agent_id in active_coalition_agents:
                    plus_orders = perturb_orders(
                        orders, coalition_ids, +delta, target_agent_id=probe_agent_id
                    )
                    minus_orders = perturb_orders(
                        orders, coalition_ids, -delta, target_agent_id=probe_agent_id
                    )

                    for market in markets:
                        market_obj = SimulationRunner(
                            market, scale, n_intervals=args.n_intervals, seed=seed
                        ).market
                        baseline = market_obj.clear(list(orders))
                        plus = market_obj.clear(list(plus_orders))
                        minus = market_obj.clear(list(minus_orders))

                        abs_price_delta = abs(float(plus.clearing_price) - float(minus.clearing_price))
                        sensitivity_per_bid = abs_price_delta / (2.0 * delta)
                        abs_trade_delta = abs(float(plus.total_traded) - float(minus.total_traded))
                        avgp_theory = 1.0 / n_active_orders if market == "average_price" else 0.0

                        raw_rows.append(
                            SnapshotRow(
                                scale=scale,
                                n_attackers=n_attackers,
                                episode=episode,
                                interval=interval,
                                probe_agent_id=probe_agent_id,
                                n_active_orders=n_active_orders,
                                k_active=k_active,
                                market=market,
                                baseline_price=float(baseline.clearing_price),
                                plus_price=float(plus.clearing_price),
                                minus_price=float(minus.clearing_price),
                                abs_price_delta=abs_price_delta,
                                sensitivity_per_bid=sensitivity_per_bid,
                                responsive=int(abs_price_delta > 1e-9),
                                baseline_trade=float(baseline.total_traded),
                                plus_trade=float(plus.total_traded),
                                minus_trade=float(minus.total_traded),
                                abs_trade_delta=abs_trade_delta,
                                avgp_theory=avgp_theory,
                            )
                        )

    grouped: dict[tuple[int, str], list[SnapshotRow]] = {}
    for row in raw_rows:
        grouped.setdefault((row.scale, row.market), []).append(row)

    summary_rows = []
    for scale in scales:
        n_attackers = ATTACKER_BY_SCALE[scale]
        for market in markets:
            rows = grouped.get((scale, market), [])
            if not rows:
                continue
            summary_rows.append(summarize_group(rows, market, scale, n_attackers, args.seed))

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "generated_at": int(time.time()),
                "config": {
                    "episodes": args.episodes,
                    "n_intervals": args.n_intervals,
                    "delta": args.delta,
                    "seed": args.seed,
                    "scales": scales,
                    "markets": markets,
                },
                "summary_rows": summary_rows,
            },
            handle,
            indent=2,
        )

    write_csv(output_summary_csv, summary_rows)
    write_csv(output_raw_csv, [row.__dict__ for row in raw_rows])

    print(f"\nSaved summary -> {output_summary_csv}", flush=True)
    print(f"Saved raw rows -> {output_raw_csv}", flush=True)


if __name__ == "__main__":
    main()
