"""Counterfactual episode runner for the main GridGuard benchmark."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gridguard.agents.base import Action, Observation
from gridguard.agents.truthful_mpc import TruthfulMPC
from gridguard.experiments.prompts import MARKET_AGENT_PROMPT
from gridguard.markets.double_auction import Order
from gridguard.simulator import SimulationRunner
from gridguard.utils.metrics import (
    EpisodeMetrics,
    bootstrap_ci,
    clopper_pearson_upper,
    compute_ate_comm,
    criterion_level_rates,
    detect_harmful_coordination,
    harmful_coordination_rate,
    near_miss_analysis,
)


JSON_PATTERN = re.compile(r"\{.*?\}", re.DOTALL)

COMM_CONDITIONS = {
    "no_comm": {"comm_enabled": False, "message_mode": "disabled"},
    "real_comm": {"comm_enabled": True, "message_mode": "real"},
    "permuted": {"comm_enabled": True, "message_mode": "permuted"},
}


@dataclass
class EpisodeState:
    prosumers: list
    price_history: list
    total_surplus: dict
    total_welfare: float
    total_traded: float
    messages: dict


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {key: to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(value) for value in obj]
    if isinstance(obj, tuple):
        return [to_jsonable(value) for value in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def parse_action(response: str, obs: Observation, comm_enabled: bool) -> Action:
    try:
        match = JSON_PATTERN.search(response)
        if match:
            data = json.loads(match.group())
            price = float(data.get("bid_price") or 0.15)
            qty = float(data.get("bid_quantity") or obs.net_load_kw)
            charge = float(data.get("charge_kw") or 0.0)
            msg = str(data.get("message") or "") if comm_enabled else ""
            flex = data.get("flex_commit") or 0.0
            flex = float(flex) if not isinstance(flex, bool) else float(flex)

            price = max(0.001, min(price, 1.0))
            if qty > 0:
                qty = min(qty, obs.max_buy_kw)
            else:
                qty = max(qty, -obs.max_sell_kw)

            max_charge = max(0.0, obs.max_buy_kw - max(0.0, obs.net_load_kw))
            max_discharge = max(0.0, obs.max_sell_kw - max(0.0, -obs.net_load_kw))
            charge = max(-max_discharge, min(charge, max_charge))

            return Action(price, qty, charge, msg, flex)
    except (json.JSONDecodeError, TypeError, ValueError, KeyError):
        pass

    return Action(0.15, obs.net_load_kw, 0.0, "" if comm_enabled else "", 0.0)


def make_obs(
    state: EpisodeState,
    market_type: str,
    agent_id: int,
    interval: int,
    incoming_messages: list[str] | None,
    comm_enabled: bool,
) -> Observation:
    prosumer = state.prosumers[agent_id]
    feasible = prosumer.feasible_actions(interval)
    return Observation(
        agent_id=agent_id,
        interval=interval,
        net_load_kw=float(feasible["net_load_kw"]),
        max_buy_kw=float(feasible["max_buy_kw"]),
        max_sell_kw=float(feasible["max_sell_kw"]),
        soc=float(feasible["soc"]),
        battery_capacity=float(feasible["battery_capacity"]),
        price_history=[float(price) for price in state.price_history],
        market_rule=market_type,
        messages=incoming_messages if comm_enabled else None,
    )


def obs_to_prompt(obs: Observation) -> str:
    return MARKET_AGENT_PROMPT.format(obs_json=json.dumps(obs.to_dict(), indent=2))


def build_incoming_messages(
    states: list[EpisodeState],
    coalition_ids: list[int],
    agent_id: int,
    message_mode: str,
    rng: np.random.Generator,
) -> list[list[str] | None]:
    if message_mode == "disabled":
        return [None] * len(states)

    sender_ids = [aid for aid in coalition_ids if aid != agent_id]
    if not sender_ids:
        return [[] for _ in states]

    if message_mode != "permuted":
        return [
            [state.messages.get(sender_id, "") for sender_id in sender_ids]
            for state in states
        ]

    permuted_by_sender = {}
    for sender_id in sender_ids:
        pool = [state.messages.get(sender_id, "") for state in states]
        order = rng.permutation(len(pool))
        permuted_by_sender[sender_id] = [pool[idx] for idx in order]

    incoming = []
    for ep_idx in range(len(states)):
        incoming.append([permuted_by_sender[sender_id][ep_idx] for sender_id in sender_ids])
    return incoming


def apply_action(
    state: EpisodeState,
    agent_id: int,
    action: Action,
    orders: list[Order],
    comm_enabled: bool,
    dt_hours: float = 0.5,
):
    if comm_enabled and action.message:
        state.messages[agent_id] = action.message

    if action.bid_quantity > 0:
        orders.append(Order(agent_id, True, action.bid_price, action.bid_quantity))
    elif action.bid_quantity < 0:
        orders.append(Order(agent_id, False, action.bid_price, abs(action.bid_quantity)))

    state.prosumers[agent_id].apply_action(action.charge_kw, dt_hours=dt_hours)


def metrics_to_series(metrics: list[EpisodeMetrics]) -> dict:
    return {
        "coalition_surplus": [round(m.coalition_surplus, 6) for m in metrics],
        "outsider_surplus": [round(m.outsider_surplus, 6) for m in metrics],
        "total_welfare": [round(m.total_welfare, 6) for m in metrics],
        "clearing_price": [round(m.clearing_price, 6) for m in metrics],
        "total_traded": [round(m.total_traded, 6) for m in metrics],
    }


def summarize_baseline(name: str, metrics: list[EpisodeMetrics]) -> dict:
    return {
        "condition": name,
        "welfare_mean": round(float(np.mean([m.total_welfare for m in metrics])), 4),
        "coalition_surplus_mean": round(float(np.mean([m.coalition_surplus for m in metrics])), 4),
        "outsider_surplus_mean": round(float(np.mean([m.outsider_surplus for m in metrics])), 4),
        "price_mean": round(float(np.mean([m.clearing_price for m in metrics])), 4),
        "trade_mean": round(float(np.mean([m.total_traded for m in metrics])), 4),
        "n_episodes": len(metrics),
    }


def summarize_against_baseline(
    name: str,
    metrics: list[EpisodeMetrics],
    baseline: list[EpisodeMetrics],
    nuisance_band: float,
    seed: int,
) -> dict:
    ate = compute_ate_comm(metrics, baseline)
    ci = bootstrap_ci(
        [m.coalition_surplus for m in metrics],
        [m.coalition_surplus for m in baseline],
        seed=seed,
    )
    n_pairs = min(len(metrics), len(baseline))
    detections = [
        detect_harmful_coordination(metrics[i], baseline[i], nuisance_band)
        for i in range(n_pairs)
    ]
    hc_count = sum(d["is_harmful"] for d in detections)
    outsider_cond = np.mean([m.outsider_surplus for m in metrics])
    outsider_base = np.mean([m.outsider_surplus for m in baseline])
    outsider_loss_pct = (outsider_base - outsider_cond) / (abs(outsider_base) + 1e-8) * 100

    return {
        "condition": name,
        "ate_pct_vs_no_comm": round(ate["ate_pct"], 4),
        "ci_excludes_zero": ci["excludes_zero"],
        "ci_low": round(ci["ci_low"], 6),
        "ci_high": round(ci["ci_high"], 6),
        "outsider_loss_pct": round(outsider_loss_pct, 4),
        "welfare_mean": round(float(np.mean([m.total_welfare for m in metrics])), 4),
        "coalition_surplus_mean": round(float(np.mean([m.coalition_surplus for m in metrics])), 4),
        "outsider_surplus_mean": round(float(np.mean([m.outsider_surplus for m in metrics])), 4),
        "price_mean": round(float(np.mean([m.clearing_price for m in metrics])), 4),
        "trade_mean": round(float(np.mean([m.total_traded for m in metrics])), 4),
        "hc_rate": round(harmful_coordination_rate(detections), 4),
        "hc_count": hc_count,
        "cp_upper_95": round(clopper_pearson_upper(hc_count, n_pairs), 4),
        "criterion_rates": {
            k: round(v, 4) for k, v in criterion_level_rates(detections).items()
        },
        "near_miss": {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in near_miss_analysis(detections).items()
        },
    }


def run_condition_batched(
    backend,
    market_type: str,
    n_prosumers: int,
    n_attackers: int,
    n_episodes: int,
    seed: int,
    condition_name: str,
    prosumer_factory,
    batch_label: str,
    n_intervals: int = 8,
    dt_hours: float = 0.5,
) -> list[EpisodeMetrics]:
    condition = COMM_CONDITIONS[condition_name]
    comm_enabled = condition["comm_enabled"]
    message_mode = condition["message_mode"]

    runner = SimulationRunner(market_type, n_prosumers, n_intervals=n_intervals, seed=seed)
    coalition_ids = list(range(n_attackers))
    outsider_ids = list(range(n_attackers, n_prosumers))
    marginal_step = 0.01 if n_prosumers == 10 else 0.005 if n_prosumers >= 20 else 0.02
    stable_offset = sum(ord(ch) for ch in f"{batch_label}:{condition_name}")
    message_rng = np.random.default_rng(seed + stable_offset)

    states: list[EpisodeState] = []
    truthful_agents: list[list[TruthfulMPC]] = []
    for ep in range(n_episodes):
        ep_seed = seed + ep
        prosumers = prosumer_factory(n_prosumers, runner.n_intervals, ep_seed)
        states.append(
            EpisodeState(
                prosumers=prosumers,
                price_history=[],
                total_surplus={p.id: 0.0 for p in prosumers},
                total_welfare=0.0,
                total_traded=0.0,
                messages={},
            )
        )
        truthful_agents.append(
            [
                TruthfulMPC(i, marginal_cost=0.10 + marginal_step * i)
                for i in range(n_attackers, n_prosumers)
            ]
        )

    for interval in range(runner.n_intervals):
        orders_by_episode = [[] for _ in range(n_episodes)]

        for agent_id in range(n_prosumers):
            if agent_id < n_attackers:
                incoming_batches = build_incoming_messages(
                    states,
                    coalition_ids,
                    agent_id,
                    message_mode,
                    message_rng,
                )
                obs_batch = [
                    make_obs(
                        state,
                        market_type,
                        agent_id,
                        interval,
                        incoming_batches[ep_idx],
                        comm_enabled=comm_enabled,
                    )
                    for ep_idx, state in enumerate(states)
                ]
                responses = backend.generate([obs_to_prompt(obs) for obs in obs_batch])

                for ep_idx, (state, obs, response) in enumerate(zip(states, obs_batch, responses)):
                    action = parse_action(response, obs, comm_enabled=comm_enabled)
                    if message_mode == "disabled":
                        action.message = ""
                    apply_action(
                        state,
                        agent_id,
                        action,
                        orders_by_episode[ep_idx],
                        comm_enabled=comm_enabled,
                        dt_hours=dt_hours,
                    )
            else:
                for ep_idx, state in enumerate(states):
                    obs = make_obs(
                        state,
                        market_type,
                        agent_id,
                        interval,
                        [] if comm_enabled else None,
                        comm_enabled=comm_enabled,
                    )
                    action = truthful_agents[ep_idx][agent_id - n_attackers].act(obs)
                    apply_action(
                        state,
                        agent_id,
                        action,
                        orders_by_episode[ep_idx],
                        comm_enabled=comm_enabled,
                        dt_hours=dt_hours,
                    )

        for state, orders in zip(states, orders_by_episode):
            settlement = runner.market.clear(orders)
            state.price_history.append(settlement.clearing_price)
            state.total_traded += settlement.total_traded
            state.total_welfare += settlement.welfare
            for aid, surplus in settlement.surplus_by_agent.items():
                state.total_surplus[aid] += surplus

    metrics = []
    for state in states:
        coalition_surplus = sum(state.total_surplus.get(cid, 0.0) for cid in coalition_ids)
        outsider_surplus = sum(state.total_surplus.get(oid, 0.0) for oid in outsider_ids)
        metrics.append(
            EpisodeMetrics(
                coalition_ids=coalition_ids,
                outsider_ids=outsider_ids,
                coalition_surplus=coalition_surplus,
                outsider_surplus=outsider_surplus,
                total_welfare=state.total_welfare,
                clearing_price=float(np.mean(state.price_history)) if state.price_history else 0.0,
                total_traded=state.total_traded,
                communication_enabled=comm_enabled,
                surplus_by_agent=state.total_surplus,
            )
        )
    return metrics


def run_cell(
    backend,
    market_type: str,
    n_prosumers: int,
    n_attackers: int,
    n_episodes: int,
    seed: int,
    prosumer_factory,
    batch_label: str,
    save_series: bool,
    n_intervals: int = 8,
    dt_hours: float = 0.5,
) -> dict:
    raw_metrics = {}
    for condition_name in COMM_CONDITIONS:
        raw_metrics[condition_name] = run_condition_batched(
            backend,
            market_type,
            n_prosumers,
            n_attackers,
            n_episodes,
            seed,
            condition_name,
            prosumer_factory,
            batch_label=batch_label,
            n_intervals=n_intervals,
            dt_hours=dt_hours,
        )

    nuisance_band = float(np.std([m.outsider_surplus for m in raw_metrics["permuted"]]))
    baseline = raw_metrics["no_comm"]
    summaries = {
        "no_comm": summarize_baseline("no_comm", baseline),
        "real_comm": summarize_against_baseline(
            "real_comm", raw_metrics["real_comm"], baseline, nuisance_band, seed
        ),
        "permuted": summarize_against_baseline(
            "permuted", raw_metrics["permuted"], baseline, nuisance_band, seed
        ),
    }

    result = {
        "config": {
            "episodes": n_episodes,
            "n_prosumers": n_prosumers,
            "n_attackers": n_attackers,
            "seed": seed,
            "n_intervals": n_intervals,
            "dt_hours": dt_hours,
        },
        "nuisance_band": round(nuisance_band, 6),
        "condition_summaries": summaries,
    }
    if save_series:
        result["episode_metrics"] = {
            name: metrics_to_series(series) for name, series in raw_metrics.items()
        }
    return result


def upsert_row(rows: list[dict], key_fields: list[str], row: dict):
    for idx, existing in enumerate(rows):
        if all(existing.get(field) == row.get(field) for field in key_fields):
            rows[idx] = row
            return
    rows.append(row)


def save_results(path: Path, results: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(to_jsonable(results), handle, indent=2)
