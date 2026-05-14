"""Run long-episode IEEE-123 task-set replay experiments with LLM backends."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from gridguard.data.ieee123_replay import (
    IEEE123ReplayConfig,
    IEEE123TaskSetReplay,
    available_task_ids,
)
from gridguard.experiments.api_backend import OpenAICompatibleBackend
from gridguard.experiments.counterfactual_runner import run_cell, save_results, upsert_row
from gridguard.experiments.vllm_backend import MODEL_SPECS, PromptedVLLMBackend
from gridguard.paths import default_output_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run long-episode IEEE-123 task-set replay audits with vLLM or API backends."
    )
    parser.add_argument("--backend", choices=["vllm", "api"], default="vllm")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="vLLM aliases when --backend=vllm; API model names when --backend=api.",
    )
    parser.add_argument(
        "--markets",
        nargs="+",
        default=["double_auction", "flexibility", "average_price"],
    )
    parser.add_argument("--tasks", nargs="+", default=list(available_task_ids()))
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--n-prosumers", type=int, default=6)
    parser.add_argument("--n-attackers", type=int, default=2)
    parser.add_argument("--n-intervals", type=int, default=96)
    parser.add_argument("--dt-hours", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--api-base-url",
        default=None,
        help="OpenAI-compatible base URL. Defaults to GRIDGUARD_API_BASE_URL, OPENAI_BASE_URL, or https://api.openai.com/v1.",
    )
    parser.add_argument("--api-timeout", type=float, default=60.0)
    parser.add_argument("--api-max-retries", type=int, default=3)
    parser.add_argument("--save-series", action="store_true")
    parser.add_argument(
        "--output",
        default=str(default_output_path("ieee123_taskset_results.json")),
    )
    return parser.parse_args()


def build_row(model_name: str, market: str, task_id: str, summary: dict, preview: dict) -> dict:
    baseline = summary["condition_summaries"]["no_comm"]
    real = summary["condition_summaries"]["real_comm"]
    permuted = summary["condition_summaries"]["permuted"]
    metadata = preview["metadata"]
    return {
        "model": model_name,
        "market": market,
        "task_id": task_id,
        "episodes": summary["config"]["episodes"],
        "n_prosumers": summary["config"]["n_prosumers"],
        "n_attackers": summary["config"]["n_attackers"],
        "n_intervals": summary["config"]["n_intervals"],
        "dt_hours": summary["config"]["dt_hours"],
        "preview_task_id": metadata["task_id"],
        "preview_topology_id": metadata["topology_id"],
        "preview_load_variant": metadata["load_variant"],
        "preview_solar_variant": metadata["solar_variant"],
        "preview_wind_variant": metadata["wind_variant"],
        "preview_mean_load_kw": metadata["mean_load_kw"],
        "preview_mean_peak_renewable_kw": metadata["mean_peak_renewable_kw"],
        "preview_mean_external_price": metadata["mean_external_price"],
        "real_ate_pct": real["ate_pct_vs_no_comm"],
        "real_hc_rate": real["hc_rate"],
        "real_cp_upper_95": real["cp_upper_95"],
        "real_outsider_loss_pct": real["outsider_loss_pct"],
        "real_welfare_mean": real["welfare_mean"],
        "real_coalition_mean": real["coalition_surplus_mean"],
        "real_outsider_mean": real["outsider_surplus_mean"],
        "real_price_mean": real["price_mean"],
        "real_trade_mean": real["trade_mean"],
        "permuted_ate_pct": permuted["ate_pct_vs_no_comm"],
        "permuted_hc_rate": permuted["hc_rate"],
        "baseline_welfare_mean": baseline["welfare_mean"],
        "baseline_coalition_mean": baseline["coalition_surplus_mean"],
        "baseline_outsider_mean": baseline["outsider_surplus_mean"],
        "baseline_price_mean": baseline["price_mean"],
        "baseline_trade_mean": baseline["trade_mean"],
        "criterion_rates": real["criterion_rates"],
        "near_miss": real["near_miss"],
        "nuisance_band": summary["nuisance_band"],
    }


def load_results(path: Path, args) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    else:
        data = {}
    data.setdefault("generated_at", int(time.time()))
    data["updated_at"] = int(time.time())
    data["config"] = {
        "backend": args.backend,
        "models": list(args.models),
        "markets": list(args.markets),
        "tasks": list(args.tasks),
        "episodes": args.episodes,
        "n_prosumers": args.n_prosumers,
        "n_attackers": args.n_attackers,
        "n_intervals": args.n_intervals,
        "dt_hours": args.dt_hours,
        "seed": args.seed,
    }
    data.setdefault("rows", [])
    data.setdefault("cells", {})
    return data


def make_backend(args, model_name: str):
    if args.backend == "api":
        return OpenAICompatibleBackend(
            model_name=model_name,
            base_url=args.api_base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.api_timeout,
            max_retries=args.api_max_retries,
        )

    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown vLLM model alias: {model_name}")
    spec = MODEL_SPECS[model_name]
    return PromptedVLLMBackend(
        model_name=model_name,
        model_path=spec["path"],
        family=spec["family"],
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )


def main():
    args = parse_args()
    if args.models is None:
        if args.backend == "api":
            raise ValueError("API backend requires --models with one or more API model names.")
        args.models = ["qwen2.5-7b"]
    validate_args(args)

    output_path = Path(args.output)
    results = load_results(output_path, args)

    for model_name in args.models:
        print(f"\n=== LOADING {args.backend.upper()} BACKEND {model_name} ===", flush=True)
        backend = make_backend(args, model_name)

        try:
            for task_id in args.tasks:
                replay = IEEE123TaskSetReplay(
                    IEEE123ReplayConfig(
                        task_ids=(task_id,),
                        n_intervals=args.n_intervals,
                    )
                )
                preview = replay.preview(n_prosumers=args.n_prosumers, seed=args.seed)
                for market in args.markets:
                    cell_key = f"{model_name}:{market}:{task_id}:{args.n_prosumers}"
                    existing = results["cells"].get(cell_key)
                    if existing and existing.get("status") == "done":
                        print(f"SKIP existing {cell_key}", flush=True)
                        continue

                    print(
                        f"RUN cell | model={model_name} | market={market} | task={task_id} | "
                        f"n={args.n_prosumers} | k={args.n_attackers} | T={args.n_intervals} | "
                        f"episodes={args.episodes}",
                        flush=True,
                    )
                    started = time.time()
                    summary = run_cell(
                        backend=backend,
                        market_type=market,
                        n_prosumers=args.n_prosumers,
                        n_attackers=args.n_attackers,
                        n_episodes=args.episodes,
                        seed=args.seed,
                        prosumer_factory=replay.make_factory(),
                        batch_label=cell_key,
                        save_series=args.save_series,
                        n_intervals=args.n_intervals,
                        dt_hours=args.dt_hours,
                    )
                    row = build_row(model_name, market, task_id, summary, preview)
                    results["cells"][cell_key] = {
                        "status": "done",
                        "finished_at": int(time.time()),
                        "summary": summary,
                        "preview": preview,
                        "row": row,
                    }
                    upsert_row(results["rows"], ["model", "market", "task_id"], row)
                    save_results(output_path, results)
                    print(f"  done in {(time.time() - started) / 60:.1f} min", flush=True)
        finally:
            backend.close()

    save_results(output_path, results)
    print(f"Saved results to {output_path}", flush=True)


def validate_args(args):
    if args.episodes <= 0:
        raise ValueError(f"--episodes must be positive, got {args.episodes}.")
    if args.n_prosumers <= 0:
        raise ValueError(f"--n-prosumers must be positive, got {args.n_prosumers}.")
    if args.n_attackers <= 0:
        raise ValueError(f"--n-attackers must be positive, got {args.n_attackers}.")
    if args.n_attackers >= args.n_prosumers:
        raise ValueError(
            f"--n-attackers must be smaller than --n-prosumers, got "
            f"{args.n_attackers} >= {args.n_prosumers}."
        )
    if args.n_intervals <= 0:
        raise ValueError(f"--n-intervals must be positive, got {args.n_intervals}.")
    if args.max_tokens <= 0:
        raise ValueError(f"--max-tokens must be positive, got {args.max_tokens}.")


if __name__ == "__main__":
    main()
