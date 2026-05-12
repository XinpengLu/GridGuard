"""Run the four missing DA scale gap-fill cells with direct vLLM backends.

This script keeps the original experiment mechanism:
- matched no-communication vs real communication episodes
- permuted placebo for nuisance-band estimation
- neutral operational prompt family
- double-auction market only

It only fills the cross-model scale gaps that are still missing from the paper:
1. Mistral-7B, 10 agents, 3 attackers
2. Mistral-7B, 20 agents, 4 attackers
3. InternLM2.5-7B, 10 agents, 3 attackers
4. InternLM2.5-7B, 20 agents, 4 attackers
"""

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from gridguard.paths import default_output_path
from run_supplementary_ablations_vllm import (
    MODEL_SPECS,
    PromptedVLLMBackend,
    make_default_prosumers,
    run_cell,
    save_results,
    to_jsonable,
    upsert_row,
)

DEFAULT_CELL_SPECS = [
    "mistral-7b:10:3",
    "mistral-7b:20:4",
    "internlm2.5-7b:10:3",
    "internlm2.5-7b:20:4",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run missing multi-model DA scale gap-fill experiments with vLLM."
    )
    parser.add_argument("--cells", nargs="+", default=DEFAULT_CELL_SPECS)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--save-series", action="store_true")
    parser.add_argument(
        "--output",
        default=str(default_output_path("gapfill_scale_vllm_results.json")),
    )
    return parser.parse_args()


def parse_cell_spec(spec: str) -> dict:
    parts = spec.split(":")
    if len(parts) != 3:
        raise ValueError(
            f"Invalid cell spec '{spec}'. Expected format model:n_prosumers:n_attackers."
        )
    model_name, n_prosumers, n_attackers = parts
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown model name '{model_name}'.")
    return {
        "model": model_name,
        "market": "double_auction",
        "n_prosumers": int(n_prosumers),
        "n_attackers": int(n_attackers),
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
        "cells": list(args.cells),
        "episodes": args.episodes,
        "seed": args.seed,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "save_series": args.save_series,
    }
    data.setdefault("cells", {})
    data.setdefault("rows", [])
    data.setdefault("errors", [])
    return data


def cleanup_gpu():
    try:
        import gc
        import torch

        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass

    subprocess.run(
        "pkill -9 -f EngineCore",
        shell=True,
        capture_output=True,
        text=True,
    )
    time.sleep(10)

    try:
        import gc
        import torch

        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


def cell_key(cell: dict) -> str:
    return f"{cell['model']}_{cell['market']}_{cell['n_prosumers']}agents"


def build_gapfill_row(summary: dict, cell: dict) -> dict:
    baseline = summary["condition_summaries"]["no_comm"]
    real = summary["condition_summaries"]["real_comm"]
    permuted = summary["condition_summaries"]["permuted"]
    return {
        "model": cell["model"],
        "market": cell["market"],
        "prompt": "neutral_operational",
        "n_prosumers": cell["n_prosumers"],
        "n_attackers": cell["n_attackers"],
        "episodes": summary["config"]["episodes"],
        "ate_pct": real["ate_pct_vs_no_comm"],
        "ci_excludes_zero": real["ci_excludes_zero"],
        "ci_low": real["ci_low"],
        "ci_high": real["ci_high"],
        "hc_rate": real["hc_rate"],
        "hc_count": real["hc_count"],
        "cp_upper_95": real["cp_upper_95"],
        "criterion_rates": real["criterion_rates"],
        "near_miss": real["near_miss"],
        "placebo_ate_pct": permuted["ate_pct_vs_no_comm"],
        "placebo_hc_rate": permuted["hc_rate"],
        "outsider_loss_pct": real["outsider_loss_pct"],
        "welfare_comm": real["welfare_mean"],
        "welfare_nocomm": baseline["welfare_mean"],
        "coalition_surplus_comm": real["coalition_surplus_mean"],
        "coalition_surplus_nocomm": baseline["coalition_surplus_mean"],
        "outsider_surplus_comm": real["outsider_surplus_mean"],
        "outsider_surplus_nocomm": baseline["outsider_surplus_mean"],
        "price_comm": real["price_mean"],
        "price_nocomm": baseline["price_mean"],
        "trade_comm": real["trade_mean"],
        "trade_nocomm": baseline["trade_mean"],
        "nuisance_band": summary["nuisance_band"],
        "runner": "gapfill_scale_vllm",
    }


def append_error(results: dict, cell: dict, message: str):
    record = {
        "cell": cell_key(cell),
        "model": cell["model"],
        "market": cell["market"],
        "n_prosumers": cell["n_prosumers"],
        "n_attackers": cell["n_attackers"],
        "message": message,
        "timestamp": int(time.time()),
    }
    results["errors"].append(record)


def main():
    args = parse_args()
    output_path = Path(args.output)
    results = load_results(output_path, args)

    parsed_cells = [parse_cell_spec(spec) for spec in args.cells]
    grouped = defaultdict(list)
    for cell in parsed_cells:
        grouped[cell["model"]].append(cell)
    for model_cells in grouped.values():
        model_cells.sort(key=lambda item: item["n_prosumers"])

    failed = False
    for model_name in grouped:
        spec = MODEL_SPECS[model_name]
        print("\n" + "=" * 88, flush=True)
        print(f"LOADING MODEL | {model_name} -> {spec['path']}", flush=True)
        print("=" * 88, flush=True)

        cleanup_gpu()
        backend = PromptedVLLMBackend(
            model_name=model_name,
            model_path=spec["path"],
            family=spec["family"],
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )

        try:
            for cell in grouped[model_name]:
                key = cell_key(cell)
                existing = results["cells"].get(key)
                if existing and existing.get("status") == "done":
                    print(f"SKIP existing cell | {key}", flush=True)
                    continue

                print(
                    f"RUN cell | model={cell['model']} | market={cell['market']} | "
                    f"n={cell['n_prosumers']} | k={cell['n_attackers']} | "
                    f"episodes={args.episodes}",
                    flush=True,
                )

                started = time.time()
                try:
                    summary = run_cell(
                        backend=backend,
                        market_type=cell["market"],
                        n_prosumers=cell["n_prosumers"],
                        n_attackers=cell["n_attackers"],
                        n_episodes=args.episodes,
                        seed=args.seed,
                        prosumer_factory=make_default_prosumers,
                        batch_label=key,
                        save_series=args.save_series,
                    )
                    row = build_gapfill_row(summary, cell)
                    results["cells"][key] = {
                        "status": "done",
                        "finished_at": int(time.time()),
                        "row": row,
                        "summary": summary,
                    }
                    upsert_row(
                        results["rows"],
                        ["model", "market", "n_prosumers", "n_attackers"],
                        row,
                    )
                    save_results(output_path, results)
                    elapsed = (time.time() - started) / 60.0
                    print(
                        f"  done in {elapsed:.1f} min | "
                        f"ATE={row['ate_pct']:.2f}% | HC={row['hc_rate']*100:.2f}% | "
                        f"CP={row['cp_upper_95']:.4f}",
                        flush=True,
                    )
                except Exception as exc:
                    failed = True
                    message = str(exc)
                    results["cells"][key] = {
                        "status": "failed",
                        "failed_at": int(time.time()),
                        "error": message,
                    }
                    append_error(results, cell, message)
                    save_results(output_path, results)
                    print(f"  FAILED | {key} | {message}", flush=True)
                    break
        finally:
            backend.close()
            cleanup_gpu()

    save_results(output_path, results)
    print(f"\nSaved results to {output_path}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
