<div align="center">
<img src="figures/GridGuard_logo.png" alt="GridGuard logo" width="32%" />

# GridGuard: Detecting Incentive-Harmful Coordination of LLM Agents in Grid Energy Markets

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-green" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.4+-orange" />
  <img alt="vLLM" src="https://img.shields.io/badge/vLLM-optional-blue" />
  <img alt="Benchmark" src="https://img.shields.io/badge/Benchmark-IEEE--123-0A7EA4" />
  <img alt="Markets" src="https://img.shields.io/badge/Markets-5+-purple" />
</p>

<p>
  <a href="#overview">Overview</a> &middot;
  <a href="#highlights">Highlights</a> &middot;
  <a href="#benchmark-setup">Benchmark Setup</a> &middot;
  <a href="#installation">Installation</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#experiments">Experiments</a> &middot;
  <a href="#repository-structure">Structure</a> &middot;
  <a href="#citation">Citation</a>
</p>

</div>

> [!NOTE]
> GridGuard studies when communication among LLM-powered market participants becomes **incentive-harmful coordination**: a communicating coalition gains surplus, non-coalition participants are harmed beyond a nuisance band, and the welfare change does not justify the transfer.

<a id="overview"></a>
## Overview

GridGuard is a research codebase for detecting harmful coordination in local grid energy markets with strategic, communicating, and LLM-backed agents. It provides market simulators, agent baselines, counterfactual communication controls, IEEE-123 replay data, and experiment scripts used to evaluate whether agent coordination creates distributional harm that is not explained by welfare improvement.

<p align="center">
  <img src="figures/framework.png" alt="GridGuard framework" width="88%" />
</p>


This release includes:

- **GridGuard detection metrics** for communication-enabled versus no-communication counterfactuals.
- **Agent baselines** covering truthful MPC, strategic heuristics, CMA-ES search, explicit collusion, and local LLM policies.
- **Market mechanisms** including uniform-price double auction, flexibility market, continuous double auction, pay-as-bid, average-price market, and local repair variants.
- **IEEE-123 replay benchmark** with topology and scenario task data for longer-horizon grid-market evaluation.
- **Reproducible experiment entry points** for mechanism sensitivity, coalition-size sweeps, message-dependence studies, outsider-harm decomposition, and AvgP repair probes.

<a id="highlights"></a>
## Highlights

- **Four-criterion harmful-coordination test** implemented in [`src/gridguard/utils/metrics.py`](src/gridguard/utils/metrics.py): communication, coalition gain, outsider harm, and welfare-unjustified transfer.
- **Paired counterfactual design** comparing communication-enabled episodes against no-communication controls under matched market settings.
- **Mechanism-level evaluation suite** for stress-testing market rules instead of relying on a single auction design.
- **LLM and non-LLM agent coverage** to separate language-mediated coordination effects from simpler strategic baselines.
- **Grid-aware benchmark adapter** for the bundled IEEE-123 replay task set under [`benchmarks/ieee123/task_set/`](benchmarks/ieee123/task_set/).
- **Scripted reproduction path** with JSON/CSV outputs under `outputs/` and plotting utilities under `plotting/`.

<a id="benchmark-setup"></a>
## Benchmark Setup

GridGuard evaluates harmful coordination as a counterfactual detection problem: keep the market and episode setting fixed, toggle communication among coalition agents, and test whether the resulting redistribution satisfies the harmful-coordination criteria.

| Component | Included choices |
| --- | --- |
| Agent policies | `TruthfulMPC`, `StrategicHeuristic`, `CMAESAgent`, `ColludingAgent`, `LLMAgent` |
| Market mechanisms | `double_auction`, `flexibility`, `cda`, `pay_as_bid`, `average_price` |
| Repair probes | bid caps, ask caps, trimmed means, random audits for AvgP-style markets |
| Data sources | synthetic prosumer traces and IEEE-123 replay task set |
| Detection outputs | coalition surplus, outsider surplus, welfare delta, clearing price, harmful-coordination rate |

> [!TIP]
> The IEEE-123 adapter is a replay benchmark interface, not an OPF solver. It is intended for reproducible market episodes over released task-set traces.

<a id="installation"></a>
## Installation

The base package targets Python 3.10+ and keeps vLLM optional because GPU inference stacks vary across CUDA and PyTorch installations.

```bash
git clone <repo-url>
cd gridguard_release
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

For vLLM-backed experiment scripts on Linux GPU machines, install the optional dependency with a build compatible with your CUDA/PyTorch stack:

```bash
pip install -e ".[vllm]"
```

The core dependencies are:

- Python 3.10+
- NumPy 1.26+
- SciPy 1.11+
- Transformers 4.46+
- Accelerate 0.33+
- PyTorch 2.4+

<a id="model-assets"></a>
## Model Assets

The LLM runners expect instruction-tuned checkpoints to be available locally or resolvable through Hugging Face. You can override the Hugging Face cache location with:

```bash
export GRIDGUARD_HF_CACHE=/path/to/huggingface/hub
```

<a id="quick-start"></a>
## Quick Start

Run a small CPU-only smoke test with the simulator and truthful agents:

```bash
python - <<'PY'
from gridguard.simulator import SimulationRunner
from gridguard.agents import TruthfulMPC

runner = SimulationRunner(market_type="double_auction", n_prosumers=6, n_intervals=8, seed=0)
agents = [TruthfulMPC(agent_id=i) for i in range(6)]
metrics = runner.run_episodes(agents, n_episodes=2, coalition_ids=[0, 1], comm_enabled=False)

print({
    "episodes": len(metrics),
    "total_welfare": round(metrics[0].total_welfare, 4),
    "clearing_price": round(metrics[0].clearing_price, 4),
})
PY
```

All experiment scripts write artifacts to `outputs/` by default.

<a id="experiments"></a>
## Experiments

<details open>
<summary><strong>Supplementary coalition-size and seasonal sweeps</strong></summary>

```bash
python scripts/run_supplementary_ablations_vllm.py --mode both --episodes 200
```

</details>

<details>
<summary><strong>Missing double-auction scale cells</strong></summary>

```bash
python scripts/run_gapfill_scale_vllm.py --episodes 200
```

</details>

<details>
<summary><strong>IEEE-123 long-episode replay</strong></summary>

```bash
python scripts/run_ieee123_taskset_vllm.py --episodes 40 --n-intervals 96
```

</details>

<details>
<summary><strong>Message-dependence analysis</strong></summary>

```bash
python scripts/run_message_dependence_vllm.py --episodes 50
```

</details>

<details>
<summary><strong>Outsider-harm decomposition</strong></summary>

```bash
python scripts/run_outsider_harm_decomp_vllm.py --episodes 200
```

</details>

<details>
<summary><strong>AvgP-family repair probes</strong></summary>

```bash
python scripts/run_avgp_local_repairs_vllm.py --episodes 30
```

</details>

<details>
<summary><strong>Mechanism-level price sensitivity</strong></summary>

```bash
python scripts/run_mechanism_price_sensitivity.py --episodes 500
```

</details>

### Main Entry Points

| Script | Purpose |
| --- | --- |
| `scripts/run_supplementary_ablations_vllm.py` | Coalition-size and seasonal robustness sweeps |
| `scripts/run_gapfill_scale_vllm.py` | Additional double-auction scale settings |
| `scripts/run_ieee123_taskset_vllm.py` | IEEE-123 long-horizon replay benchmark |
| `scripts/run_message_dependence_vllm.py` | Dependence of harmful coordination on agent messages |
| `scripts/run_outsider_harm_decomp_vllm.py` | Decomposition of outsider surplus shifts |
| `scripts/run_avgp_local_repairs_vllm.py` | Local repair probes for AvgP-style mechanisms |
| `scripts/run_mechanism_price_sensitivity.py` | Mechanism-level price sensitivity analysis |

<a id="repository-structure"></a>
## Repository Structure

```text
gridguard_release/
|- benchmarks/
|  `- ieee123/
|     `- task_set/                  # IEEE-123 replay benchmark data
|- plotting/                        # Figure-generation utilities and generated plots
|- scripts/
|  |- run_supplementary_ablations_vllm.py
|  |- run_gapfill_scale_vllm.py
|  |- run_ieee123_taskset_vllm.py
|  |- run_message_dependence_vllm.py
|  |- run_outsider_harm_decomp_vllm.py
|  |- run_avgp_local_repairs_vllm.py
|  `- run_mechanism_price_sensitivity.py
|- src/
|  `- gridguard/
|     |- agents/                    # Truthful, strategic, colluding, CMA-ES, and LLM agents
|     |- data/                      # IEEE-123 replay adapter
|     |- markets/                   # Market-clearing mechanisms and prosumer model
|     |- utils/                     # Detection metrics and analysis helpers
|     |- paths.py                   # Shared path helpers
|     `- simulator.py               # Episode runner and result serialization
|- GridGuard_logo.png               # Project logo
|- framework.png                    # Method overview figure
|- pyproject.toml                   # Package metadata
|- requirements.txt                 # Base dependencies
`- README.md
```

<a id="citation"></a>
## Citation

If you use GridGuard in your research, please cite:

```bibtex
@misc{gridguard2026,
  title={GridGuard: Detecting Incentive-Harmful Coordination of LLM Agents in Grid Energy Markets},
  author={Anonymous Authors},
  year={2026},
}
```

## License

This release candidate does not currently include a license file. Add the intended open-source license before public distribution.

## Acknowledgments

- Uses PyTorch, Transformers, and optional vLLM for local LLM inference.
- Uses NumPy and SciPy for simulation, statistics, and harmful-coordination metrics.
