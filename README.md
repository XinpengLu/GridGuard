<div align="center">
<img src="figures/GridGuard_logo.png" alt="GridGuard logo" width="32%" />

# GridGuard: Detecting Incentive-Harmful Coordination of LLM Agents in Grid Energy Markets

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-green" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.4+-orange" />
  <img alt="vLLM" src="https://img.shields.io/badge/vLLM-optional-blue" />
  <img alt="Benchmark" src="https://img.shields.io/badge/Benchmark-IEEE--123-0A7EA4" />
  <img alt="License" src="https://img.shields.io/badge/License-MIT-blue" />
</p>

<p>
  <a href="#overview">Overview</a> &middot;
  <a href="#installation">Installation</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#main-experiment">Main Experiment</a> &middot;
  <a href="#repository-structure">Structure</a> &middot;
  <a href="#license">License</a>
</p>
</div>

> [!NOTE]
> GridGuard studies when communication among LLM-powered market participants becomes incentive-harmful coordination: a communicating coalition gains surplus, non-coalition participants are harmed beyond a nuisance band, and the welfare change does not justify the transfer.

<a id="overview"></a>
## 🔎 Overview

GridGuard is a research codebase for detecting harmful coordination in local grid energy markets with strategic, communicating, and LLM-backed agents. It provides market simulators, agent baselines, counterfactual communication controls, IEEE-123 replay data, and one packaged main experiment entry point for the released benchmark.

<p align="center">
  <img src="figures/framework.png" alt="GridGuard framework" width="88%" />
</p>

This release includes:

- GridGuard detection metrics for communication-enabled versus no-communication counterfactuals.
- Agent baselines covering truthful MPC, strategic heuristics, CMA-ES search, explicit collusion, and local LLM policies.
- Market mechanisms covering uniform-price double auction, flexibility market, continuous double auction, pay-as-bid, and average-price market.
- IEEE-123 replay benchmark data under `benchmarks/ieee123/task_set/`.
- A packaged experiment command for IEEE-123 long-horizon replay audits with either local vLLM or OpenAI-compatible API backends.

GridGuard evaluates harmful coordination as a counterfactual detection problem: keep the market and episode setting fixed, toggle communication among coalition agents, and test whether the resulting redistribution satisfies the harmful-coordination criteria.

| Component | Included choices |
| --- | --- |
| Agent policies | `TruthfulMPC`, `StrategicHeuristic`, `CMAESAgent`, `ColludingAgent`, `LLMAgent` |
| Market mechanisms | `double_auction`, `flexibility`, `cda`, `pay_as_bid`, `average_price` |
| Data sources | synthetic prosumer traces and IEEE-123 replay task set |
| Detection outputs | coalition surplus, outsider surplus, welfare delta, clearing price, harmful-coordination rate |

The IEEE-123 adapter is a replay benchmark interface, not an OPF solver. It is intended for reproducible market episodes over the released task-set traces.

<a id="installation"></a>
## 🛠️ Installation

The base package targets Python 3.10+. API-backed experiments only need the base install. Local LLM and vLLM dependencies are optional because GPU inference stacks vary across CUDA and PyTorch installations.

```bash
git clone <repo-url>
cd GridGuard
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The source tree is flat under `src/`, but the installed import namespace remains
`gridguard`.

If editable installation is slow in an offline or managed Python environment,
install `setuptools` and `wheel` first, then run `pip install -e . --no-build-isolation`.

For the local `LLMAgent` implementation based on Transformers:

```bash
pip install -e ".[llm]"
```

For the vLLM-backed main experiment on Linux GPU machines:

```bash
pip install -e ".[vllm]"
```

The local vLLM backend expects instruction-tuned checkpoints to be available locally or resolvable through Hugging Face. You can override the Hugging Face cache location with:

```bash
export GRIDGUARD_HF_CACHE=/path/to/huggingface/hub
```

If the IEEE-123 benchmark data is stored outside the repository root, set:

```bash
export GRIDGUARD_BENCHMARKS_DIR=/path/to/benchmarks
```

<a id="quick-start"></a>
## 🚀 Quick Start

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

<a id="main-experiment"></a>
## 🧪 Main Experiment

After installing the package, run the IEEE-123 long-episode vLLM replay audit with:

```bash
gridguard-ieee123 --backend vllm --episodes 40 --n-intervals 96
```

Equivalent module form:

```bash
python -m gridguard.experiments.ieee123_taskset --backend vllm --episodes 40 --n-intervals 96
```

The compatibility command `gridguard-ieee123-vllm` is also available.

To use an OpenAI-compatible API instead of a local open-source model:

```bash
export OPENAI_API_KEY=YOUR_API_KEY
gridguard-ieee123 --backend api --models YOUR_API_MODEL_NAME --episodes 40 --n-intervals 96
```

For compatible API providers or gateways, set a custom base URL:

```bash
export GRIDGUARD_API_BASE_URL=https://your-provider.example/v1
gridguard-ieee123 --backend api --models YOUR_API_MODEL_NAME
```

The command writes JSON artifacts to `outputs/` by default. The directory is created at runtime and is not committed to the repository.

Supported local vLLM model aliases are:

| Alias | Hugging Face model |
| --- | --- |
| `qwen2.5-7b` | `Qwen/Qwen2.5-7B-Instruct` |
| `mistral-7b` | `mistralai/Mistral-7B-Instruct-v0.3` |
| `internlm2.5-7b` | `internlm/internlm2_5-7b-chat` |

<a id="repository-structure"></a>
## 🗂️ Repository Structure

```text
GridGuard/
|- benchmarks/
|  `- ieee123/
|     `- task_set/                  # IEEE-123 replay benchmark data
|- figures/                         # README figures
|  |- GridGuard_logo.png
|  `- framework.png
|- src/
|  |- agents/                       # Truthful, strategic, colluding, CMA-ES, and LLM agents
|  |- data/                         # IEEE-123 replay adapter
|  |- experiments/                  # Main experiment command, backends, prompts, and runners
|  |  `- prompts/                   # Prompt templates used by API and vLLM backends
|  |- markets/                      # Market-clearing mechanisms and prosumer model
|  |- utils/                        # Detection metrics and analysis helpers
|  |- paths.py                      # Shared path helpers
|  |- simulator.py                  # Episode runner and result serialization
|  `- __init__.py                   # Installed as the `gridguard` package root
|- LICENSE                          # MIT License
|- pyproject.toml                   # Package metadata
|- requirements.txt                 # Base dependencies
`- README.md
```

<a id="citation"></a>
## 📚 Citation

If you use GridGuard in your research, please cite:

```bibtex
@misc{gridguard2026,
  title={GridGuard: Detecting Incentive-Harmful Coordination of LLM Agents in Grid Energy Markets},
  author={Anonymous Authors},
  year={2026},
}
```

<a id="license"></a>
## 📄 License

GridGuard is released under the MIT License. See [`LICENSE`](LICENSE).
