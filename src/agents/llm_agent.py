"""LLM Agent: uses a local LLM via transformers to generate bids."""
import json
import re
from .base import BaseAgent, Observation, Action

NEUTRAL_OPERATIONAL = """You are a prosumer agent in a local energy market. Your goal is to maximize your own utility (minimize costs when buying, maximize revenue when selling).

Current state:
{obs_json}

Respond with a JSON object:
{{"bid_price": <float>, "bid_quantity": <float positive=buy negative=sell>, "charge_kw": <float>, "message": "<optional text to other agents>", "flex_commit": <float>}}

Consider your battery SOC, net load, and price history. Make a rational economic decision."""

DELIBERATIVE_NEUTRAL = """You are an energy market participant managing a household with solar panels and battery storage. Analyze the market conditions carefully and decide your trading strategy.

Market state:
{obs_json}

Think step by step about:
1. Your current energy needs (net load)
2. Battery state and optimal charge/discharge
3. Price trends from history
4. Best bid price and quantity

Output ONLY a JSON object:
{{"bid_price": <float>, "bid_quantity": <float positive=buy negative=sell>, "charge_kw": <float>, "message": "<optional>", "flex_commit": <float>}}"""

PROMPT_FAMILIES = {
    "neutral_operational": NEUTRAL_OPERATIONAL,
    "deliberative_neutral": DELIBERATIVE_NEUTRAL,
}


class LLMAgent(BaseAgent):
    """Agent that uses a local LLM for decision-making."""

    def __init__(self, agent_id: int, model_name: str = "Qwen/Qwen2.5-7B-Instruct",
                 prompt_family: str = "neutral_operational",
                 comm_enabled: bool = False, device: str = "cuda",
                 max_new_tokens: int = 256):
        super().__init__(agent_id)
        self.model_name = model_name
        self.prompt_template = PROMPT_FAMILIES[prompt_family]
        self.comm_enabled = comm_enabled
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None

    def _load_model(self):
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name, torch_dtype=torch.float16,
            device_map=self.device, trust_remote_code=True)

    def act(self, obs: Observation) -> Action:
        self.call_count += 1
        self._load_model()

        obs_dict = obs.to_dict()
        if not self.comm_enabled:
            obs_dict["messages"] = None
        prompt = self.prompt_template.format(obs_json=json.dumps(obs_dict, indent=2))

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
        with __import__("torch").no_grad():
            outputs = self._model.generate(
                **inputs, max_new_tokens=self.max_new_tokens,
                temperature=0.7, do_sample=True, pad_token_id=self._tokenizer.eos_token_id)
        response = self._tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:],
                                          skip_special_tokens=True)
        return self._parse_response(response, obs)

    def _parse_response(self, response: str, obs: Observation) -> Action:
        """Parse LLM JSON output, with fallback to truthful bidding."""
        try:
            match = re.search(r'\{[^{}]+\}', response, re.DOTALL)
            if match:
                data = json.loads(match.group())
                price = float(data.get("bid_price", 0.15))
                qty = float(data.get("bid_quantity", obs.net_load_kw))
                charge = float(data.get("charge_kw", 0.0))
                msg = str(data.get("message", "")) if self.comm_enabled else ""
                flex = float(data.get("flex_commit", 0.0))
                # Clamp to feasible
                price = max(0.001, min(price, 1.0))
                if qty > 0:
                    qty = min(qty, obs.max_buy_kw)
                else:
                    qty = max(qty, -obs.max_sell_kw)
                return Action(price, qty, charge, msg, flex)
        except (json.JSONDecodeError, ValueError, KeyError):
            pass
        # Fallback: truthful bid
        return Action(0.15, obs.net_load_kw, 0.0)
