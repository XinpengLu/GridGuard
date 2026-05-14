"""Local vLLM backend for GridGuard experiments."""

from __future__ import annotations

import gc
from pathlib import Path

from gridguard.experiments.prompts import INTERNLM_SYSTEM_PROMPT
from gridguard.paths import HF_CACHE_DIR

MODEL_SPECS = {
    "qwen2.5-7b": {
        "path": "Qwen/Qwen2.5-7B-Instruct",
        "family": "qwen",
    },
    "mistral-7b": {
        "path": "mistralai/Mistral-7B-Instruct-v0.3",
        "family": "mistral",
    },
    "internlm2.5-7b": {
        "path": "internlm/internlm2_5-7b-chat",
        "family": "internlm",
    },
}


class PromptedVLLMBackend:
    """vLLM backend with model-specific prompt wrapping."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        family: str,
        max_model_len: int,
        gpu_memory_utilization: float,
        temperature: float,
        max_tokens: int,
    ):
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Transformers is required for vLLM experiment prompts.") from exc

        try:
            from vllm import LLM, SamplingParams
        except Exception as exc:  # pragma: no cover
            raise RuntimeError('vLLM is not available. Install it with: pip install -e ".[vllm]"') from exc

        self.model_name = model_name
        self.model_path = model_path
        self.local_model_path = resolve_local_model_path(model_path)
        self.family = family
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.local_model_path),
            trust_remote_code=True,
            cache_dir=str(HF_CACHE_DIR),
            local_files_only=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        sampling_kwargs = {
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if family == "internlm":
            sampling_kwargs["stop"] = ["<|im_end|>"]
        self.sampling_params = SamplingParams(**sampling_kwargs)

        self.llm = LLM(
            model=str(self.local_model_path),
            trust_remote_code=True,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            download_dir=str(HF_CACHE_DIR),
        )

    def _format_prompt(self, prompt: str) -> str:
        if self.family == "mistral":
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )

        if self.family == "internlm":
            prefix = ""
            if not getattr(self.tokenizer, "add_bos_token", False):
                prefix = self.tokenizer.bos_token or ""
            return (
                f"{prefix}<|im_start|>system\n{INTERNLM_SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )

        return prompt

    def generate(self, prompts: list[str]) -> list[str]:
        wrapped = [self._format_prompt(prompt) for prompt in prompts]
        outputs = self.llm.generate(wrapped, self.sampling_params, use_tqdm=False)
        return [out.outputs[0].text for out in outputs]

    def close(self):
        try:
            del self.llm
        except Exception:
            pass
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


def resolve_local_model_path(model_id: str) -> Path:
    repo_dir = HF_CACHE_DIR / f"models--{model_id.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    if snapshots_dir.exists():
        snapshot_paths = sorted(path for path in snapshots_dir.iterdir() if path.is_dir())
        if snapshot_paths:
            return snapshot_paths[-1]
    return Path(model_id)
