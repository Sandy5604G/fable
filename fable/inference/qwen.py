"""Qwen2.5-0.5B-Instruct integration.

Loading and generation are real; every throughput number is derived from wall
clock timestamps of actual generated tokens. If the model cannot be loaded (no
``transformers``, no weights, OOM), the reason is reported verbatim and no
fabricated tokens-per-second value is produced.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import torch

from fable.config import settings
from fable.core.device import resolve_device


@dataclass
class EngineStatus:
    state: str = "unloaded"  # unloaded | loading | ready | error
    model_id: str | None = None
    dtype: str | None = None
    device: str | None = None
    parameters: int | None = None
    loaded_at: str | None = None
    last_error: str | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "state": self.state,
            "model_id": self.model_id,
            "dtype": self.dtype,
            "device": self.device,
            "parameters": self.parameters,
            "loaded_at": self.loaded_at,
            "last_error": self.last_error,
            "configured_model": settings.qwen_model_id,
            "notes": self.notes,
        }


class QwenEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status = EngineStatus()
        self.model = None
        self.tokenizer = None
        self.device: str | None = None

    def dependencies(self) -> dict:
        result = {"transformers": None, "accelerate": None, "torch": torch.__version__}
        for name in ("transformers", "accelerate"):
            try:
                module = __import__(name)
                result[name] = getattr(module, "__version__", "installed")
            except Exception:
                result[name] = None
        return result

    def load(self, model_id: str | None = None, dtype: str = "float16") -> dict:
        with self._lock:
            if self.status.state == "ready":
                return self.status.as_dict()

            model_id = model_id or settings.qwen_model_id
            deps = self.dependencies()
            if deps["transformers"] is None:
                self.status = EngineStatus(
                    state="error",
                    model_id=model_id,
                    last_error="The 'transformers' package is not installed; Qwen generation is unavailable.",
                )
                return self.status.as_dict()

            device = resolve_device(None)

            self.status = EngineStatus(state="loading", model_id=model_id, dtype=dtype, device=device)
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
                tokenizer = AutoTokenizer.from_pretrained(
                    model_id,
                    token=settings.hf_token,
                    local_files_only=not settings.allow_model_download,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    torch_dtype=torch_dtype,
                    token=settings.hf_token,
                    local_files_only=not settings.allow_model_download,
                    low_cpu_mem_usage=True,
                )
                model.to(device)
                model.eval()
                self.tokenizer = tokenizer
                self.model = model
                self.device = device
                parameters = sum(p.numel() for p in model.parameters())
                load_notes = [
                    f"Loaded with transformers {deps['transformers']}.",
                    "Throughput is measured from generated-token timestamps, not estimated.",
                ]
                if not device.startswith("cuda"):
                    load_notes.append(
                        "Generation is running on CPU because no CUDA device was selected; "
                        "any tokens/s figure describes CPU execution."
                    )
                self.status = EngineStatus(
                    state="ready",
                    model_id=model_id,
                    dtype=dtype,
                    device=device,
                    parameters=parameters,
                    loaded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    notes=load_notes,
                )
            except Exception as exc:
                self.status = EngineStatus(
                    state="error",
                    model_id=model_id,
                    dtype=dtype,
                    last_error=f"{type(exc).__name__}: {exc}",
                    notes=["If this is an out-of-memory error, free memory on the selected device or use a smaller model."],
                )
            return self.status.as_dict()

    def unload(self) -> dict:
        with self._lock:
            self.model = None
            self.tokenizer = None
            if self.device and self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.device = None
            self.status = EngineStatus(state="unloaded", notes=["Model released."])
            return self.status.as_dict()

    def _build_inputs(self, prompt: str) -> dict:
        if self.tokenizer is None:
            raise RuntimeError("Model is not loaded.")
        if not self.device:
            raise RuntimeError("Model device is unknown; reload the model.")
        messages = [{"role": "user", "content": prompt}]
        try:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = prompt
        encoded = self.tokenizer(text, return_tensors="pt")
        return {key: value.to(self.device) for key, value in encoded.items()}

    def generate_stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ):
        """Yield events: ``start``, ``token``, ``done``. Raises with the real error."""
        if self.status.state != "ready" or self.model is None:
            raise RuntimeError(
                "Qwen model is not loaded. Call POST /api/inference/load first "
                f"(current state: {self.status.state})."
            )
        from transformers import TextIteratorStreamer

        inputs = self._build_inputs(prompt)
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        error: dict = {}

        def _run():
            try:
                with torch.inference_mode():
                    self.model.generate(**generation_kwargs)
            except Exception as exc:  # forwarded to the caller
                error["message"] = f"{type(exc).__name__}: {exc}"
                streamer.end()

        thread = threading.Thread(target=_run, daemon=True)
        start = time.perf_counter()
        thread.start()
        yield {"type": "start", "prompt_tokens": prompt_tokens, "model": self.status.model_id}

        first_token_at = None
        last_token_at = None
        text_so_far = ""
        token_count = 0
        try:
            for chunk in streamer:
                now = time.perf_counter()
                if not chunk:
                    continue
                if first_token_at is None:
                    first_token_at = now
                last_token_at = now
                text_so_far += chunk
                token_count = len(self.tokenizer(text_so_far, add_special_tokens=False)["input_ids"])
                yield {
                    "type": "token",
                    "text": chunk,
                    "tokens": token_count,
                    "elapsed_s": round(now - start, 4),
                }
        finally:
            thread.join(timeout=5)

        if error:
            raise RuntimeError(error["message"])

        end = time.perf_counter()
        decode_s = (last_token_at - first_token_at) if first_token_at and last_token_at else 0.0
        ttft_s = (first_token_at - start) if first_token_at else None
        tokens_per_second = (token_count / decode_s) if decode_s and token_count > 1 else None
        yield {
            "type": "done",
            "text": text_so_far,
            "generated_tokens": token_count,
            "prompt_tokens": prompt_tokens,
            "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
            "decode_s": round(decode_s, 4),
            "tokens_per_second": round(tokens_per_second, 2) if tokens_per_second else None,
            "total_s": round(end - start, 4),
            "note": "tokens/s is computed over the decode window (after the first streamed token).",
        }

    def generate(self, prompt: str, *, max_new_tokens: int = 128, temperature: float = 0.7, top_p: float = 0.9) -> dict:
        final = None
        for event in self.generate_stream(prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p):
            if event["type"] == "done":
                final = event
        if final is None:
            raise RuntimeError("Generation produced no output.")
        return final


engine = QwenEngine()


def inference_status() -> dict:
    from fable.core.device import get_gpu_info

    gpu = get_gpu_info()
    deps = engine.dependencies()
    return {
        "engine": engine.status.as_dict(),
        "dependencies": deps,
        "gpu": gpu.as_dict(),
        "ready": engine.status.state == "ready",
        "honesty_note": "FABLE reports the actual runtime state. If loading fails, the error is shown unchanged.",
    }
