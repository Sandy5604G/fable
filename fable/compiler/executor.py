"""Execution of a fused candidate on a concrete model.

The executor resolves real parameters from the traced graph, so the generated
kernel runs on the model's actual weights rather than synthetic tensors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from fable.benchmark.harness import measure
from fable.compiler.patterns import FusionCandidate
from fable.core.device import resolve_device
from fable.core.errors import FableError
from fable.correctness.metrics import compare_tensors
from fable.ir import Graph, Op
from fable.kernels.triton_ops import (
    KernelConfig,
    run_fused_mlp,
    run_gated_elementwise,
    run_matmul,
)


def resolve_parameter(model: torch.nn.Module, dotted: str | None):
    if not dotted:
        return None
    for name, param in model.named_parameters():
        if name == dotted:
            return param
    for name, buffer in model.named_buffers():
        if name == dotted:
            return buffer
    obj = model
    try:
        for part in dotted.split("."):
            obj = getattr(obj, part)
        return obj
    except AttributeError:
        return None


@dataclass
class ExecutionOutcome:
    output: torch.Tensor
    latency_ms: float
    device: str
    kernel: str
    config: dict
    correctness: dict
    benchmark: dict | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self, include_output: bool = False) -> dict:
        payload = {
            "latency_ms": self.latency_ms,
            "device": self.device,
            "execution_mode": "cuda" if self.device.startswith("cuda") else "cpu",
            "kernel": self.kernel,
            "config": self.config,
            "correctness": self.correctness,
            "benchmark": self.benchmark,
            "notes": self.notes,
        }
        if include_output:
            payload["output_shape"] = list(self.output.shape)
            payload["output_dtype"] = str(self.output.dtype).replace("torch.", "")
        return payload


class CandidateExecutor:
    def __init__(
        self,
        model: torch.nn.Module,
        example_inputs: tuple,
        graph: Graph,
        candidate: FusionCandidate,
        device: str | None = None,
    ):
        self.model = model
        self.graph = graph
        self.candidate = candidate
        self.device = resolve_device(device)
        tensors = [t for t in example_inputs if isinstance(t, torch.Tensor)]
        if not tensors:
            raise FableError("The candidate executor requires a tensor example input.")
        self.example_input = tensors[0]
        self._weights: dict | None = None
        self._notes: list[str] = []

    # -- checks ---------------------------------------------------------------

    def executable(self) -> tuple[bool, str]:
        if self.candidate.kernel not in {"fused_mlp", "matmul_gelu"}:
            return False, f"Kernel '{self.candidate.kernel}' has no model executor."
        if not self.candidate.eligible:
            return False, "Candidate is not eligible: " + "; ".join(self.candidate.reasons)
        non_input = {op.id for op in self.graph.ops if op.kind != "input"}
        if not set(self.candidate.op_ids) >= non_input:
            return False, (
                "The candidate does not cover the whole graph. FABLE does not silently run the rest of "
                "the model in PyTorch for an 'optimized' result; use the Kernel Lab for block-level measurements."
            )
        if self.example_input.ndim < 2:
            return False, "Input tensors must have at least 2 dimensions."
        return True, "ready"

    def _linear_ops(self) -> list[Op]:
        by_id = self.graph.index()
        return [by_id[op_id] for op_id in self.candidate.op_ids if by_id[op_id].kind in {"linear", "matmul"}]

    def _load_weights(self) -> dict:
        if self._weights is not None:
            return self._weights
        ops = self._linear_ops()
        if not ops:
            raise FableError("No projection ops found in the candidate.")
        dtype = self.example_input.dtype
        resolved = []
        for op in ops:
            if op.kind == "linear":
                w = resolve_parameter(self.model, op.attrs.get("weight_parameter"))
                if w is None:
                    raise FableError(
                        f"Could not resolve weight parameter '{op.attrs.get('weight_parameter')}' for {op.id}."
                    )
                w = w.detach().to(device=self.device, dtype=dtype)
                # nn.Linear stores (out, in); kernels consume (in, out).
                w = w.t().contiguous() if w.shape[0] == op.attrs.get("out_features") else w.contiguous()
                b = None
                if op.attrs.get("bias"):
                    b = resolve_parameter(self.model, op.attrs.get("bias_parameter"))
                    if b is None:
                        raise FableError(f"Linear {op.id} has a bias but it could not be resolved.")
                    b = b.detach().to(device=self.device, dtype=dtype).contiguous()
                resolved.append({"weight": w, "bias": b, "op": op})
            else:
                parameters = (op.attrs or {}).get("parameters") or []
                if not parameters:
                    raise FableError("MatMul op has no resolvable parameter weight.")
                w = resolve_parameter(self.model, parameters[0])
                if w is None:
                    raise FableError(f"Could not resolve matmul parameter '{parameters[0]}'.")
                w = w.detach().to(device=self.device, dtype=dtype)
                resolved.append({"weight": w.contiguous(), "bias": None, "op": op})
        self._weights = {"ops": resolved, "dtype": dtype}
        return self._weights

    # -- execution ------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor | None = None,
        config: KernelConfig | dict | None = None,
        *,
        strategy: str = "fused",
    ) -> torch.Tensor:
        ok, reason = self.executable()
        if not ok:
            raise FableError(reason)
        x = self.example_input if x is None else x
        if not isinstance(x, torch.Tensor):
            raise FableError("Input must be a tensor")
        x = x.to(device=self.device, dtype=self.example_input.dtype)
        weights = self._load_weights()
        entries = weights["ops"]

        with torch.no_grad():
            if strategy == "block" and self.candidate.kernel == "fused_mlp":
                return self._forward_block_pipeline(x)

            if self.candidate.kernel == "matmul_gelu":
                entry = entries[0]
                w = entry["weight"]
                k = x.shape[-1]
                if w.shape[0] != k:
                    if w.shape[1] == k:
                        w = w.t().contiguous()
                    else:
                        raise FableError(f"Weight shape {tuple(w.shape)} is incompatible with K={k}")
                return run_matmul(x, w, activation=self.candidate.activation, config=config)

            if self.candidate.gated:
                if len(entries) != 3:
                    raise FableError(f"Gated MLP expects 3 projections, found {len(entries)}")
                gate, up, down = entries
                return run_fused_mlp(
                    x,
                    gate["weight"],
                    gate["bias"],
                    up["weight"],
                    up["bias"],
                    down["weight"],
                    down["bias"],
                    activation=self.candidate.activation or "silu",
                    gated=True,
                    config=config,
                )

            if len(entries) != 2:
                raise FableError(f"MLP expects 2 projections, found {len(entries)}")
            first, second = entries
            return run_fused_mlp(
                x,
                first["weight"],
                first["bias"],
                None,
                None,
                second["weight"],
                second["bias"],
                activation=self.candidate.activation or "gelu",
                gated=False,
                config=config,
            )

    def _forward_block_pipeline(self, x: torch.Tensor) -> torch.Tensor:
        """Block fusion: fused matmul+activation epilogue, then separate Triton matmul.

        Unlike the single-kernel path this never recomputes the up-projection for
        each N-tile, at the cost of materialising the hidden activation once.
        """
        entries = self._weights["ops"]

        def project(inp: torch.Tensor, entry: dict, activation: str | None = None) -> torch.Tensor:
            return run_matmul(
                inp,
                entry["weight"],
                activation=activation,
                bias=entry["bias"],
            )

        activation = self.candidate.activation
        if self.candidate.gated:
            if len(entries) != 3:
                raise FableError(f"Gated MLP expects 3 projections, found {len(entries)}")
            gate = project(x, entries[0])
            up = project(x, entries[1])
            hidden = run_gated_elementwise(gate, up, activation=activation or "silu")
            return project(hidden, entries[2])
        if len(entries) != 2:
            raise FableError(f"MLP expects 2 projections, found {len(entries)}")
        hidden = project(x, entries[0], activation=activation)
        return project(hidden, entries[1])

    def reference(self, x: torch.Tensor | None = None) -> torch.Tensor:
        x = self.example_input if x is None else x
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                out = self.model(x.to(self.device))
        finally:
            self.model.train(was_training)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out

    def run_and_verify(
        self,
        config: KernelConfig | dict | None = None,
        *,
        warmup: int = 10,
        reps: int = 30,
        benchmark: bool = True,
        rtol: float | None = None,
        atol: float | None = None,
    ) -> ExecutionOutcome:
        ok, reason = self.executable()
        if not ok:
            raise FableError(reason)
        compile_start = torch.cuda.Event(enable_timing=True) if self.device.startswith("cuda") else None
        compile_end = torch.cuda.Event(enable_timing=True) if self.device.startswith("cuda") else None
        if compile_start and compile_end:
            compile_start.record()
        output = self.forward(config=config)
        compile_time_ms = None
        if compile_start and compile_end:
            compile_end.record()
            torch.cuda.synchronize()
            compile_time_ms = compile_start.elapsed_time(compile_end)

        reference = self.reference()
        correctness = compare_tensors(reference, output, rtol=rtol, atol=atol)

        bench_dict = None
        latency = float("nan")
        if benchmark:
            result = measure(
                lambda: self.forward(config=config),
                label="fable_fused",
                device=self.device,
                warmup=warmup,
                reps=reps,
                compile_time_ms=compile_time_ms,
            )
            latency = result.median_ms
            bench_dict = result.as_dict(include_samples=True)
        else:
            latency = compile_time_ms if compile_time_ms is not None else float("nan")

        return ExecutionOutcome(
            output=output,
            latency_ms=latency,
            device=self.device,
            kernel=self.candidate.kernel or "unknown",
            config=config.as_dict() if isinstance(config, KernelConfig) else dict(config or {}),
            correctness=correctness,
            benchmark=bench_dict,
            notes=list(self._notes),
        )
