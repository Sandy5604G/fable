"""Memory-traffic analysis.

All numbers are analytical byte counts derived from IR tensor shapes. They are
labelled ``theoretical``; actual DRAM traffic depends on caching and tiling and
is not claimed without hardware counters.
"""

from __future__ import annotations

from fable.ir import DTYPE_BYTES, Graph, Op


def format_bytes(value: float | int | None) -> str:
    if value is None:
        return "unknown"
    value = float(value)
    if value >= 2**30:
        return f"{value / 2**30:.2f} GiB"
    if value >= 2**20:
        return f"{value / 2**20:.1f} MiB"
    if value >= 1024:
        return f"{value / 1024:.1f} KiB"
    return f"{value:.0f} B"


def _tensor_bytes(shape, dtype: str) -> int | None:
    if not shape:
        return None
    total = 1
    for dim in shape:
        try:
            total *= int(dim)
        except (TypeError, ValueError):
            return None
    if total <= 0:
        return None
    return total * DTYPE_BYTES.get(dtype, 4)


def op_traffic(op: Op) -> dict:
    dtype = op.tensor.dtype if op.tensor else "float32"
    out_bytes = _tensor_bytes(op.tensor.shape if op.tensor else None, dtype)
    bpp = DTYPE_BYTES.get(dtype, 4)
    read = 0
    write = out_bytes or 0
    params = 0
    known = out_bytes is not None
    weight_bytes = None

    if op.kind == "linear":
        in_shape = None
        in_features = op.attrs.get("in_features")
        out_features = op.attrs.get("out_features")
        if op.tensor and op.tensor.shape and out_features:
            in_shape = list(op.tensor.shape[:-1]) + [in_features]
        read_bytes = _tensor_bytes(in_shape, dtype)
        weight_bytes = (in_features * out_features * bpp) if in_features and out_features else None
        read = read_bytes or 0
        params = weight_bytes or 0
        if op.attrs.get("bias") and out_features:
            params += out_features * bpp
        if weight_bytes:
            read += weight_bytes
        known = known and read_bytes is not None
    elif op.kind == "matmul":
        first = _tensor_bytes(op.tensor.shape if op.tensor else None, dtype)
        params = 0
        read = first or 0
        known = first is not None
    elif op.kind in {"activation", "softmax", "layernorm"}:
        read = out_bytes or 0
        if op.kind == "layernorm":
            params = 2 * ((op.tensor.shape[-1] if op.tensor and op.tensor.shape else 0) * bpp)
    elif op.kind in {"multiply", "add"}:
        per_input = _tensor_bytes(op.tensor.shape if op.tensor else None, dtype)
        count = max(1, len(op.inputs))
        read = (per_input or 0) * count
    else:
        read = out_bytes or 0

    return {
        "op_id": op.id,
        "kind": op.kind,
        "name": op.name,
        "dtype": dtype,
        "read_bytes": read if known else None,
        "write_bytes": write if known else None,
        "param_bytes": params,
        "total_bytes": (read + write + params) if known else None,
        "arithmetic_intensity_hint": None,
    }


def graph_traffic(graph: Graph) -> dict:
    per_op = [op_traffic(op) for op in graph.ops if op.kind != "input"]
    total = sum(item["total_bytes"] or 0 for item in per_op)
    intermediates = []
    consumed_values = {value for op in graph.ops for value in op.inputs}
    for op in graph.ops:
        if op.kind == "input":
            continue
        for value in op.outputs:
            if value in consumed_values:
                intermediates.append(
                    {
                        "op_id": op.id,
                        "kind": op.kind,
                        "value": value,
                        "shape": list(op.tensor.shape) if op.tensor and op.tensor.shape else None,
                        "dtype": op.tensor.dtype if op.tensor else None,
                        "bytes": _tensor_bytes(op.tensor.shape if op.tensor else None, op.tensor.dtype if op.tensor else "float32"),
                    }
                )
    return {
        "per_op": per_op,
        "total_bytes": total,
        "total_bytes_human": format_bytes(total),
        "intermediates": intermediates,
        "intermediate_bytes": sum(i["bytes"] or 0 for i in intermediates),
        "intermediate_bytes_human": format_bytes(sum(i["bytes"] or 0 for i in intermediates)),
        "launch_count": len([op for op in graph.ops if op.kind != "input"]),
        "theoretical": True,
        "note": "Analytical counts from tensor shapes. Real DRAM traffic depends on caching and tiling.",
    }


def candidate_traffic(candidate) -> dict:
    """Traffic for a candidate region: PyTorch materialization vs fused ideal."""
    dims = candidate.dims or {}
    m, k, h, n = (dims.get("M"), dims.get("K"), dims.get("H"), dims.get("N"))
    bpp = DTYPE_BYTES.get(candidate.dtype, 4)
    if not all([m, k, h, n]):
        return {
            "available": False,
            "reason": "Dimensions must be known to compute memory traffic.",
            "dtype": candidate.dtype,
        }

    x_bytes = m * k * bpp
    out_bytes = m * n * bpp
    hidden_bytes = m * h * bpp

    unfused_ops = []
    unfused_total = 0

    def add(label, read, write):
        nonlocal unfused_total
        unfused_ops.append({"label": label, "read_bytes": int(read), "write_bytes": int(write), "total_bytes": int(read + write)})
        unfused_total += read + write

    if candidate.gated:
        add("gate projection (x @ W1)", x_bytes + k * h * bpp, hidden_bytes)
        add("up projection (x @ W2)", x_bytes + k * h * bpp, hidden_bytes)
        add("SiLU/GELU activation + gate multiply", 2 * hidden_bytes, hidden_bytes)
        add("down projection (h @ W3)", hidden_bytes + h * n * bpp, out_bytes)
        ideal_fused_bytes = x_bytes + 2 * k * h * bpp + h * n * bpp + out_bytes
    else:
        add("projection 1 (x @ W1)", x_bytes + k * h * bpp, hidden_bytes)
        add(f"{candidate.activation or 'activation'} activation", hidden_bytes, hidden_bytes)
        add("projection 2 (h @ W2)", hidden_bytes + h * n * bpp, out_bytes)
        ideal_fused_bytes = x_bytes + k * h * bpp + h * n * bpp + out_bytes

    eliminated = unfused_total - ideal_fused_bytes
    return {
        "available": True,
        "dtype": candidate.dtype,
        "dims": dims,
        "hidden_tensor_bytes": hidden_bytes,
        "input_bytes": x_bytes,
        "output_bytes": out_bytes,
        "unfused": {
            "ops": unfused_ops,
            "total_bytes": unfused_total,
            "total_bytes_human": format_bytes(unfused_total),
            "launch_count": len(unfused_ops),
        },
        "fused_ideal": {
            "total_bytes": ideal_fused_bytes,
            "total_bytes_human": format_bytes(ideal_fused_bytes),
            "launch_count": 1,
            "note": "Idealized: each operand read once. Tiled kernels re-read tiles; L2 absorbs some of this.",
        },
        "eliminated_bytes": eliminated,
        "eliminated_bytes_human": format_bytes(eliminated),
        "eliminated_intermediate_reads_writes": "hidden activation materialization removed",
        "theoretical": True,
    }
