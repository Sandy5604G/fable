"""Pre-declared counter-tests, one per cause.

A counter-test is the experiment that would separate a hypothesis from its
alternatives. It stays ``not_run`` until someone executes it and records the
result; proposing it is not evidence.
"""

from __future__ import annotations

CATALOGUE = {
    "launch_geometry": {
        "kind": "grid_sweep",
        "description": (
            "Re-run with a configuration whose grid covers at least twice the SM count "
            "and compare steady-state latency at the same shape."
        ),
    },
    "projection_recomputation": {
        "kind": "block_n_sweep",
        "description": (
            "Re-run with BLOCK_N >= N so a single output tile exists, then compare "
            "steady-state latency."
        ),
    },
    "intermediate_traffic": {
        "kind": "profiler_traffic",
        "description": (
            "Profile global-memory traffic for both paths with a hardware profiler and "
            "compare the measured bytes with the analytical estimate."
        ),
    },
    "resource_pressure": {
        "kind": "cache_key_inspection",
        "description": (
            "Bind compiled metadata to the measured configuration (keyed Triton cache "
            "inspection, or one configuration per process) and compare register and "
            "shared-memory use across configurations."
        ),
    },
    "achieved_occupancy": {
        "kind": "profiler_occupancy",
        "description": (
            "Collect achieved occupancy counters from a hardware profiler for both paths "
            "at the same shape."
        ),
    },
    "launch_overhead": {
        "kind": "launch_microbenchmark",
        "description": (
            "Time an empty kernel launch with CUDA events and subtract that cost from the "
            "per-call time of each path."
        ),
    },
    "precision_mode": {
        "kind": "compiled_precision_probe",
        "description": (
            "Dump the compiled kernel's dot-product precision settings (for example "
            "input_precision / allow_tf32) and compare them between paths."
        ),
    },
    "cache_behaviour": {
        "kind": "profiler_cache",
        "description": (
            "Profile L2 hit rate and DRAM throughput for both paths at the same shape and "
            "compare the counters."
        ),
    },
}


def for_cause(cause_id: str) -> dict:
    entry = CATALOGUE[cause_id]
    return {
        "kind": entry["kind"],
        "description": entry["description"],
        "status": "not_run",
        "evidence_ref": None,
    }
