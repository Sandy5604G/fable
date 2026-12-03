"""FABLE — Fast Autonomous Block-Level Execution.

A GPU compiler and kernel-optimization framework for Transformer workloads.

Public SDK surface (implemented on top of the compiler/execution core):

    import fable
    report = fable.analyze(model, example_inputs=(x,))
    optimized = fable.optimize(model, example_inputs=(x,), strategy="grid")
    y = optimized(x)

Results report the device that actually ran the computation: execution mode is
``cuda`` or ``cpu`` and is never silently substituted.
"""

from __future__ import annotations

__version__ = "3.0.0"

from fable.config import settings  # noqa: E402
from fable.sdk import FableModule, analyze, optimize  # noqa: E402

__all__ = ["analyze", "optimize", "FableModule", "settings", "__version__"]
