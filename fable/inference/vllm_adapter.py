"""Experimental vLLM adapter.

FABLE does not ship or vendor vLLM. This adapter probes the environment and
validates artifacts. It never reports a deployment as successful unless vLLM is
actually importable *and* the integration path exists, which today it does not:
registering custom Triton ops into a vLLM worker requires version-specific
plugin APIs that FABLE has not validated. The response says exactly that.
"""

from __future__ import annotations

import importlib


def probe_vllm() -> dict:
    try:
        module = importlib.import_module("vllm")
        return {
            "installed": True,
            "version": getattr(module, "__version__", "unknown"),
            "path": getattr(module, "__file__", None),
        }
    except Exception as exc:
        return {
            "installed": False,
            "version": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def validate_deployment_artifacts(*, kernel_source: str | None, model_id: str | None) -> dict:
    """Validate what FABLE *can* validate without claiming a vLLM deployment."""
    problems = []
    if not kernel_source:
        problems.append("No kernel source was supplied.")
    if not model_id:
        problems.append("No target model id was supplied.")
    probe = probe_vllm()
    if not probe["installed"]:
        return {
            "status": "unavailable",
            "vllm": probe,
            "artifacts_valid": not problems,
            "problems": problems,
            "deployed": False,
            "message": (
                "vLLM is not installed in this environment. FABLE did not deploy anything. "
                "Install a matching vLLM build for your CUDA/torch versions to use this integration."
            ),
        }
    return {
        "status": "not_implemented",
        "vllm": probe,
        "artifacts_valid": not problems,
        "problems": problems,
        "deployed": False,
        "message": (
            "vLLM is importable, but FABLE does not yet register its Triton kernels into vLLM's "
            "worker. That requires a version-specific custom-op integration that has not been "
            "validated, so no deployment is reported. Use the Hugging Face generation path for "
            "measured tokens/s instead."
        ),
        "next_steps": [
            "Pin a vLLM release and implement a custom op plugin for the target kernel.",
            "Run vLLM's accuracy tests against the fused kernel before claiming a speedup.",
        ],
    }
