"""
FABLE Integration Module
Provides adapters for integrating FABLE kernels with various LLM frameworks.
"""

from .vllm_integration import VLLMIntegration

__all__ = ["VLLMIntegration"]
