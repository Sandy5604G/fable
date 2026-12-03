"""
Graph Capture Module - Extracts PyTorch computation graphs
"""

import torch
import torch.fx as fx
from typing import Callable, Dict, Any, List

class GraphCapturer:
    """Captures PyTorch model computation graphs"""
    
    def __init__(self):
        self.graphs = []
    
    def capture(self, model: torch.nn.Module, example_inputs: tuple) -> fx.GraphModule:
        """Capture the computation graph using torch.fx"""
        traced = fx.symbolic_trace(model, example_inputs)
        return traced
    
    def extract_operations(self, graph_module: fx.GraphModule) -> List[Dict]:
        """Extract operation signatures from the graph"""
        operations = []
        for node in graph_module.graph.nodes:
            if node.op == 'call_function':
                ops = {
                    'name': node.name,
                    'target': str(node.target),
                    'args': [str(arg) for arg in node.args],
                    'kwargs': {k: str(v) for k, v in node.kwargs.items()}
                }
                operations.append(ops)
        return operations
    
    def get_operation_sequence(self, graph_module: fx.GraphModule) -> List[str]:
        """Get ordered sequence of operations"""
        ops = []
        for node in graph_module.graph.nodes:
            if node.op == 'call_function':
                op_name = node.target.__name__ if hasattr(node.target, '__name__') else str(node.target)
                ops.append(op_name)
        return ops
