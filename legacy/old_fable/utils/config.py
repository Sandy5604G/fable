"""
Configuration utilities for FABLE
"""

import json
from typing import Dict, Any

def load_config(config_path: str = "config.json") -> Dict[str, Any]:
    """Load configuration from JSON file"""
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return {
            "iterations": 10,
            "block_size": 128,
            "learning_rate": 1e-5
        }
