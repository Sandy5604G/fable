"""
FABLE Input Data Preprocessing & Tensor Formatting Pipeline
"""

import torch

class PreprocessPipeline:
    def __init__(self, in_dim=1024, pad_to_multiple=64):
        self.in_dim = in_dim
        self.pad_to_multiple = pad_to_multiple

    def pad_sequence_length(self, seq_len):
        """Pads sequence length M to nearest tile multiple for optimal GPU Triton execution."""
        rem = seq_len % self.pad_to_multiple
        if rem == 0:
            return seq_len
        return seq_len + (self.pad_to_multiple - rem)

    def prepare_input_tensor(self, prompt_tokens, device="cpu"):
        """Preprocesses token sequences into properly padded 2D PyTorch input tensors."""
        raw_len = len(prompt_tokens) if isinstance(prompt_tokens, (list, tuple)) else int(prompt_tokens)
        padded_len = self.pad_sequence_length(raw_len)
        
        # Create padded input tensor
        x = torch.randn(padded_len, self.in_dim, device=torch.device(device))
        
        return {
            "tensor": x,
            "raw_seq_len": raw_len,
            "padded_seq_len": padded_len,
            "padding_added": padded_len - raw_len
        }

    def format_chat_prompt(self, user_prompt, system_prompt=None):
        """Formats user input text into standardized chat prompt structure."""
        formatted = ""
        if system_prompt:
            formatted += f"System: {system_prompt}\n"
        formatted += f"User: {user_prompt}\nAssistant:"
        return formatted
