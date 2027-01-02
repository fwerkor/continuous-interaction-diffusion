"""Inference-only Stage C Display residual; the original LM head stays unchanged."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class DisplayLowRankAdapter(nn.Module):
    """An output-only residual, not a modification to the tied LM head."""

    def __init__(
        self, hidden_size: int, vocab_size: int, rank: int = 32, alpha: float | None = None
    ):
        super().__init__()
        if hidden_size <= 0 or vocab_size <= 0 or rank <= 0:
            raise ValueError("Display LoRA dimensions must be positive")
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.rank = int(rank)
        self.alpha = float(rank if alpha is None else alpha)
        if not 0 < self.alpha < float("inf"):
            raise ValueError("Display LoRA alpha must be finite and positive")
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, vocab_size, bias=False)
        nn.init.normal_(self.down.weight, std=1.0 / (hidden_size**0.5))
        nn.init.zeros_(self.up.weight)
        self.enabled = True

    def forward(self, hidden: Tensor) -> Tensor:
        if not self.enabled:
            return hidden.new_zeros((*hidden.shape[:-1], self.vocab_size))
        # Train the small residual in fp32 even with a bf16 frozen backbone.
        value = self.up(self.down(hidden.to(self.down.weight.dtype))) * (self.alpha / self.rank)
        return value.to(hidden.dtype)


def attach_display_adapter(adapter: nn.Module, *, rank: int = 32, alpha: float | None = None):
    if getattr(adapter, "stage_c_display", None) is not None:
        raise ValueError("a Stage C Display adapter is already attached")
    module = DisplayLowRankAdapter(adapter.d_model, adapter.vocab_size, rank, alpha)
    module.to(device=adapter.input_embeddings.weight.device, dtype=torch.float32)
    adapter.stage_c_display = module
    return module
