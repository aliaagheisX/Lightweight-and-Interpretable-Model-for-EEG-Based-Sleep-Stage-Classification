# Written by Claude Opus 5.5 (claude-opus-5-5)
# User prompt: "create new file with attention and no need for decorator just
# ATTENTION_REGISTRY = {"self-attn": SelfAttn, "multihead": MultiHead} ... use the one exist in pytorch already"
import torch.nn as nn


class MultiHead(nn.Module):
    """PyTorch nn.MultiheadAttention over time. x: (B, L, C) -> (B, L, C); c must be divisible by heads."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.mha = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        return self.mha(x, x, x, need_weights=False)[0]


class SelfAttn(MultiHead):
    """Paper's simple self-attention = single-head attention."""

    def __init__(self, c):
        super().__init__(c, heads=1)


ATTENTION_REGISTRY = {"self-attn": SelfAttn, "multihead": MultiHead}
