# Written by Claude Opus 5.5 (claude-opus-5-5)
# User prompt: "create new file with attention and no need for decorator just
# ATTENTION_REGISTRY = {"self-attn": SelfAttn, "multihead": MultiHead} ... use the one exist in pytorch already"
# (+ AttnPool, prompt: "Go with your recommendation ... Run stage1 with new arch": attention pooling replaces flatten)
import torch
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


class AttnPool(nn.Module):
    """Attention pooling over positions: score each position, softmax, weighted sum. x: (B, C, L) -> (B, C)."""

    def __init__(self, c):
        super().__init__()
        self.score = nn.Linear(c, 1)

    def forward(self, x):
        weights = torch.softmax(self.score(x.transpose(1, 2)), dim=1)  # (B, L, 1)
        return (x @ weights).squeeze(2)


ATTENTION_REGISTRY = {"self-attn": SelfAttn, "multihead": MultiHead}
