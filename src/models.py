# Written by Claude Opus 5.5 (claude-opus-5-5)
# User prompts: "implement the models inside src" (SleepSatelightFTC, Ito & Tanaka, IEEE Access 2025,
# Fig. 1 epoch-wise model + Fig. 2 context model); "create new file with attention ... pass to model the
# attention mechanism I want" (attention classes live in attention.py, model receives the class);
# "create new constants.py with those and make dataset use it and models" (fs/n_time/n_freq/n_classes -> constants.py);
# "should be build_from_cfg(that take model config)" (build_model -> build_from_cfg(model_cfg));
# "let's make them all configurable with defaults current behaviour" "add config in model to use only time only freq and both the default is both" (branches)
#
# Our reading of ambiguous parts of Fig. 1 (no official code found), chosen because it matches the paper's
# 4.7e5 parameters and the ~1.8x increase at 100 Hz:
#   - "m" inside a block = block index i (1..m_blocks); block i gets 32*i channels
#   - self-attention: single head, Q/K/V/O projections, 32*i output channels
#   - first "+" = concatenation [input, attention] -> 64*i channels; dense (per time step) -> 32*(i+1)
#   - second "+" has no shape-consistent reading -> configurable (`fc_residual`), default off
#   - 2D depthwise conv (fs/2 x 1, 2 per map) == Conv1d(16, 32, fs/2, groups=16)
#   - BatchNorm eps/momentum = Keras defaults (paper's Adam eps=1e-7 suggests Keras)
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.attention import ATTENTION_REGISTRY
from src.constants import DATA_SAMPLE_FREQ, DATA_N_TIME, DATA_N_FREQ, N_CLASSES


def bn(c):
    return nn.BatchNorm1d(c, eps=1e-3, momentum=0.01)


class Block(nn.Module):
    """attention -> BN -> dropout -> concat input -> dense -> BN -> ReLU -> dropout -> avgpool/4"""

    def __init__(self, i, attention, attention_kwargs, dropout, fc_residual):
        super().__init__()
        c = 32 * i
        self.attn = attention(c, **attention_kwargs)
        self.bn1, self.bn2 = bn(c), bn(32 * (i + 1))
        self.fc = nn.Linear(2 * c, 32 * (i + 1))
        self.skip = nn.Linear(2 * c, 32 * (i + 1)) if fc_residual else None
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # x: (B, C, L)
        a = self.attn(x.transpose(1, 2)).transpose(1, 2)
        h = torch.cat([x, self.drop(self.bn1(a))], dim=1)
        y = self.drop(F.relu(self.bn2(self.fc(h.transpose(1, 2)).transpose(1, 2))))
        if self.skip is not None:
            y = y + self.skip(h.transpose(1, 2)).transpose(1, 2)
        return F.avg_pool1d(y, 4)


class Branch(nn.Module):
    """One input branch (time or frequency) of Fig. 1."""

    def __init__(self, fs, m_blocks, attention, attention_kwargs, dropout, fc_residual):
        super().__init__()
        k = fs // 2
        self.conv = nn.Conv1d(1, 16, k, padding="same")
        self.depthwise = nn.Conv1d(16, 32, k, padding="same", groups=16)
        self.bn, self.drop = bn(32), nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[Block(i, attention, attention_kwargs, dropout, fc_residual) for i in range(1, m_blocks + 1)])

    def forward(self, x):  # x: (B, 1, L)
        x = F.avg_pool1d(self.drop(F.relu(self.bn(self.depthwise(self.conv(x))))), 4)
        return self.blocks(x).flatten(1)


class EpochModel(nn.Module):
    """Fig. 1: time branch + frequency branch -> FC 300 -> FC 5 (logits; softmax is in the loss)."""

    def __init__(self, attention, attention_kwargs=None, m_blocks=3, dropout=0.2, fc_residual=False, feat_dim=300, branches="both"):
        """attention: class from ATTENTION_REGISTRY, built as attention(channels, **attention_kwargs)
        branches: both | time | freq (time/freq = paper Table 4 ablations; the unused input is ignored)"""
        super().__init__()
        args = (DATA_SAMPLE_FREQ, m_blocks, attention, attention_kwargs or {}, dropout, fc_residual)
        self.time = Branch(*args) if branches in ("both", "time") else None
        self.freq = Branch(*args) if branches in ("both", "freq") else None
        with torch.no_grad():
            n_flat = self.branch_outputs(torch.zeros(2, 1, DATA_N_TIME), torch.zeros(2, 1, DATA_N_FREQ)).shape[1]
        self.fc1 = nn.Linear(n_flat, feat_dim)
        self.fc2 = nn.Linear(feat_dim, N_CLASSES)

    def branch_outputs(self, x_time, x_freq):  # flattened outputs of the enabled branches, concatenated
        return torch.cat([branch(x) for branch, x in [(self.time, x_time), (self.freq, x_freq)] if branch is not None], dim=1)

    def features(self, x_time, x_freq):  # -> (B, 300), used by the context model
        return self.fc1(self.branch_outputs(x_time, x_freq))

    def forward(self, x_time, x_freq):
        return self.fc2(self.features(x_time, x_freq))


class ContextModel(nn.Module):
    """Fig. 2: pretrained EpochModel on k consecutive epochs -> concat (300*k) -> FC 5 for the center epoch."""

    def __init__(self, epoch_model, k=15, freeze=True):
        super().__init__()
        self.epoch_model, self.k, self.freeze = epoch_model, k, freeze
        if freeze:
            self.epoch_model.requires_grad_(False)
        self.fc = nn.Linear(epoch_model.fc1.out_features * k, N_CLASSES)

    def train(self, mode=True):  # frozen epoch model stays in eval mode (BN stats, no dropout)
        super().train(mode)
        if self.freeze:
            self.epoch_model.eval()
        return self

    def forward(self, x_time, x_freq):  # x_time: (B, k, 1, 1500), x_freq: (B, k, 1, 750)
        B = x_time.shape[0]
        f = self.epoch_model.features(x_time.flatten(0, 1), x_freq.flatten(0, 1))
        return self.fc(f.view(B, -1))


def build_from_cfg(model_cfg) -> EpochModel:
    """model_cfg: the `model:` section of the YAML -> EpochModel (stage 2 wraps it in ContextModel)."""
    model_cfg = dict(model_cfg)
    model_cfg["attention"] = ATTENTION_REGISTRY[model_cfg["attention"]]
    return EpochModel(**model_cfg)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    import sys

    cfg_path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parents[1] / "configs/satelight.yaml"
    model = build_from_cfg(yaml.safe_load(Path(cfg_path).read_text())["model"])
    print(model.__class__.__name__, f"{count_params(model):,} params")
