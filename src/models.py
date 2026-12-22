# Written by Claude Opus 5.5 (claude-opus-5-5)
# User prompts: "implement the models inside src" (SleepSatelightFTC, Ito & Tanaka, IEEE Access 2025,
# Fig. 1 epoch-wise model + Fig. 2 context model); "create new file with attention ... pass to model the
# attention mechanism I want" (attention classes live in attention.py, model receives the class);
# "create new constants.py with those and make dataset use it and models" (fs/n_time/n_freq/n_classes -> constants.py);
# "should be build_from_cfg(that take model config)" (build_model -> build_from_cfg(model_cfg));
# "let's make them all configurable with defaults current behaviour" "add config in model to use only time only freq and both the default is both" (branches)
# "Go with your recommendation And delete model yes" (pool: flatten (paper) | mean | attn per branch; ContextModel removed,
# Stage 2 lives in src/stage2_frozen.py / src/stage2_finetune.py)
# "yes continue on two to options" (width: base channels, paper 32; block i has width*i channels)
# "let's write model B" -> "okay write it and run expieremnts in queue" (freq_branch: cnn (paper) | bands = BandPower,
# log relative band powers + log total power from the dB PSD -> BN -> Linear -> ReLU, ~130 params instead of ~180k)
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

from src.attention import ATTENTION_REGISTRY, AttnPool
from src.constants import DATA_EPOCH_LEN, DATA_SAMPLE_FREQ, DATA_N_TIME, DATA_N_FREQ, N_CLASSES


def bn(c):
    return nn.BatchNorm1d(c, eps=1e-3, momentum=0.01)


class Block(nn.Module):
    """attention -> BN -> dropout -> concat input -> dense -> BN -> ReLU -> dropout -> avgpool/4"""

    def __init__(self, i, width, attention, attention_kwargs, dropout, fc_residual):
        super().__init__()
        c = width * i
        self.attn = attention(c, **attention_kwargs)
        self.bn1, self.bn2 = bn(c), bn(width * (i + 1))
        self.fc = nn.Linear(2 * c, width * (i + 1))
        self.skip = nn.Linear(2 * c, width * (i + 1)) if fc_residual else None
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

    def __init__(self, fs, width, m_blocks, attention, attention_kwargs, dropout, fc_residual, pool):
        super().__init__()
        k = fs // 2
        # AttnPool only built when used: building it draws random init and would change the paper model's seeds
        self.pool = AttnPool(width * (m_blocks + 1)) if pool == "attn" else {"flatten": nn.Flatten(1), "mean": lambda x: x.mean(2)}[pool]
        self.conv = nn.Conv1d(1, width // 2, k, padding="same")
        self.depthwise = nn.Conv1d(width // 2, width, k, padding="same", groups=width // 2)
        self.bn, self.drop = bn(width), nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[Block(i, width, attention, attention_kwargs, dropout, fc_residual) for i in range(1, m_blocks + 1)])

    def forward(self, x):  # x: (B, 1, L)
        x = F.avg_pool1d(self.drop(F.relu(self.bn(self.depthwise(self.conv(x))))), 4)
        return self.pool(self.blocks(x))


class BandPower(nn.Module):
    """x_freq (B, 1, 750) dB PSD (bin i = i / 30 Hz) -> [log relative power per band, log total power] -> BN -> Linear -> ReLU"""

    def __init__(self, bands, hidden, dropout):
        super().__init__()
        bin_hz = torch.arange(DATA_N_FREQ) / DATA_EPOCH_LEN
        masks = torch.stack([(bin_hz >= low) & (bin_hz < high) for low, high in bands.values()]).float()
        self.register_buffer("masks", masks)           # (n_bands, 750)
        self.register_buffer("total", masks.amax(0))   # union of bands = total-power range
        self.net = nn.Sequential(bn(len(bands) + 1), nn.Linear(len(bands) + 1, hidden), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x):  # x: (B, 1, 750) in dB
        power = 10 ** (x[:, 0] / 10)
        band, total = power @ self.masks.T, power @ self.total[:, None]
        return self.net(torch.cat([torch.log(band / total + 1e-12), torch.log(total + 1e-12)], 1))


class EpochModel(nn.Module):
    """Fig. 1: time branch + frequency branch -> FC 300 -> FC 5 (logits; softmax is in the loss)."""

    def __init__(self, attention, attention_kwargs=None, m_blocks=3, dropout=0.2, fc_residual=False, feat_dim=300, branches="both", pool="flatten", width=32,
                 freq_branch="cnn", bands=None, band_hidden=16):
        """attention: class from ATTENTION_REGISTRY, built as attention(channels, **attention_kwargs)
        branches: both | time | freq (time/freq = paper Table 4 ablations; the unused input is ignored)
        pool: flatten (paper, -> fc1 holds 57% of params) | mean | attn, applied to each branch output (B, C, L) -> (B, C)
        width: base channels (paper 32); block i has width*i channels, so attention + dense params scale ~ width^2
        freq_branch: cnn (paper, same Branch as time) | bands (BandPower over `bands` {name: [low, high] Hz}, -> band_hidden)
                     bands needs the raw dB spectrum (data.z_score false)"""
        super().__init__()
        args = (DATA_SAMPLE_FREQ, width, m_blocks, attention, attention_kwargs or {}, dropout, fc_residual, pool)
        self.time = Branch(*args) if branches in ("both", "time") else None
        freq = BandPower(bands, band_hidden, dropout) if freq_branch == "bands" else Branch(*args)
        self.freq = freq if branches in ("both", "freq") else None
        with torch.no_grad():
            n_flat = self.branch_outputs(torch.zeros(2, 1, DATA_N_TIME), torch.zeros(2, 1, DATA_N_FREQ)).shape[1]
        self.fc1 = nn.Linear(n_flat, feat_dim)
        self.fc2 = nn.Linear(feat_dim, N_CLASSES)

    def branch_outputs(self, x_time, x_freq):  # flattened outputs of the enabled branches, concatenated
        return torch.cat([branch(x) for branch, x in [(self.time, x_time), (self.freq, x_freq)] if branch is not None], dim=1)

    def features(self, x_time, x_freq):  # -> (B, feat_dim), used by Stage 2
        return self.fc1(self.branch_outputs(x_time, x_freq))

    def forward(self, x_time, x_freq):
        return self.fc2(self.features(x_time, x_freq))


def build_from_cfg(model_cfg) -> EpochModel:
    """model_cfg: the `model:` section of the YAML -> EpochModel."""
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

