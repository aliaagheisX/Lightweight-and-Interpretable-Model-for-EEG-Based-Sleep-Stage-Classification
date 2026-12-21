# Written by Claude Opus 5.5 (claude-opus-5-5). User prompt: "Can we do other expirements releates to XAI explainability"
# -> "Yes lets write code install libs and queue expirements" (band removal, attention faithfulness, sanity check)
#
# Attributions of a Stage-1 EpochModel for both inputs, reduced to segments (time 0.5 s, frequency 0.5 Hz):
#   attention  : block-1 attention each position receives (mean over queries), upsampled to the input length
#   ig         : Integrated Gradients (captum) w.r.t. the predicted class, baseline = flat epoch (its own mean)
#   occlusion  : drop in predicted-class logit when a segment is replaced by the epoch mean (captum)
#   random     : uniform noise (reference)
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, Occlusion


class Explainer:
    def __init__(self, model, segment_time=25, segment_freq=15, ig_steps=32):
        self.model, self.segments, self.ig_steps = model.eval(), (segment_time, segment_freq), ig_steps

    def attention(self, x_time, x_freq, target):
        received = {}
        hooks = [getattr(self.model, branch).blocks[0].attn.register_forward_hook(
            lambda module, inp, out, b=branch: received.__setitem__(b, module.mha(inp[0], inp[0], inp[0], need_weights=True)[1].mean(1)))
            for branch in ("time", "freq")]
        with torch.no_grad():
            self.model(x_time, x_freq)
        for hook in hooks:
            hook.remove()
        return tuple(F.interpolate(received[b][:, None], size=x.shape[-1], mode="nearest")
                     for b, x in (("time", x_time), ("freq", x_freq)))

    def ig(self, x_time, x_freq, target):
        baselines = tuple(x.mean(-1, keepdim=True).expand_as(x) for x in (x_time, x_freq))
        return IntegratedGradients(self.model).attribute((x_time, x_freq), baselines, target=target, n_steps=self.ig_steps,
                                                         internal_batch_size=len(x_time) * 4)

    def occlusion(self, x_time, x_freq, target):
        baselines = tuple(x.mean(-1, keepdim=True).expand_as(x) for x in (x_time, x_freq))
        windows = tuple((1, s) for s in self.segments)
        return Occlusion(self.model).attribute((x_time, x_freq), windows, strides=windows, baselines=baselines, target=target)

    def random(self, x_time, x_freq, target):
        return torch.rand_like(x_time), torch.rand_like(x_freq)

    def explain(self, method, x_time, x_freq, target):
        """-> (time (B, 1500 // segment_time), freq (B, 750 // segment_freq)) segment importance (|attribution| summed)"""
        attributions = getattr(self, method)(x_time, x_freq, target)
        return tuple(a.detach().abs().flatten(1)[:, :a.shape[-1] // s * s].unflatten(1, (-1, s)).sum(-1)
                     for a, s in zip(attributions, self.segments))

    @torch.no_grad()
    def delete(self, x_time, x_freq, target, importance, which, fraction):
        """p(target) after replacing the top `fraction` most important segments of input `which` (0 time, 1 freq) by the epoch mean"""
        inputs = [x_time, x_freq]
        x, size = inputs[which], self.segments[which]
        n_segments = importance.shape[1]
        top = importance.argsort(1, descending=True)[:, :round(fraction * n_segments)]
        mask = torch.zeros_like(importance, dtype=torch.bool).scatter_(1, top, True)
        mask = mask.repeat_interleave(size, 1)[:, None]
        mask = F.pad(mask, (0, x.shape[-1] - mask.shape[-1]))  # positions past the last full segment are kept
        inputs[which] = torch.where(mask, x.mean(-1, keepdim=True), x)
        return torch.softmax(self.model(*inputs), 1).gather(1, target[:, None]).squeeze(1)

    @staticmethod
    def rank_correlation(a, b):
        """Spearman correlation per row of two (B, n) importance tensors -> (B,)"""
        ranks = [x.argsort(1).argsort(1).float() for x in (a, b)]
        ranks = [r - r.mean(1, keepdim=True) for r in ranks]
        return (ranks[0] * ranks[1]).sum(1) / (ranks[0].norm(dim=1) * ranks[1].norm(dim=1) + 1e-8)
