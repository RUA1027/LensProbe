"""Field-conditioned restoration network -- the utility check, not the product.

The estimator's output is only worth calling a *measurement* if it carries real
physical information.  The cleanest way to test that is to hand it to a
downstream consumer and see whether it helps.  So we train the same small
restoration network three times:

* ``condition = none``    -- image only; the floor.
* ``condition = pred``    -- conditioned on a table estimated from that very
                             image by a frozen estimator (strictly blind).
* ``condition = oracle``  -- conditioned on the ground-truth table; the ceiling.

If ``pred`` recovers a large share of ``oracle - none``, the estimate carries
usable physics.  If it lands on ``none``, it does not, whatever its MAE says.

The architecture is a deliberately small NAFNet-style UNet: the experiment is
about the conditioning signal, so the backbone is kept cheap and identical
across the three arms.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    """NAFNet block with optional per-pixel FiLM from the aberration map.

    The conditioning is spatial, not global: the whole point is that the lens is
    sharp in the middle and soft in the corner, so the modulation has to vary
    with field the same way the degradation does.
    """

    def __init__(self, channels: int, cond_channels: int = 0, expand: int = 2) -> None:
        super().__init__()
        hidden = channels * expand
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, hidden, 1)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.gate = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(hidden // 2, hidden // 2, 1)
        )
        self.conv2 = nn.Conv2d(hidden // 2, channels, 1)

        self.norm2 = LayerNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, hidden, 1)
        self.conv4 = nn.Conv2d(hidden // 2, channels, 1)

        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

        self.film = (
            nn.Conv2d(cond_channels, channels * 2, 1) if cond_channels > 0 else None
        )
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.gate(self.dwconv(self.conv1(self.norm1(x))))
        y = self.conv2(h * self.sca(h))  # squeeze-and-excite on the gated branch
        x = x + y * self.beta
        if self.film is not None and cond is not None:
            scale, shift = self.film(cond).chunk(2, dim=1)
            x = x * (1.0 + scale) + shift
        y = self.conv4(self.gate(self.conv3(self.norm2(x))))
        return x + y * self.gamma


class CondNAFNet(nn.Module):
    """Small conditioned UNet restorer."""

    def __init__(
        self,
        in_channels: int = 3,
        width: int = 32,
        enc_blocks: Sequence[int] = (2, 2, 4),
        middle_blocks: int = 6,
        dec_blocks: Sequence[int] = (2, 2, 2),
        cond_in: int = 0,
        cond_channels: int = 8,
    ) -> None:
        super().__init__()
        self.cond_in = int(cond_in)
        self.cond_channels = int(cond_channels) if cond_in > 0 else 0
        if self.cond_channels > 0:
            # Compress the 67-dim descriptor to a handful of channels once, then
            # reuse it at every scale.  Being 1x1 only, this can equivalently be
            # applied in *table* space (64 x 48) before the pixel expansion,
            # which is what `compress_table` is for -- same result, ~8x less
            # memory and no per-crop 67-channel map.
            self.cond_stem = nn.Sequential(
                nn.Conv2d(self.cond_in, 32, 1), nn.GELU(), nn.Conv2d(32, self.cond_channels, 1)
            )

        self.intro = nn.Conv2d(in_channels, width, 3, padding=1)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        chan = width
        for n in enc_blocks:
            self.encoders.append(
                nn.ModuleList(NAFBlock(chan, self.cond_channels) for _ in range(n))
            )
            self.downs.append(nn.Conv2d(chan, chan * 2, 2, stride=2))
            chan *= 2
        self.middle = nn.ModuleList(
            NAFBlock(chan, self.cond_channels) for _ in range(middle_blocks)
        )
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for n in dec_blocks:
            self.ups.append(
                nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2))
            )
            chan //= 2
            self.decoders.append(
                nn.ModuleList(NAFBlock(chan, self.cond_channels) for _ in range(n))
            )
        self.ending = nn.Conv2d(chan, in_channels, 3, padding=1)
        # Zero-init the output conv so the network starts as the exact identity.
        # The three conditioning arms then depart from the same point, and the
        # gap between them measures the conditioning rather than initialisation
        # luck -- which matters because that gap is the whole experiment.
        nn.init.zeros_(self.ending.weight)
        nn.init.zeros_(self.ending.bias)
        self.padder = 2 ** len(enc_blocks)

    def compress_table(self, table_std: torch.Tensor) -> torch.Tensor:
        """``[B, F, A, C]`` standardised tables -> ``[B, cond_channels, F, A]``."""
        if self.cond_channels == 0:
            raise RuntimeError("this restorer was built without conditioning")
        return self.cond_stem(table_std.permute(0, 3, 1, 2))

    def forward(
        self, x: torch.Tensor, cond: Optional[torch.Tensor] = None, cond_is_compressed: bool = False
    ) -> torch.Tensor:
        _, _, h, w = x.shape
        pad_h = (self.padder - h % self.padder) % self.padder
        pad_w = (self.padder - w % self.padder) % self.padder
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
            if cond is not None:
                cond = F.pad(cond, (0, pad_w, 0, pad_h), mode="replicate")

        if self.cond_channels > 0 and cond is not None:
            c = cond if cond_is_compressed else self.cond_stem(cond)
        else:
            c = None
        inp = x
        feat = self.intro(x)
        skips = []
        for blocks, down in zip(self.encoders, self.downs):
            for block in blocks:
                feat = block(feat, c)
            skips.append(feat)
            feat = down(feat)
            if c is not None:
                c = F.avg_pool2d(c, 2)
        for block in self.middle:
            feat = block(feat, c)
        for blocks, up, skip in zip(self.decoders, self.ups, reversed(skips)):
            feat = up(feat)
            if c is not None:
                c = F.interpolate(c, size=feat.shape[-2:], mode="nearest")
            feat = feat + skip
            for block in blocks:
                feat = block(feat, c)
        out = self.ending(feat) + inp
        return out[:, :, :h, :w]


def build_restorer(cfg: Config) -> CondNAFNet:
    cond_in = 0 if cfg.restore.condition == "none" else int(cfg.data.n_feat_out)
    return CondNAFNet(
        in_channels=3,
        width=int(cfg.restore.width),
        enc_blocks=tuple(cfg.restore.enc_blocks),
        middle_blocks=int(cfg.restore.middle_blocks),
        dec_blocks=tuple(cfg.restore.dec_blocks),
        cond_in=cond_in,
        cond_channels=int(cfg.restore.cond_channels),
    )


__all__ = ["CondNAFNet", "NAFBlock", "LayerNorm2d", "build_restorer"]
