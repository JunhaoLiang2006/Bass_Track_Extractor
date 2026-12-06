"""Band-limited spectrogram-mask U-Net. With LEGACY settings it is exactly v1's network,
so v1 checkpoints load without conversion."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audio import BINS, HOP, LENGTH, N_FFT, RATE

# v1 (progress report): all 1025 bins, widths 16-32-64-128, bottleneck 256, 1,940,817 parameters.
LEGACY = dict(base=16, depth=4, cap=None, band_bins=None, normalize=True)
# Final model (default): 0-2 kHz (256 bins), five levels 32-64-128-256-256, bottleneck 256.
DEFAULT = dict(base=32, depth=5, cap=256, band_bins=256, normalize=True)


def band_bins(hz):
    """Number of lowest STFT bins kept for an upper frequency in Hz (0 or None: all bins)."""
    return None if not hz else min(BINS, math.ceil(hz * N_FFT / RATE))


def context_matrix(first_bin, hz, bands):
    """(bands, bins) matrix averaging the magnitudes of bins first_bin..hz into log-spaced bands."""
    top = band_bins(hz)
    freqs = np.arange(first_bin, top) * RATE / N_FFT
    edges = np.geomspace(max(freqs[0], 1.0), hz, bands + 1)
    index = np.clip(np.searchsorted(edges, freqs, side="right") - 1, 0, bands - 1)
    matrix = np.zeros((bands, len(freqs)), np.float32)
    matrix[index, np.arange(len(freqs))] = 1
    if (matrix.sum(1) == 0).any():
        raise ValueError(f"{bands} context bands are too many for {first_bin}..{top} bins")
    return torch.from_numpy(matrix / matrix.sum(1, keepdims=True))


def conv_block(cin, cout, normalize):
    # Same layer order as v1 so parameter names match.
    layers = []
    for width in (cin, cout):
        layers.append(nn.Conv2d(width, cout, 3, padding=1))
        if normalize:
            layers.append(nn.GroupNorm(4, cout, affine=False))
        layers.append(nn.LeakyReLU(0.1))
    return nn.Sequential(*layers)


class BandUNet(nn.Module):
    """Predicts a [0, 1] mask for the lowest `band_bins` bins of the mixture magnitude; bins above
    the band get mask 0. Widths double per level from `base`, capped at `cap`.

    context_bands > 0 (an experiment, not used by the final model) also shows the network the
    band_bins..context_hz range, averaged into that many log-spaced bands and stacked above the band as
    extra frequency rows: kick clicks, picking and distortion above 2 kHz help tell which low-frequency
    energy is not bass. The mask still covers only the band."""

    def __init__(self, base=32, depth=5, cap=256, band_bins=256, normalize=True, context_bands=0, context_hz=8000):
        super().__init__()
        self.config = dict(base=base, depth=depth, cap=cap, band_bins=band_bins, normalize=normalize)
        if context_bands:     # only stored when used, so earlier checkpoints keep matching configs
            if not band_bins:
                raise ValueError("context bands need a band limit")
            self.config.update(context_bands=context_bands, context_hz=context_hz)
            self.register_buffer("context", context_matrix(band_bins, context_hz, context_bands), persistent=False)
        else:
            self.context = None
        limit = cap or math.inf
        widths = [int(min(base * 2 ** i, limit)) for i in range(depth)]
        bottom = int(min(2 * widths[-1], limit))
        self.band_bins, self.multiple = band_bins, 2 ** depth
        self.enc = nn.ModuleList(conv_block(a, b, normalize) for a, b in zip([1, *widths], widths))
        self.bottom = conv_block(widths[-1], bottom, normalize)
        below = [*widths[1:], bottom]          # channels arriving from the level below
        self.up = nn.ModuleList(nn.ConvTranspose2d(below[i], widths[i], 2, stride=2) for i in reversed(range(depth)))
        self.dec = nn.ModuleList(conv_block(2 * w, w, normalize) for w in reversed(widths))
        self.head = nn.Conv2d(widths[0], 1, 1)
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)

    def spectrum(self, wave):
        return torch.stft(wave.float(), N_FFT, HOP, window=self.window, return_complex=True)

    def invert(self, spectrum, length=LENGTH):
        return torch.istft(spectrum, N_FFT, HOP, window=self.window, length=length)

    def forward(self, magnitude):
        """magnitude: (batch, 1025, frames) mixture |X|. Returns a mask of the same shape."""
        freq, time = magnitude.shape[-2:]
        band = min(self.band_bins or freq, freq)
        rows = magnitude[:, :band]
        if self.context is not None:
            above = magnitude[:, band:band + self.context.shape[1]].float()
            rows = torch.cat([rows, torch.einsum("kf,bft->bkt", self.context, above).to(rows.dtype)], 1)
        z = rows.log1p().unsqueeze(1)
        z = F.pad(z, (0, -time % self.multiple, 0, -rows.shape[1] % self.multiple))
        skips = []
        for layer in self.enc:
            z = layer(z)
            skips.append(z)
            z = F.max_pool2d(z, 2)
        z = self.bottom(z)
        for up, layer, skip in zip(self.up, self.dec, reversed(skips)):
            z = layer(torch.cat([up(z), skip], dim=1))
        mask = self.head(z)[:, 0, :band, :time].float().sigmoid()
        return F.pad(mask, (0, 0, 0, freq - band)) if band < freq else mask


def frame_gate(mask, magnitude, threshold_db, block, fade):
    """1 where the masked energy, averaged over `block` frames, is within threshold_db of the mixture's,
    else 0; then smoothed over `fade` frames so the gate opens and closes without clicks."""
    pool = lambda e, k: F.avg_pool1d(e[:, None], k, 1, k // 2, count_include_pad=False)[:, 0]
    estimate = (mask * magnitude).square().sum(1)
    mixture = magnitude.square().sum(1)
    keep = (pool(estimate, block) >= pool(mixture, block) * 10 ** (threshold_db / 10)).float()
    return pool(keep, fade)[:, None]


class Separator(nn.Module):
    """What extraction and evaluation run: the mean mask of one or more models (an ensemble), optionally
    followed by a leakage gate that silences ~0.5 s stretches where the predicted bass is more than
    gate_db below the mixture. Has the same spectrum/invert/forward interface as BandUNet."""

    def __init__(self, models, gate_db=None, gate_seconds=0.5, fade_seconds=0.125):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.gate_db = gate_db
        self.block = 2 * round(gate_seconds * RATE / HOP / 2) + 1
        self.fade = 2 * round(fade_seconds * RATE / HOP / 2) + 1
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)

    spectrum = BandUNet.spectrum
    invert = BandUNet.invert

    def forward(self, magnitude):
        mask = self.models[0](magnitude)
        for model in self.models[1:]:
            mask = mask + model(magnitude)
        mask = mask / len(self.models)
        if self.gate_db is None:
            return mask
        return mask * frame_gate(mask, magnitude, self.gate_db, self.block, self.fade)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def load_model(path, device="cpu"):
    """Load a checkpoint of this code or of v1. Returns (model in eval mode, checkpoint dict)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = state.get("config") or dict(LEGACY, normalize=state.get("normalize", False))
    model = BandUNet(**config)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


def load_separator(paths, device="cpu", gate_db=None):
    """Ensemble of the checkpoints in `paths` (one path: that model alone), optionally gated."""
    models = [load_model(path, device)[0] for path in paths]
    return Separator(models, gate_db).to(device).eval()
