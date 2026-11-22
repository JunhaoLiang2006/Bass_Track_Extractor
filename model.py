import torch
from torch import nn
from torch.nn import functional as F

RATE = 16000
LENGTH = 4 * RATE


def conv_block(cin, cout, normalize):
    layers = []
    for width in (cin, cout):
        layers.append(nn.Conv2d(width, cout, 3, padding=1))
        if normalize:
            layers.append(nn.GroupNorm(4, cout, affine=False))
        layers.append(nn.LeakyReLU(0.1))
    return nn.Sequential(*layers)


class Separator(nn.Module):
    def __init__(self, normalize=True):
        super().__init__()
        widths = [16, 32, 64, 128]
        self.enc = nn.ModuleList(conv_block(a, b, normalize) for a, b in zip([1, *widths], widths))
        self.bottom = conv_block(128, 256, normalize)
        self.up = nn.ModuleList(nn.ConvTranspose2d(2*w, w, 2, stride=2) for w in reversed(widths))
        self.dec = nn.ModuleList(conv_block(2*w, w, normalize) for w in reversed(widths))
        self.head = nn.Conv2d(16, 1, 1)
        self.register_buffer("window", torch.hann_window(2048), persistent=False)

    def spectrum(self, wave):
        return torch.stft(wave.float(), 2048, 256, window=self.window, return_complex=True)

    def forward(self, magnitude):
        freq, time = magnitude.shape[-2:]
        z = F.pad(magnitude.log1p().unsqueeze(1), (0, -time % 16, 0, -freq % 16))
        skips = []
        for layer in self.enc:
            z = layer(z)
            skips.append(z)
            z = F.max_pool2d(z, 2)
        z = self.bottom(z)
        for up, layer, skip in zip(self.up, self.dec, reversed(skips)):
            z = layer(torch.cat([up(z), skip], dim=1))
        return self.head(z)[:, 0, :freq, :time].float().sigmoid()

    def invert(self, spectrum, length=LENGTH):
        return torch.istft(spectrum, 2048, 256, window=self.window, length=length)
