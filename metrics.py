"""Metrics and estimators shared by training, evaluation and baselines.

An estimator maps (stft, mixture wave x, mixture spectrum X, bass magnitude |S|) to
(estimated bass wave, estimated bass magnitude); the magnitude feeds the spectrogram L1.
"""
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from torch.utils.data import DataLoader

from audio import HOP, LENGTH, MIN_BASS_DB, N_FFT, RATE, SILENT


class STFT:
    def __init__(self, device):
        self.window = torch.hann_window(N_FFT, device=device)

    def __call__(self, wave):
        return torch.stft(wave.float(), N_FFT, HOP, window=self.window, return_complex=True)

    def inverse(self, spectrum, length=LENGTH):
        return torch.istft(spectrum, N_FFT, HOP, window=self.window, length=length)


def si_sdr(estimate, target):
    """Per-clip differentiable SI-SDR in dB [Le Roux et al. 2019]."""
    y = estimate - estimate.mean(-1, keepdim=True)
    s = target - target.mean(-1, keepdim=True)
    projection = s * ((s * y).sum(-1, keepdim=True) / s.square().sum(-1, keepdim=True).clamp_min(1e-12))
    return 10 * torch.log10((projection.square().sum(-1) + 1e-12) / ((y - projection).square().sum(-1) + 1e-12))


def score(estimate, target):
    """SI-SDR for evaluation; an exactly silent estimate counts as a -80 dB failure (as in v1)."""
    y = estimate - estimate.mean(-1, keepdim=True)
    return torch.where(y.square().sum(-1) <= 1e-12, -80., si_sdr(estimate, target))


def bass_present(target, mixture, min_db=MIN_BASS_DB):
    """Clips with audible bass: mean square above SILENT and no more than `min_db` below the mixture.
    Clips with bass 30-40 dB under the mixture cannot be separated even by the ideal mask, so they are
    neither scored nor fitted by the SI-SDR loss term (min_db=-inf scores every clip with bass)."""
    power = target.square().mean(-1)
    return (power >= SILENT) & (power >= mixture.square().mean(-1) * 10 ** (min_db / 10))


def spectral_l1(mask, spectrum, bass, target="magnitude", power=1.0):
    """Training L1 between the masked mixture and the bass, both complex STFTs.

    magnitude: |mask |X| - |S||, which assumes the bass has the mixture phase (used by the final model).
    complex:   |mask X - S|, phase-sensitive: where other sources overlap the bass, the best mask is
               |S|/|X| cos(phase difference), whose ideal score is 10.1 dB instead of 7.6 dB.
    power < 1 compresses magnitudes first (|.|^0.3 is common), so quiet high harmonics weigh more than in
    the linear L1, which is dominated by the loud fundamental.
    """
    x = spectrum.abs()
    y, s = mask * x, bass.abs()
    if power != 1:
        y, s = y.clamp_min(1e-6).pow(power), s.clamp_min(1e-6).pow(power)
    if target == "magnitude":
        return (y - s).abs().mean()
    if power == 1:
        return (mask * spectrum - bass).abs().mean()
    return (y * spectrum / x.clamp_min(1e-12) - s * bass / bass.abs().clamp_min(1e-12)).abs().mean()


def wave_loss(stft, spectrum, mask, target, mixture, min_db=MIN_BASS_DB):
    """-SI-SDR of the reconstructed waveform, averaged over clips with audible bass."""
    active = bass_present(target, mixture, min_db)
    if not active.any():
        return target.new_zeros(())
    estimate = stft.inverse(mask[active] * spectrum[active], length=target.shape[-1])
    return -si_sdr(estimate, target[active]).mean()


# ---------------------------------------------------------------- estimators

def unet_estimator(model):
    def run(stft, x, X, S):
        mask = model(X.abs()).float()
        return stft.inverse(mask * X), mask * X.abs()
    return run


def mixture_estimator(stft, x, X, S):
    return x, X.abs()


def lowpass_estimator(hz):
    """Low-pass baseline: 4th-order Butterworth, zero phase (forward and backward)."""
    sos = butter(4, hz, fs=RATE, output="sos")

    def run(stft, x, X, S):
        wave = sosfiltfilt(sos, x.cpu().numpy(), axis=-1, padlen=15).astype("float32")
        wave = torch.from_numpy(wave).to(x.device)
        return wave, stft(wave).abs()
    return run


def oracle_estimator(band=None):
    """Ideal amplitude mask min(|S|/|X|, 1) with the mixture phase: the ceiling of this method."""
    def run(stft, x, X, S):
        mask = (S / X.abs().clamp_min(1e-12)).clamp(max=1)
        if band:
            mask[:, band:] = 0
        return stft.inverse(mask * X), mask * X.abs()
    return run


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate(estimators, dataset, device, batch=16, min_db=MIN_BASS_DB):
    """Score every estimator on identical clips of a FixedClips dataset. Returns {name: summary}.
    SI-SDR uses clips with audible bass (`bass_present`); leakage uses clips with no bass at all."""
    stft = STFT(device)
    columns = {name: [] for name in estimators}
    songs = np.array([song for song, _ in dataset.items])
    shared = []
    for clip in DataLoader(dataset, batch_size=batch):
        clip = clip.to(device)
        x, s = clip[:, 0], clip[:, 1]
        X, S = stft(x), stft(s).abs()
        energy = x.square().sum(-1)
        shared.append(torch.stack([s.square().mean(-1), x.square().mean(-1), score(x, s)], 1).cpu())
        for name, estimator in estimators.items():
            wave, magnitude = estimator(stft, x, X, S)
            leak = 10 * torch.log10((wave.square().sum(-1) + 1e-10) / (energy + 1e-10))
            columns[name].append(torch.stack([(magnitude - S).abs().mean((1, 2)), score(wave, s), leak], 1).cpu())
    power, mix_power, mix_db = torch.cat(shared).double().numpy().T
    active = (power >= SILENT) & (power >= mix_power * 10 ** (min_db / 10))
    quiet = power < SILENT
    return {name: summarize(*torch.cat(rows).double().numpy().T, songs, active, quiet, mix_db, dataset.names)
            for name, rows in columns.items()}


def summarize(l1, db, leak, songs, active, quiet, mix_db, names):
    per_song = []
    for index in dict.fromkeys(songs.tolist()):
        chosen = songs == index
        hits = chosen & active
        per_song.append(dict(song=names[index], clips=int(chosen.sum()), active_clips=int(hits.sum()),
                             si_sdr=float(db[hits].mean()) if hits.any() else None, l1=float(l1[chosen].mean())))
    song_means = [row["si_sdr"] for row in per_song if row["si_sdr"] is not None]
    a = active
    return dict(
        clips=int(len(l1)), active_clips=int(a.sum()), silent_clips=int(quiet.sum()),
        faint_clips=int((~a & ~quiet).sum()),                 # bass present but too quiet to score
        l1=float(l1.mean()),                                  # v1 "validation_loss"
        si_sdr=float(np.mean(song_means)),                    # v1 "validation_si_sdr": mean of per-song means
        si_sdr_song_median=float(np.median(song_means)),
        si_sdr_clip_mean=float(db[a].mean()), si_sdr_clip_median=float(np.median(db[a])),
        beat_mix=float((db[a] > mix_db[a]).mean()),           # share of bass clips better than the raw mixture
        leakage_db=float(leak[quiet].mean()) if quiet.any() else float("nan"),  # output/mixture energy, no-bass clips
        songs=per_song)
