"""Audio constants and file decoding shared by every script."""
import math
import subprocess

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 16000                # model sample rate (Hz)
LENGTH = 4 * RATE           # one training / validation clip: 4 s
N_FFT, HOP = 2048, 256      # STFT used by models, metrics and baselines
BINS = N_FFT // 2 + 1       # 1025 frequency bins, 7.8125 Hz apart
STEMS = ("mixture", "bass", "drums", "vocals", "other")   # row order of the stem cache
SILENT = 1e-6               # bass mean square below this: clip has no bass, SI-SDR undefined
MIN_BASS_DB = -30.0         # bass this far below the mixture (energy, dB) is inaudible: not scored, not
                            # trained on with the SI-SDR term (earlier experiments used SILENT only)


def resample(wave, rate, target):
    """Polyphase resampling along the last axis; returns float32."""
    if rate == target:
        return wave.astype("float32", copy=False)
    g = math.gcd(rate, target)
    return resample_poly(wave, target // g, rate // g, axis=-1).astype("float32", copy=False)


def _ffmpeg(path, rate, channels):
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-vn",
                             "-ac", str(channels), "-ar", str(rate), "-f", "f32le", "pipe:1"],
                            capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace"))
    return np.frombuffer(result.stdout, dtype="<f4").reshape(-1, channels).T


def read_audio(path, rate=RATE, mono=True):
    """Decode WAV/FLAC (libsndfile) or anything ffmpeg reads (MP3, M4A, ...).

    Returns (wave, rate): wave is (samples,) when mono, else (channels, samples).
    rate=None keeps the file's own rate (44.1 kHz for files decoded through ffmpeg).
    Mono is the channel average, identical to v1's cache, so v1 scores reproduce exactly.
    """
    try:
        data, native = sf.read(path, always_2d=True, dtype="float32")
        data = data.T
    except sf.LibsndfileError:
        native = rate or 44100
        data = _ffmpeg(path, native, 1 if mono else 2)
    if not data.shape[-1] or not np.isfinite(data).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    if mono:
        data = data.mean(axis=0)
    target = rate or native
    return resample(data, native, target), target
