"""MUSDB18-HQ split, full-stem cache and clip datasets.

MUSDB18-HQ: Z. Rafii, A. Liutkus, F.-R. Stoter, S. I. Mimilakis and R. Bittner, "MUSDB18-HQ - an
uncompressed version of MUSDB18", Aug. 2019, doi:10.5281/zenodo.3338373 (academic use only).
"""
import hashlib
import json
import math
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly, sosfilt
from torch.utils.data import Dataset

from audio import LENGTH, RATE, STEMS, read_audio

CACHE_VERSION = "stems5-v1"            # mono cache (5, samples); bump when the cached content changes
STEREO_VERSION = "stems5-stereo-v1"    # stereo cache (5, 2, samples), used only for training augmentation


# ---------------------------------------------------------------- song lists

def split_songs(root, seed=42, valid_fraction=0.15, folds=0, fold=0):
    """v1's split: sorted train/ folders, shuffled with `seed`, first 15% (15 songs) for validation.

    With folds=K, the same shuffled order is cut into K contiguous folds (20 songs each for K=5) and
    fold `fold` is validation. Fold 0 contains v1's 15 validation songs plus the next 5.
    """
    songs = sorted(p for p in (Path(root) / "train").iterdir() if p.is_dir())
    if len(songs) < 2:
        raise ValueError("Provide at least two songs to keep validation independent")
    random.Random(seed).shuffle(songs)
    if folds:
        if not 0 <= fold < folds <= len(songs):
            raise ValueError(f"Need 0 <= fold < folds <= {len(songs)}")
        bounds = [round(i * len(songs) / folds) for i in range(folds + 1)]
        valid = songs[bounds[fold]:bounds[fold + 1]]
        return {"valid": valid, "train": [s for s in songs if s not in valid]}
    count = max(1, round(valid_fraction * len(songs)))
    return {"valid": songs[:count], "train": songs[count:]}


def test_songs(root):
    return sorted(p for p in (Path(root) / "test").iterdir() if p.is_dir())


# ---------------------------------------------------------------- stem cache

def _cache_key(folder):
    # Invalidate the cached song if any source file changes.
    files = [folder / f"{s}.wav" for s in STEMS]
    stamp = [(str(p.resolve()), p.stat().st_mtime_ns, p.stat().st_size) for p in files]
    return hashlib.sha256(str(stamp).encode()).hexdigest()[:20]


def _two_channels(wave):
    return np.repeat(wave, 2, axis=0) if wave.shape[0] == 1 else wave[:2]


def _build_one(folder, target, stereo=False):
    files = [folder / f"{s}.wav" for s in STEMS]
    info = [sf.info(p) for p in files]
    if len({(i.frames, i.samplerate) for i in info}) != 1:
        raise ValueError("stems differ in length or sample rate")
    if stereo:
        array = np.stack([_two_channels(read_audio(p, mono=False)[0]) for p in files])
    else:
        array = np.stack([read_audio(p)[0] for p in files])
    if array.shape[-1] < LENGTH:
        raise ValueError("shorter than one 4 s clip")
    # How far the mixture is from the sum of its stems (MUSDB mixtures should be ~0).
    residual = np.sqrt(np.mean((array[0] - array[1:].sum(0)) ** 2)) / max(np.sqrt(np.mean(array[0] ** 2)), 1e-12)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as tmp:
        np.save(tmp, array)
    Path(tmp.name).replace(target)
    return dict(seconds=array.shape[-1] / RATE, mix_residual=float(residual))


def prepare(songs, cache, workers=8, stereo=False):
    """Validate song folders and cache [mixture, bass, drums, vocals, other] at 16 kHz float32:
    mono (5, samples) by default, or stereo (5, 2, samples) for channel-balance augmentation.

    Returns ({song name: cache path}, {excluded song: reason}). Existing files are never modified.
    """
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8")) if manifest_path.exists() else {}
    version = STEREO_VERSION if stereo else CACHE_VERSION
    paths, excluded, todo = {}, {}, {}
    for folder in songs:
        try:
            target = cache / f"{folder.name}-{_cache_key(folder)}-16k-{version}.npy"
        except OSError as exc:
            excluded[folder.name] = str(exc)
            continue
        paths[folder.name] = target
        if not target.exists():
            todo[folder.name] = (folder, target, stereo)
    if todo:
        print(f"Caching {len(todo)} {'stereo' if stereo else 'mono'} songs into {cache} ...", flush=True)
        with ProcessPoolExecutor(min(workers, len(todo))) as pool:
            futures = {name: pool.submit(_build_one, *job) for name, job in todo.items()}
            for name, future in futures.items():
                try:
                    manifest[f"{name} [stereo]" if stereo else name] = future.result()
                except (ValueError, OSError, RuntimeError) as exc:
                    excluded[name] = str(exc)
                    paths.pop(name)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return paths, excluded


class SongArrays:
    """Lazily memory-maps cached songs; pickles without the maps so DataLoader workers reopen them."""

    def __init__(self, paths):
        self.paths = list(paths)
        self._maps = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if index not in self._maps:
            self._maps[index] = np.load(self.paths[index], mmap_mode="r")
        return self._maps[index]

    def __getstate__(self):
        return {"paths": self.paths, "_maps": {}}


def peak_normalize(clip):
    """Scale all rows so the mixture (row 0) peaks at most at 0.99, as in v1."""
    return clip * (0.99 / max(0.99, float(np.abs(clip[0]).max())))


# ---------------------------------------------------------------- clip lists

def tiled_items(songs):
    """Every non-overlapping 4 s clip of every song (v1's validation protocol)."""
    return [(i, start) for i in range(len(songs)) for start in range(0, songs[i].shape[1] - LENGTH + 1, LENGTH)]


def random_items(songs, count, seed):
    rng = random.Random(seed)
    items = []
    for _ in range(count):
        i = rng.randrange(len(songs))
        items.append((i, rng.randint(0, songs[i].shape[1] - LENGTH)))
    return items


# ---------------------------------------------------------------- datasets

class FixedClips(Dataset):
    """Deterministic [mixture, bass] clips; `items` are (song index, start sample)."""

    def __init__(self, songs, items, names):
        self.songs, self.items, self.names = songs, list(items), list(names)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        song, start = self.items[index]
        clip = np.array(self.songs[song][:2, start:start + LENGTH], dtype=np.float32)
        return torch.from_numpy(peak_normalize(clip))


def shelf(kind, hz, gain_db, rate=RATE):
    """RBJ-cookbook shelving biquad (slope 1) as one second-order section."""
    a = 10 ** (gain_db / 40)
    w = 2 * math.pi * hz / rate
    cos, alpha = math.cos(w), math.sin(w) / 2 * math.sqrt(2)
    k = 2 * math.sqrt(a) * alpha
    s = 1 if kind == "low" else -1      # the high shelf is the low shelf with cos terms negated
    b = [a * ((a + 1) - s * (a - 1) * cos + k), s * 2 * a * ((a - 1) - s * (a + 1) * cos),
         a * ((a + 1) - s * (a - 1) * cos - k)]
    den = [(a + 1) + s * (a - 1) * cos + k, -s * 2 * ((a - 1) + s * (a + 1) * cos),
           (a + 1) + s * (a - 1) * cos - k]
    return np.array([*(x / den[0] for x in b), 1.0, den[1] / den[0], den[2] / den[0]])


class TrainClips(Dataset):
    """Random 4 s training clips with augmentation. Remixing and bass gain are on by default; the rest are off.

    remix_prob: the clip is rebuilt from bass, drums, vocals and other taken from independent random
        songs and positions, each scaled by U(1 - stem_gain, 1 + stem_gain) and, with `flip`, a random sign.
    Otherwise the real mixture is used, and with bass_gain_prob the bass is rescaled inside it:
        input x + (g - 1) s, target g s, g ~ U(1 - bass_gain_range, 1 + bass_gain_range)  (v1 Stage 3).
    channel_prob (needs a stereo cache): mono = b L + (1 - b) R with b ~ U(0, 1) instead of b = 0.5.
    speed_prob: tape-style speed change of up to +-speed_semitones (pitch and tempo together); in a real
        mixture all rows share one factor, in a remix each stem gets its own.
    eq_prob: random low shelf (80-300 Hz) and high shelf (1.5-5 kHz), each +-eq_db, applied identically
        to input and target, so the ideal mask is unchanged but the tonal balance varies.
    """

    def __init__(self, songs, count, *, remix_prob=0.5, stem_gain=0.5, bass_gain_prob=0.25, bass_gain_range=0.5,
                 flip=False, channel_prob=0.0, speed_prob=0.0, speed_semitones=2.0, eq_prob=0.0, eq_db=6.0):
        self.songs, self.count = songs, count
        self.remix_prob, self.stem_gain, self.flip = remix_prob, stem_gain, flip
        self.bass_gain_prob, self.bass_gain_range = bass_gain_prob, bass_gain_range
        self.channel_prob, self.speed_prob, self.speed_semitones = channel_prob, speed_prob, speed_semitones
        self.eq_prob, self.eq_db = eq_prob, eq_db

    def __len__(self):
        return self.count

    # Each helper draws random numbers only when its option is on, so disabled options leave the
    # sampling identical to earlier runs.
    def _speed(self):
        if self.speed_prob and random.random() < self.speed_prob:
            ratio = Fraction(2 ** (random.uniform(-self.speed_semitones, self.speed_semitones) / 12))
            ratio = ratio.limit_denominator(32)
            return ratio.numerator, ratio.denominator
        return 1, 1

    def _balance(self):
        return random.random() if self.channel_prob and random.random() < self.channel_prob else 0.5

    def _read(self, rows, speed):
        """Rows of a random song and position, stretched to LENGTH. Returns (len(rows), LENGTH)."""
        num, den = speed
        need = LENGTH if num == den else math.ceil(LENGTH * num / den) + 1
        array = self.songs[random.randrange(len(self.songs))]
        if array.shape[-1] < need:          # too short for this stretch: read it unstretched
            num = den = 1
            need = LENGTH
        start = random.randint(0, array.shape[-1] - need)
        segment = np.array(array[rows, ..., start:start + need], dtype=np.float32)
        if segment.ndim == 3:               # stereo cache
            b = self._balance()
            segment = b * segment[:, 0] + (1 - b) * segment[:, 1]
        if num != den:                      # reading num/den x more audio into LENGTH raises the pitch
            segment = resample_poly(segment, den, num, axis=-1)[:, :LENGTH]
        return segment

    def __getitem__(self, index):
        if random.random() < self.remix_prob:
            parts = []
            for row in range(1, len(STEMS)):
                gain = random.uniform(1 - self.stem_gain, 1 + self.stem_gain)
                if self.flip and random.random() < 0.5:
                    gain = -gain
                parts.append(gain * self._read([row], self._speed())[0])
            bass, mixture = parts[0], np.sum(parts, axis=0)
        else:
            mixture, bass = self._read([0, 1], self._speed())
            if random.random() < self.bass_gain_prob:
                gain = random.uniform(1 - self.bass_gain_range, 1 + self.bass_gain_range)
                mixture = mixture + (gain - 1) * bass
                bass = gain * bass
        clip = np.stack([mixture, bass]).astype(np.float32)
        if self.eq_prob and random.random() < self.eq_prob:
            sos = np.stack([shelf("low", random.uniform(80, 300), random.uniform(-self.eq_db, self.eq_db)),
                            shelf("high", random.uniform(1500, 5000), random.uniform(-self.eq_db, self.eq_db))])
            clip = sosfilt(sos, clip, axis=-1).astype(np.float32)
        return torch.from_numpy(peak_normalize(clip))
