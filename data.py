import json
import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

from model import LENGTH, RATE


def read_audio(path):
    samples, rate = sf.read(path, always_2d=True, dtype="float32")
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    mono = samples.mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        mono = resample_poly(mono, RATE // divisor, rate // divisor)
    return mono.astype("float32", copy=False)


def prepare(root, cache, run, seed, full=False):
    songs = sorted(p for p in (root / "train").iterdir() if p.is_dir())
    if full and len(songs) != 100:
        raise ValueError("Expected 100 song directories under MUSDB18-HQ/train")
    if len(songs) < 2:
        raise ValueError("Provide at least two songs to keep validation independent")
    valid_count = max(1, round(0.15 * len(songs)))
    random.Random(seed).shuffle(songs)
    cache.mkdir(parents=True, exist_ok=True)
    split = {"train": [], "valid": [], "excluded": []}
    pairs = {"train": [], "valid": []}
    for index, song in enumerate(songs):
        group = "valid" if index < valid_count else "train"
        try:
            files = [song / f"{name}.wav" for name in ("mixture", "bass", "drums", "vocals", "other")]
            info = [sf.info(p) for p in files]
            if len({(i.frames, i.samplerate) for i in info}) != 1:
                raise ValueError("unaligned stems")
            # Invalidate cached preprocessing if a source file changes.
            import hashlib
            key = hashlib.sha256(str([(str(p.resolve()), p.stat().st_mtime_ns, p.stat().st_size)
                                      for p in files]).encode()).hexdigest()[:20]
            target = cache / f"{song.name}-{key}-16k-v1.npy"
            if not target.exists():
                mixture, bass = (read_audio(p) for p in files[:2])
                for p in files[2:]:
                    read_audio(p)
                if len(mixture) < LENGTH:
                    raise ValueError("shorter than four seconds")
                import tempfile
                with tempfile.NamedTemporaryFile(dir=cache, suffix=".npy", delete=False) as tmp:
                    np.save(tmp, np.stack([mixture, bass]))
                Path(tmp.name).replace(target)
            pairs[group].append(target)
            split[group].append(song.name)
        except (ValueError, OSError, RuntimeError) as exc:
            split["excluded"].append([song.name, str(exc)])
    (run / "split.json").write_text(json.dumps(split, indent=2), encoding="utf8")
    if not all(pairs.values()):
        raise ValueError("No usable songs in a split; inspect split.json")
    return pairs


class Clips(Dataset):
    def __init__(self, paths, count, fixed=None, *, bass_gain_prob=0.0, bass_gain_range=0.5):
        self.paths, self.count, self.fixed = paths, count, fixed
        self.bass_gain_prob = bass_gain_prob
        self.bass_gain_range = bass_gain_range
        self.arrays = {}

    def __len__(self):
        return self.count if self.fixed is None else len(self.fixed)

    def array(self, index):
        if index not in self.arrays:
            self.arrays[index] = np.load(self.paths[index], mmap_mode="r")
        return self.arrays[index]

    def __getitem__(self, idx):
        if self.fixed is None:
            song = random.randrange(len(self.paths))
            start = random.randint(0, self.array(song).shape[1] - LENGTH)
        else:
            song, start = self.fixed[idx]
        samples = self.array(song)[:, start:start+LENGTH]
        clip = samples[:2].copy()
        if self.bass_gain_prob and random.random() < self.bass_gain_prob:
            gain = random.uniform(1 - self.bass_gain_range, 1 + self.bass_gain_range)
            # Change only the bass contribution in the mixture and its matched reference.
            clip[0] += (gain - 1) * clip[1]
            clip[1] *= gain
        clip *= 0.99 / max(0.99, float(np.max(np.abs(clip[0]))))
        return torch.from_numpy(clip)


def tiny_clips(paths, n, seed):
    rng = random.Random(seed)
    ds = Clips(paths, 0)
    active, quiet = [], []
    for attempt in range(4000):
        song = attempt % min(4, len(paths))
        arr = ds.array(song)
        start = rng.randint(0, arr.shape[1] - LENGTH)
        rms = np.sqrt(np.mean(arr[1, start:start+LENGTH] ** 2))
        if rms > 0.01 and len(active) < n:
            active.append((song, start))
        elif rms < 0.001 and len(quiet) < 2:
            quiet.append((song, start))
        if len(active) == n and (n == 1 or len(quiet) == 2):
            break
    if len(active) < n:
        raise ValueError("Too few bass-active clips in selected training songs")
    if n == 1:
        return active
    return active[:n-len(quiet)] + quiet
