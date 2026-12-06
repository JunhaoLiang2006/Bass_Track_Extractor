"""Extract the bass from a song, and optionally a bass-free backing track for practice.

  python extract.py --checkpoint models/combo_s42.pt models/combo_s7.pt models/combo_s123.pt `
      --gate-db -40 --gain-db 4.7 --input "D:\\Music\\song.mp3" --output song_bass.wav --backing song_backing.wav

--output: estimated bass, 16 kHz mono 24-bit WAV (what the model produces).
--backing: the original file at its own sample rate and channels minus the estimated bass
           (upsampled, subtracted from every channel; assumes the bass is panned centre),
           written as 32-bit float WAV so its level matches the original exactly.
Several --checkpoint paths are averaged as an ensemble (the final model is the three above). --gate-db
silences ~0.5 s stretches whose predicted bass is that far below the mixture (less leakage in bass-free
passages). --gain-db scales the estimate by a constant: the final models come out about 4.7 dB quieter
than the true bass (measured on the cross-validation models). Existing files are never overwritten.
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from audio import LENGTH, RATE, read_audio, resample
from model import load_separator


@torch.inference_mode()
def separate(model, wave, device, batch=8):
    """4 s windows with 50% overlap, Hann-weighted overlap-add, batched."""
    hop = LENGTH // 2
    padded = np.pad(wave, (hop, hop + (-len(wave) % hop))).astype(np.float32)
    starts = list(range(0, len(padded) - LENGTH + 1, hop))
    out, weights = np.zeros_like(padded), np.zeros_like(padded)
    window = np.hanning(LENGTH).astype(np.float32)
    for first in range(0, len(starts), batch):
        group = starts[first:first + batch]
        chunk = torch.from_numpy(np.stack([padded[s:s + LENGTH] for s in group])).to(device)
        gain = 0.99 / chunk.abs().amax(-1, keepdim=True).clamp_min(0.99)
        x = model.spectrum(chunk * gain)
        bass = (model.invert(model(x.abs()) * x) / gain).cpu().numpy()
        for s, piece in zip(group, bass):
            out[s:s + LENGTH] += piece * window
            weights[s:s + LENGTH] += window
    region = slice(hop, hop + len(wave))
    return out[region] / weights[region]


def estimate_bass(model, path, device, gain_db=0.0):
    """The estimated bass of an audio file: 16 kHz mono, scaled by gain_db."""
    mono, _ = read_audio(path)
    return separate(model, mono, device) * 10 ** (gain_db / 20)


def at_original_rate(path, bass):
    """Returns (bass resampled to the file's own rate and length, original audio (channels, samples), rate)."""
    full, rate = read_audio(path, rate=None, mono=False)
    lifted = resample(bass, RATE, rate)
    lifted = np.pad(lifted, (0, max(0, full.shape[1] - len(lifted))))[:full.shape[1]]
    return lifted, full, rate


def write(path, wave, rate, subtype="PCM_24"):
    """PCM is scaled down if it would clip; FLOAT keeps the exact level (used for the backing track,
    whose peaks can exceed the original's once the bass is removed)."""
    if subtype != "FLOAT":
        peak = float(np.max(np.abs(wave))) if wave.size else 0.0
        wave = wave * (0.99 / max(0.99, peak))
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave.T if wave.ndim == 2 else wave, rate, subtype=subtype)
    print(f"Saved {wave.shape[-1] / rate:.2f} s at {rate} Hz: {path.resolve()}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, nargs="+", required=True, help="One model, or several to average")
    p.add_argument("--gate-db", type=float, help="Leakage gate threshold in dB (the final model uses -40); off by default")
    p.add_argument("--gain-db", type=float, default=0.0, help="Constant level correction of the estimate (final model: 4.7)")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="Bass WAV (16 kHz mono)")
    p.add_argument("--backing", type=Path, help="Optional backing-track WAV (original rate and channels)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    for path in filter(None, (args.output, args.backing)):
        if path.suffix.lower() != ".wav" or path.exists():
            p.error(f"Choose a new .wav path: {path}")
    model = load_separator(args.checkpoint, args.device, args.gate_db)
    bass = estimate_bass(model, args.input, args.device, args.gain_db)
    write(args.output, bass, RATE)
    if args.backing:
        lifted, full, rate = at_original_rate(args.input, bass)
        write(args.backing, full - lifted[None], rate, subtype="FLOAT")


if __name__ == "__main__":
    main()
