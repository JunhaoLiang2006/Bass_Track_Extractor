import argparse
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import imageio_ffmpeg

from data import read_audio
from model import LENGTH, RATE, Separator


def decode(path):
    try:
        return read_audio(path)
    except sf.LibsndfileError:
        result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
                                 "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"],
                                capture_output=True)
        if result.returncode:
            raise ValueError(result.stderr.decode(errors="replace"))
        wave = np.frombuffer(result.stdout, dtype="<f4")
        if not len(wave) or not np.isfinite(wave).all():
            raise ValueError("Invalid decoded waveform")
        return wave


@torch.inference_mode()
def separate(model, wave, device):
    # Half-window context at both ends makes boundary weights nonzero.
    hop = LENGTH // 2
    padded = np.pad(wave, (hop, hop + (-len(wave) % hop)))
    out = np.zeros_like(padded)
    weights = np.zeros_like(padded)
    window = np.hanning(LENGTH).astype("float32")
    for start in range(0, len(padded)-LENGTH+1, hop):
        region = slice(start, start+LENGTH)
        chunk = torch.from_numpy(padded[region]).unsqueeze(0).to(device)
        gain = 0.99 / max(0.99, chunk.abs().max().item())
        x = model.spectrum(chunk*gain)
        bass = model.invert(model(x.abs())*x)[0].cpu().numpy() / gain
        out[region] += bass*window
        weights[region] += window
    region = slice(hop, hop+len(wave))
    return out[region] / weights[region]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.input.suffix.lower() not in {".wav", ".flac", ".mp3"}:
        p.error("Input must be WAV, FLAC or MP3")
    if args.output.suffix.lower() != ".wav" or args.output.exists():
        p.error("Choose a new .wav output path")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Separator(normalize=state.get("normalize", False)).to(args.device)
    model.load_state_dict(state["model"])
    model.eval()
    bass = separate(model, decode(args.input), args.device)
    bass *= 0.99 / max(0.99, float(np.max(np.abs(bass))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, bass, RATE, subtype="PCM_24")
    print(f"Saved {len(bass)/RATE:.2f} seconds: {args.output.resolve()}")


if __name__ == "__main__":
    main()
