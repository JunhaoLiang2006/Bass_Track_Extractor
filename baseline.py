import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, sosfiltfilt

from data import read_audio
from extract import decode
from model import LENGTH, RATE, Separator
from train import score


CUTOFFS = (80, 120, 160, 200, 300, 400)


def lowpass(wave, sos):
    # Limit padding for listening files shorter than the normal filter padding.
    return sosfiltfilt(sos, wave, axis=-1, padlen=min(15, wave.shape[-1]-1)).astype("float32")


def validation_index(run):
    split = json.loads((run/"split.json").read_text())
    experiment = json.loads((run/"experiment.json").read_text())
    if experiment["options"]["mode"] != "full":
        raise ValueError("Use a full training run for validation")
    names = split["valid"]
    starts = {name: [] for name in names}
    for index, start in experiment["validation"]:
        starts[names[index]].append(start)
    return starts


@torch.inference_mode()
def measure(root, starts, cutoffs, model=None, device="cpu"):
    filters = {f"lp_{hz}": butter(4, hz, fs=RATE, output="sos") for hz in cutoffs}
    rows = []
    for name, offsets in starts.items():
        mixture, target = [read_audio(root/name/f"{stem}.wav") for stem in ("mixture", "bass")]
        if mixture.shape != target.shape:
            raise ValueError(f"Misaligned mixture and bass: {name}")
        if offsets is None:
            offsets = range(0, len(target)-LENGTH+1, LENGTH)
        sums = {"mixture": 0., **dict.fromkeys(filters, 0.)}
        if model is not None:
            sums["unet"] = 0.
        count = 0
        for first in range(0, len(offsets), 4):
            pos = offsets[first:first+4]
            if any(t < 0 or t+LENGTH > len(target) for t in pos):
                raise ValueError(f"Invalid clip offsets: {name}")
            x = np.stack([mixture[t:t+LENGTH] for t in pos])
            s = np.stack([target[t:t+LENGTH] for t in pos])
            gain = 0.99 / np.maximum(0.99, np.max(np.abs(x), axis=1, keepdims=True))
            x, s = x*gain, s*gain
            active = (s*s).mean(axis=1) >= 1e-6
            if not active.any():
                continue
            x, s = x[active], torch.from_numpy(s[active])
            estimates = {"mixture": torch.from_numpy(x)}
            for label, sos in filters.items():
                estimates[label] = torch.from_numpy(lowpass(x, sos))
            if model is not None:
                spectrum = model.spectrum(estimates["mixture"].to(device))
                estimates["unet"] = model.invert(model(spectrum.abs())*spectrum).cpu()
            for label, estimate in estimates.items():
                sums[label] += score(estimate, s).double().sum().item()
            count += len(s)
        rows.append(dict(song=name, active_clips=count, total_clips=len(offsets),
                         **{label: value/count if count else None for label, value in sums.items()}))
    valid = [row for row in rows if row["active_clips"]]
    if not valid:
        raise ValueError("No active bass clips found")
    means = {label: float(np.mean([row[label] for row in valid])) for label in sums}
    return rows, means


def save_report(out, stage, rows, summary):
    out.mkdir(parents=True, exist_ok=True)
    with (out/f"{stage}_songs.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path = out/f"{stage}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2), encoding="utf8")
    tmp.replace(path)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    tune = sub.add_parser("tune", help="Choose cutoff on the full run's validation clips")
    test = sub.add_parser("test", help="Score frozen cutoff on the official test split")
    extract = sub.add_parser("extract", help="Extract low-pass bass from local audio")
    for cmd in (tune, test):
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--checkpoint", type=Path, help="Also evaluate this U-Net on identical clips")
        cmd.add_argument("--device", default="cpu")
    for cmd in (tune, test, extract):
        cmd.add_argument("--out", type=Path, default=Path("runs/baseline"),
                         help="Directory for validation configuration and reports")
    tune.add_argument("--run", type=Path, default=Path("runs/full"))
    extract.add_argument("--input", type=Path, required=True)
    extract.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage != "tune":
        path = args.out/"validation.json"
        if not path.is_file():
            parser.error("Run tune first to select the cutoff")
        hz = json.loads(path.read_text())["cutoff_hz"]
    if args.stage == "extract":
        if args.output.exists() or args.output.suffix.lower() != ".wav":
            parser.error("Choose a new WAV output file")
        bass = lowpass(decode(args.input), butter(4, hz, fs=RATE, output="sos"))
        bass *= 0.99/max(0.99, float(np.max(np.abs(bass))))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(args.output, bass, RATE, subtype="PCM_24")
        print(f"Saved {args.output} ({hz} Hz cutoff)")
        return

    torch.set_num_threads(2)
    model = None
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = Separator(normalize=state.get("normalize", False)).to(args.device)
        model.load_state_dict(state["model"])
        model.eval()
    if args.stage == "tune":
        rows, means = measure(args.data/"train", validation_index(args.run), CUTOFFS, model, args.device)
        hz = max(CUTOFFS, key=lambda c: means[f"lp_{c}"])
        stage = "validation"
    else:
        songs = sorted(p.name for p in (args.data/"test").iterdir() if p.is_dir())
        if len(songs) != 50:
            parser.error("Expected the official 50 test songs")
        rows, means = measure(args.data/"test", dict.fromkeys(songs), [hz], model, args.device)
        stage = "test"
    save_report(args.out, stage, rows, dict(cutoff_hz=hz, si_sdr_db=means,
                checkpoint=str(args.checkpoint) if args.checkpoint else None,
                scored_songs=sum(bool(r["active_clips"]) for r in rows),
                scored_clips=sum(r["active_clips"] for r in rows)))


if __name__ == "__main__":
    main()
