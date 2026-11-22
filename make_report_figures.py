import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from model import LENGTH, RATE, Separator
from train import score

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
TOP_HZ = 1000      # frequency range shown
RANGE_DB = 70      # colour range below the loudest bin


def load_song(cache, song):
    paths = list(Path(cache).glob(f"{song}-*-16k-v1.npy"))
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one v1 cache file for '{song}' in {cache}, found {len(paths)}")
    return np.load(paths[0], mmap_mode="r", allow_pickle=False)  # (2, samples): mixture, bass


def clip_at(array, start):
    clip = np.array(array[:, start:start+LENGTH], dtype=np.float32)
    return clip * (0.99 / max(0.99, float(np.abs(clip[0]).max())))  # same peak scaling as data.py


def spectrum(model, wave):
    return model.spectrum(torch.from_numpy(np.ascontiguousarray(wave)).reshape(1, -1))[0]


def db(magnitude, rows):
    return 20 * np.log10(magnitude[:rows].numpy() + 1e-4)


def style(axes, rows_hz):
    for i, ax in enumerate(axes):
        ax.set_xlabel("Time (s)")
        for spine in ax.spines.values():
            spine.set_visible(False)
        if i:
            ax.tick_params(left=False)
    axes[0].set_ylabel("Frequency (Hz)")


def figure_sample(args, model, freqs, rows):
    array = load_song(args.cache, args.train_song)
    rng = np.random.default_rng(3)
    while True:  # random 4 s window with clearly audible bass
        start = int(rng.integers(0, array.shape[1] - LENGTH))
        clip = clip_at(array, start)
        if np.sqrt((clip[1]**2).mean()) > 0.03:
            break
    images = [db(spectrum(model, w).abs(), rows) for w in clip]
    vmax = max(i.max() for i in images)
    fig, axes = plt.subplots(1, 2, figsize=(2.75, 1.45), sharey=True)
    for ax, image, title in zip(axes, images, ["Input: mixture $|X|$", "Target: bass $|S|$"]):
        ax.imshow(image, origin="lower", aspect="auto", extent=[0, 4, 0, freqs[rows-1]],
                  vmin=vmax-RANGE_DB, vmax=vmax, cmap="magma")
        ax.set_title(title)
    style(axes, freqs[rows-1])
    fig.tight_layout(w_pad=0.4)
    fig.savefig(args.out/"sample.pdf")
    print(f"sample.pdf: {args.train_song}, start {start/RATE:.2f} s")


@torch.inference_mode()
def figure_qualitative(args, model, freqs, rows):
    clip = clip_at(load_song(args.cache, args.valid_song), int(args.start_seconds*RATE))
    mixture, bass = clip
    sos = butter(4, 200, fs=RATE, output="sos")
    lowpass = sosfiltfilt(sos, mixture, padlen=15).astype(np.float32)

    X = spectrum(model, mixture)
    mask = model(X.abs()[None])[0]
    unet = model.invert((mask*X)[None])[0].numpy()

    target = torch.from_numpy(bass)[None]
    sdr = {name: float(score(torch.from_numpy(np.ascontiguousarray(w))[None], target)[0])
           for name, w in (("lp", lowpass), ("unet", unet))}
    fmt = lambda v: f"{v:.1f}".replace("-", "−")

    images = [db(spectrum(model, w).abs(), rows) for w in (bass, lowpass, unet)]
    vmax = max(i.max() for i in images)
    titles = ["(a) True bass", f"(b) Low-pass 200 Hz: {fmt(sdr['lp'])} dB",
              f"(c) U-Net: {fmt(sdr['unet'])} dB", "(d) Predicted mask $M$"]
    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.45), sharey=True)
    extent = [0, 4, 0, freqs[rows-1]]
    for ax, image in zip(axes[:3], images):
        ax.imshow(image, origin="lower", aspect="auto", extent=extent, vmin=vmax-RANGE_DB, vmax=vmax, cmap="magma")
    axes[3].imshow(mask[:rows].numpy(), origin="lower", aspect="auto", extent=extent, vmin=0, vmax=1, cmap="viridis")
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks([0, 1, 2, 3])
    style(axes, freqs[rows-1])
    fig.tight_layout(w_pad=0.3)
    fig.savefig(args.out/"qualitative.pdf")
    print(f"qualitative.pdf: low-pass {sdr['lp']:.2f} dB, U-Net {sdr['unet']:.2f} dB")


def read_history(run):
    with open(Path(run)/"history.csv", newline="") as f:
        return list(csv.DictReader(f))


def figure_curves(args):
    stages = [read_history(r) for r in args.curve_runs]
    labels = ["Stage 1: L1 only", "Stage 2: + SI-SDR term", "Stage 3: + random bass gain"]
    colors = ["#2a6fbb", "#3a9a5b", "#c0392b"]
    first = stages[0]
    epochs = [int(r["epoch"]) for r in first]

    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.5))
    a.plot(epochs, [float(r["train_loss"]) for r in first], color="#2a6fbb", lw=1.1, label="Training")
    a.plot(epochs, [float(r["validation_loss"]) for r in first], color="#e08a1e", lw=1.1, label="Validation")
    a.set_xlabel("Epoch (Stage 1)")
    a.set_ylabel("Magnitude L1 loss")
    a.set_title("(a) Stage 1 L1 loss", loc="left")
    a.legend(frameon=False, fontsize=7)

    # The abandoned run trained from scratch like Stage 1, so it shares Stage 1's epoch axis.
    removed = args.removed_run
    if removed is not None and (removed/"history.csv").is_file():
        history = read_history(removed)
        b.plot([int(r["epoch"]) for r in history], [float(r["validation_si_sdr"]) for r in history],
               color="#8a8a8a", ls=":", lw=1.2, label="Removed: + 20% silent-bass clips")
    elif removed is not None:
        print(f"Skipping the removed run: {removed/'history.csv'} not found")
    offset = 0  # later stages are drawn after the previous stage's last epoch
    for history, label, color in zip(stages, labels, colors):
        b.plot([offset + int(r["epoch"]) for r in history], [float(r["validation_si_sdr"]) for r in history],
               color=color, lw=1.1, label=label)
        offset += len(history)
    baseline = Path(args.baseline)
    if baseline.is_file():
        report = json.loads(baseline.read_text())
        value = report["si_sdr_db"][f"lp_{report['cutoff_hz']}"]
        b.axhline(value, color="#8a8a8a", ls="--", lw=0.9)
        b.text(0.98, value + 0.18, "Low-pass baseline", color="#8a8a8a", fontsize=6.5, va="bottom", ha="right",
               transform=blended_transform_factory(b.transAxes, b.transData))
    b.set_xlabel("Cumulative epoch")
    b.set_ylabel("Validation SI-SDR (dB)")
    b.set_ylim(-2.2, 9.6)  # headroom so the legend stays above the curves
    b.set_yticks([-2, 0, 2, 4, 6, 8])
    b.set_title("(b) Validation SI-SDR during development", loc="left")
    b.legend(frameon=False, loc="upper left", fontsize=6.1, handlelength=1.6, labelspacing=0.2, borderaxespad=0.1)
    for ax in (a, b):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(args.out/"curves.pdf")
    print("curves.pdf: " + ", ".join(f"{r} ({len(h)} epochs)" for r, h in zip(args.curve_runs, stages)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--checkpoint", type=Path, default=Path("runs/ft005_bassgain25/best.pt"))
    p.add_argument("--train-song", default="A Classic Education - NightOwl")
    p.add_argument("--valid-song", default="Patrick Talbot - Set Me Free")
    p.add_argument("--start-seconds", type=float, default=80.0)
    p.add_argument("--curve-runs", nargs=3, type=Path, metavar="RUN",
                   default=[Path("runs/full"), Path("runs/ft_sisdr005"), Path("runs/ft005_bassgain25")],
                   help="Run folders of Stages 1-3 for the learning curves")
    p.add_argument("--removed-run", type=Path, default=Path("runs/full_no_bass"),
                   help="Abandoned silent-bass run drawn as a dotted line; skipped if missing")
    p.add_argument("--baseline", type=Path, default=Path("runs/baseline/validation.json"),
                   help="Low-pass result drawn as a dashed line; skipped if missing")
    p.add_argument("--only", nargs="+", choices=["sample", "qualitative", "curves"],
                   help="Draw only these figures (default: all three)")
    p.add_argument("--out", type=Path, default=Path("figures"))
    args = p.parse_args()
    wanted = set(args.only or ["sample", "qualitative", "curves"])
    args.out.mkdir(parents=True, exist_ok=True)

    if "curves" in wanted:
        figure_curves(args)
    if wanted.isdisjoint({"sample", "qualitative"}):
        return  # the curves do not need the checkpoint or the cache

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Separator(normalize=state.get("normalize", False)).eval()
    model.load_state_dict(state["model"])
    freqs = np.fft.rfftfreq(2048, 1/RATE)
    rows = int(np.searchsorted(freqs, TOP_HZ))
    if "sample" in wanted:
        figure_sample(args, model, freqs, rows)
    if "qualitative" in wanted:
        figure_qualitative(args, model, freqs, rows)


if __name__ == "__main__":
    main()
