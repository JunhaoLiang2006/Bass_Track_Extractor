"""Train the band-limited bass U-Net on MUSDB18-HQ. Run `python train.py --help`.

Each epoch scores every 4 s clip of the validation songs (spectrogram L1, per-song mean SI-SDR,
leakage) and a fixed probe of training clips, so the gap between training and validation fit is
visible. The weights of the last epoch are saved as last.pt; no checkpoint is picked on validation.
The final models use --all-songs (no validation) with the settings of runs/final/train.sh:

  python train.py --data <MUSDB18-HQ> --run runs/final/combo_s42 --all-songs --epochs 80 --ema 0.9995 \\
      --flip --channel-prob 0.5 --speed-prob 0.5 --eq-prob 0.5 --compress 0.3 --si-sdr-weight 0.05 --seed 42
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data import FixedClips, SongArrays, TrainClips, prepare, random_items, split_songs, tiled_items
from audio import MIN_BASS_DB
from metrics import STFT, evaluate, spectral_l1, unet_estimator, wave_loss
from model import BandUNet, band_bins, count_parameters

HERE = Path(__file__).resolve().parent
REPORTED = ("l1", "si_sdr", "si_sdr_song_median", "si_sdr_clip_mean", "beat_mix", "leakage_db")


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("paths")
    g.add_argument("--data", type=Path, required=True, help="MUSDB18-HQ root containing train/")
    g.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "bassunet",
                   help="Stem cache directory (keep it outside OneDrive)")
    g.add_argument("--run", type=Path, required=True, help="Output directory, empty unless --resume")
    g.add_argument("--resume", action="store_true", help="Continue an interrupted run from its last.pt")
    g = p.add_argument_group("model")
    g.add_argument("--base", type=int, default=32, help="Channels of the first level")
    g.add_argument("--depth", type=int, default=5, help="Number of pooling levels")
    g.add_argument("--cap", type=int, default=256, help="Maximum channels per level (0: no cap)")
    g.add_argument("--band-hz", type=float, default=2000, help="Highest frequency the network sees (0: all)")
    g.add_argument("--context-bands", type=int, default=0,
                   help="Also feed band-hz..context-hz to the network, averaged into this many log-spaced bands "
                        "(0: off); the mask still covers only the band")
    g.add_argument("--context-hz", type=float, default=8000)
    g = p.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=60)
    g.add_argument("--clips-per-epoch", type=int, default=2048)
    g.add_argument("--batch", type=int, default=8)
    g.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    g.add_argument("--min-lr", type=float, default=1e-5, help="Learning rate at the last epoch (cosine decay)")
    g.add_argument("--weight-decay", type=float, default=0.05,
                   help="L2 regularization strength (AdamW decoupled weight decay on conv weights; 0 disables)")
    g.add_argument("--si-sdr-weight", type=float, default=0.01, help="Weight of -SI-SDR added to the L1 loss")
    g.add_argument("--target", choices=["magnitude", "complex"], default="magnitude",
                   help="L1 against |S| (mixture phase assumed) or the complex bass spectrum (phase-sensitive)")
    g.add_argument("--compress", type=float, default=1.0,
                   help="L1 on magnitudes raised to this power (e.g. 0.3); 1: linear")
    g.add_argument("--min-bass-db", type=float, default=MIN_BASS_DB,
                   help="Clips whose bass is further below the mixture are left out of the SI-SDR term and of "
                        "validation scores (-inf: keep every clip with bass)")
    g.add_argument("--clip-grad", type=float, default=5.0)
    g.add_argument("--ema", type=float, default=0.0,
                   help="Exponential moving average of the weights with this per-step decay (e.g. 0.9995; 0: off). "
                        "The average is what gets evaluated and saved as `model`; raw weights are kept as `raw_model`")
    g.add_argument("--no-amp", action="store_true", help="Disable float16 mixed precision")
    g = p.add_argument_group("augmentation")
    g.add_argument("--remix-prob", type=float, default=0.5, help="Share of clips rebuilt from stems of random songs")
    g.add_argument("--stem-gain", type=float, default=0.5, help="Remixed stems get gains U(1-x, 1+x)")
    g.add_argument("--bass-gain-prob", type=float, default=0.25, help="Share of real clips with rescaled bass")
    g.add_argument("--bass-gain-range", type=float, default=0.5, help="Bass gain U(1-x, 1+x)")
    g.add_argument("--flip", action="store_true", help="Random polarity per remixed stem")
    g.add_argument("--channel-prob", type=float, default=0.0,
                   help="Share of reads using a random left/right balance instead of the mono average "
                        "(builds a stereo cache of the training songs)")
    g.add_argument("--speed-prob", type=float, default=0.0, help="Share of reads with a tape-style speed change")
    g.add_argument("--speed-semitones", type=float, default=2.0, help="Speed change range, +- semitones")
    g.add_argument("--eq-prob", type=float, default=0.0, help="Share of clips with random low/high shelf EQ")
    g.add_argument("--eq-db", type=float, default=6.0, help="Shelf gains U(-x, x) dB")
    g = p.add_argument_group("checks")
    g.add_argument("--probe-clips", type=int, default=512, help="Fixed training clips scored every epoch")
    g = p.add_argument_group("system")
    g.add_argument("--seed", type=int, default=42, help="Training randomness (init, sampling, augmentation)")
    g.add_argument("--split-seed", type=int, default=42,
                   help="Song split and probe clips; keep 42 so validation matches v1 and other runs")
    g.add_argument("--folds", type=int, default=0,
                   help="K-fold cross-validation over all 100 songs (0: v1's fixed 85/15 split)")
    g.add_argument("--fold", type=int, default=0, help="Which fold is validation, 0..folds-1")
    g.add_argument("--all-songs", action="store_true",
                   help="Train on all 100 songs with no validation (final models)")
    g.add_argument("--device", default="cuda")
    g.add_argument("--workers", type=int, default=4, help="DataLoader worker processes")
    g.add_argument("--cache-workers", type=int, default=8)
    return p


def check(p, args):
    if args.resume and not (args.run / "last.pt").is_file():
        p.error("--resume needs an existing run with last.pt")
    if not args.resume and args.run.exists() and any(args.run.iterdir()):
        p.error("Choose an empty --run directory, or pass --resume")
    if args.batch < 1 or args.clips_per_epoch < args.batch or args.epochs < 1:
        p.error("Need batch >= 1, clips per epoch >= batch, epochs >= 1")
    if not 0 < args.min_lr <= args.lr:
        p.error("Need 0 < --min-lr <= --lr")
    for name in ("remix_prob", "bass_gain_prob", "channel_prob", "speed_prob", "eq_prob"):
        if not 0 <= getattr(args, name) <= 1:
            p.error(f"--{name.replace('_', '-')} must be in [0, 1]")
    for name in ("stem_gain", "bass_gain_range"):
        if not 0 <= getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be in [0, 1)")
    if not 0 <= args.ema < 1:
        p.error("--ema must be in [0, 1)")
    if args.folds and not 0 <= args.fold < args.folds:
        p.error("--fold must be in 0..folds-1")
    if args.all_songs and args.folds:
        p.error("--all-songs and --folds exclude each other")
    if not 0 < args.compress <= 1:
        p.error("--compress must be in (0, 1]")
    if min(args.weight_decay, args.si_sdr_weight, args.speed_semitones, args.eq_db) < 0:
        p.error("Weights must be non-negative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA unavailable; install CUDA PyTorch or pass --device cpu")


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def snapshot(run):
    """Copy the code into the run and fingerprint it, so results stay tied to the code that made them."""
    (run / "code").mkdir(exist_ok=True)
    digests = {}
    for path in sorted([*HERE.glob("*.py"), HERE / "requirements.txt"]):
        if path.is_file():
            shutil.copy2(path, run / "code" / path.name)
            digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    git = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True)
    return digests, git.stdout.strip() if git.returncode == 0 else None


def cosine(args, epoch):
    t = (epoch - 1) / max(1, args.epochs - 1)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * t))


def batches(loader):
    while True:
        yield from loader


def main():
    p = options()
    args = p.parse_args()
    check(p, args)
    run, device = args.run, torch.device(args.device)
    run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    # ---- data
    split = split_songs(args.data, args.split_seed, folds=args.folds, fold=args.fold)
    if args.all_songs:
        split = {"train": split["train"] + split["valid"], "valid": []}
    paths, excluded = prepare(split["train"] + split["valid"], args.cache, args.cache_workers)
    names = {group: [s.name for s in split[group] if s.name in paths] for group in ("train", "valid")}
    songs = {group: SongArrays(paths[n] for n in names[group]) for group in names}
    (run / "split.json").write_text(json.dumps(dict(**names, excluded=excluded), indent=2), encoding="utf8")
    source = songs["train"]
    if args.channel_prob:   # stereo copy of the training songs; validation and probe stay mono
        stereo, missing = prepare(split["train"], args.cache, args.cache_workers, stereo=True)
        if missing or any(n not in stereo for n in names["train"]):
            raise ValueError(f"Stereo cache incomplete: {missing}")
        source = SongArrays(stereo[n] for n in names["train"])
    train_set = TrainClips(source, args.clips_per_epoch, remix_prob=args.remix_prob,
                           stem_gain=args.stem_gain, bass_gain_prob=args.bass_gain_prob,
                           bass_gain_range=args.bass_gain_range, flip=args.flip,
                           channel_prob=args.channel_prob, speed_prob=args.speed_prob,
                           speed_semitones=args.speed_semitones, eq_prob=args.eq_prob, eq_db=args.eq_db)
    sets = {"probe": FixedClips(songs["train"], random_items(songs["train"], args.probe_clips, args.split_seed),
                                names["train"])}
    if not args.all_songs:
        sets = {"valid": FixedClips(songs["valid"], tiled_items(songs["valid"]), names["valid"]), **sets}
    steps = args.clips_per_epoch // args.batch
    loader = DataLoader(train_set, batch_size=args.batch, drop_last=True, num_workers=args.workers,
                        persistent_workers=args.workers > 0, pin_memory=device.type == "cuda")

    # ---- model and optimiser
    config = dict(base=args.base, depth=args.depth, cap=args.cap or None, band_bins=band_bins(args.band_hz),
                  normalize=True)
    if args.context_bands:
        config.update(context_bands=args.context_bands, context_hz=args.context_hz)
    model = BandUNet(**config).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False) if args.ema else None
    ema_steps = 0
    decay = [w for w in model.parameters() if w.ndim > 1]      # conv weights get L2; biases do not
    plain = [w for w in model.parameters() if w.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=args.weight_decay),
                             dict(params=plain, weight_decay=0.0)], lr=args.lr)
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    stft = STFT(device)
    first = 1

    if args.resume:
        state = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        if state["config"] != config:
            p.error("Run was trained with a different architecture")
        if (ema is not None) != ("raw_model" in state):
            p.error("--ema must match the interrupted run")
        model.load_state_dict(state["raw_model"] if ema is not None else state["model"])
        if ema is not None:
            ema.load_state_dict(state["model"])
            ema_steps = state["ema_steps"]
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        first = state["epoch"] + 1
        random.setstate(state["rng"]["python"])
        torch.set_rng_state(state["rng"]["torch"])
        experiment = json.loads((run / "experiment.json").read_text(encoding="utf8"))
        experiment.setdefault("resumed", []).append(dict(epoch=first, time=time.strftime("%Y-%m-%d %H:%M:%S")))
        print(f"Resuming at epoch {first}", flush=True)
    else:
        digests, commit = snapshot(run)
        experiment = dict(
            options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            config=config, parameters=count_parameters(model), code_sha256=digests, git_commit=commit,
            torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            started=time.strftime("%Y-%m-%d %H:%M:%S"),
            clips={name: len(ds) for name, ds in sets.items()},
            probe_items=sets["probe"].items)
    (run / "experiment.json").write_text(json.dumps(experiment, indent=2), encoding="utf8")
    print(f"Model {config}: {count_parameters(model):,} parameters; "
          + ", ".join(f"{k} {len(v)} clips" for k, v in sets.items()), flush=True)

    writer = SummaryWriter(str(run))
    stream = batches(loader)
    for epoch in range(first, args.epochs + 1):
        lr = cosine(args, epoch)
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        totals, seen, started = np.zeros(3), 0, time.time()
        for _ in range(steps):
            clip = next(stream).to(device, non_blocking=True)
            spectrum, bass = stft(clip[:, 0]), stft(clip[:, 1])
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                mask = model(spectrum.abs())
            mask = mask.float()
            l1 = spectral_l1(mask, spectrum, bass, args.target, args.compress)
            wave = (wave_loss(stft, spectrum, mask, clip[:, 1], clip[:, 0], args.min_bass_db)
                    if args.si_sdr_weight else l1.new_zeros(()))
            loss = l1 + args.si_sdr_weight * wave
            if not loss.isfinite():
                raise FloatingPointError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(opt)
            scaler.update()
            if ema is not None:   # warm-up keeps early averages from being dominated by the random initialisation
                ema_steps += 1
                rate = 1 - min(args.ema, (1 + ema_steps) / (10 + ema_steps))
                with torch.no_grad():
                    for avg, raw in zip(ema.parameters(), model.parameters()):
                        avg.lerp_(raw, rate)
            totals += np.array([loss.item(), l1.item(), -wave.item()]) * len(clip)
            seen += len(clip)

        model.eval()
        served = ema if ema is not None else model
        results = {name: evaluate({"unet": unet_estimator(served)}, ds, device, min_db=args.min_bass_db)["unet"]
                   for name, ds in sets.items()}
        if ema is not None and "valid" in sets:   # raw weights on validation too, to measure what the average adds
            results["raw_valid"] = evaluate({"unet": unet_estimator(model)}, sets["valid"], device,
                                            min_db=args.min_bass_db)["unet"]
        # Plain Python floats: checkpoints must load with torch.load(weights_only=True).
        row = dict(epoch=epoch, lr=float(lr), train_loss=float(totals[0] / seen), train_l1=float(totals[1] / seen),
                   train_wave_si_sdr=float(totals[2] / seen))
        for name, result in results.items():
            row.update({f"{name}_{key}": float(result[key]) for key in REPORTED})
        row["seconds"] = time.time() - started
        if "valid" in results and not np.isfinite(results["valid"]["si_sdr"]):
            raise ValueError("Validation SI-SDR unavailable; inspect the data")

        line = (f"Epoch {epoch:3d}  lr {lr:.2e}  train L1 {row['train_l1']:.4f}"
                + "".join(f"  {n} L1 {r['l1']:.4f} SI-SDR {r['si_sdr']:6.3f} (clip {r['si_sdr_clip_mean']:6.3f})"
                          for n, r in results.items())
                + (f"  leak {results['valid']['leakage_db']:.1f} dB" if "valid" in results else "")
                + f"  {row['seconds']:.0f}s")
        print(line, flush=True)
        writer.add_scalar("lr", lr, epoch)
        writer.add_scalars("loss", {"train": row["train_l1"], **{n: r["l1"] for n, r in results.items()}}, epoch)
        writer.add_scalars("si_sdr_song_mean", {n: r["si_sdr"] for n, r in results.items()}, epoch)
        writer.add_scalars("si_sdr_clip_mean", {n: r["si_sdr_clip_mean"] for n, r in results.items()}, epoch)
        if "valid" in results:
            writer.add_scalar("leakage_db/valid", results["valid"]["leakage_db"], epoch)
        writer.flush()
        history = run / "history.csv"
        with history.open("a", newline="", encoding="utf8") as f:
            log = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                log.writeheader()
            log.writerow(row)

        checkpoint = dict(model=served.state_dict(), config=config, epoch=epoch, metrics=row)
        if ema is not None:
            checkpoint.update(raw_model=model.state_dict(), ema_steps=ema_steps)
        save(run / "last.pt", dict(checkpoint, optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                                   rng=dict(python=random.getstate(), torch=torch.get_rng_state())))
    writer.close()
    print(f"Finished; weights of the last epoch in {run / 'last.pt'}", flush=True)


if __name__ == "__main__":
    main()
