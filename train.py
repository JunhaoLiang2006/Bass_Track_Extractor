import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data import Clips, prepare, tiny_clips
from model import Separator, LENGTH


def waveform_si_sdr(estimate, target):
    """Per-clip differentiable SI-SDR. Callers select active references."""
    y = estimate - estimate.mean(-1, keepdim=True)
    s = target - target.mean(-1, keepdim=True)
    projection = s * ((s*y).sum(-1, keepdim=True) / s.square().sum(-1, keepdim=True).clamp_min(1e-12))
    return 10 * torch.log10((projection.square().sum(-1) + 1e-12) /
                          ((y-projection).square().sum(-1) + 1e-12))


def score(estimate, target):
    # Exactly silent estimates have undefined SI-SDR; count them as failures in evaluation.
    db = waveform_si_sdr(estimate, target)
    y = estimate - estimate.mean(-1, keepdim=True)
    return torch.where(y.square().sum(-1) <= 1e-12, -80., db)


def active_wave_loss(model, spectrum, mask, target):
    active = target.square().mean(-1) >= 1e-6
    if not active.any():
        return target.new_zeros(())
    estimate = model.invert(mask[active].float() * spectrum[active], length=target.shape[-1])
    return -waveform_si_sdr(estimate, target[active]).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    losses, scores, gains, fractions, wins = [], {}, [], [], []
    offset = 0
    for clip in loader:
        clip = clip.to(device)
        x, s = model.spectrum(clip[:, 0]), model.spectrum(clip[:, 1]).abs()
        pred = model(x.abs()) * x
        error = (pred.abs()-s).abs().mean((1, 2))
        losses.extend(error.tolist())
        bass = model.invert(pred)
        active = clip[:, 1].square().mean(-1) >= 1e-6
        db = score(bass, clip[:, 1])
        delta = db - score(clip[:, 0], clip[:, 1])
        floor = (s-x.abs()).clamp_min(0).mean((1, 2))
        zero = s.mean((1, 2))
        for j in range(len(clip)):
            if active[j]:
                song = loader.dataset.fixed[offset+j][0]
                scores.setdefault(song, []).append(db[j].item())
                gains.append((zero[j]-error[j]).item())
                fractions.append((zero[j]-floor[j]).item())
                wins.append(delta[j].item() > 0)
        offset += len(clip)
    return (float(np.mean(losses)), float(np.mean([np.mean(v) for v in scores.values()])) if scores else float("nan"),
            sum(gains)/max(sum(fractions), 1e-12), sum(wins)/max(1, len(wins)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["one", "tiny", "full"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bass-gain-prob", type=float,
                   help="Chance of remixing bass per training clip (default: 0.25 in full, 0 in fixed-set modes)")
    p.add_argument("--bass-gain-range", type=float, default=0.5,
                   help="Maximum fractional amplitude change; 0.5 samples gains uniformly from 0.5 to 1.5")
    p.add_argument("--init-from", type=Path, help="Fine-tune from these weights with a fresh Adam optimizer")
    p.add_argument("--lr", type=float, help="Initial learning rate; fine-tuning default: 3e-5")
    p.add_argument("--si-sdr-weight", type=float, default=0.,
                   help="Coefficient of negative waveform SI-SDR (active bass clips only); 0 uses L1 alone")
    p.add_argument("--batch", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--clips-per-epoch", type=int, default=2048,
                   help="Full-mode training clips; use a positive multiple of 8")
    args = p.parse_args()
    full = args.mode == "full"
    if args.bass_gain_prob is None:
        args.bass_gain_prob = 0.25 if full else 0.0
    if not 0 <= args.bass_gain_prob <= 1 or (args.bass_gain_prob and not full):
        p.error("--bass-gain-prob must be in [0, 1]; augmentation is only supported in full mode")
    if not 0 <= args.bass_gain_range < 1:
        p.error("--bass-gain-range must be in [0, 1) so bass remains present")
    if not np.isfinite(args.si_sdr_weight) or args.si_sdr_weight < 0:
        p.error("--si-sdr-weight must be finite and nonnegative")
    if args.init_from and (not full or not args.init_from.is_file()):
        p.error("--init-from requires full mode and an existing checkpoint")
    if args.lr is not None and (not np.isfinite(args.lr) or args.lr <= 0):
        p.error("--lr must be positive and finite")
    one = args.mode == "one"
    batch = args.batch or (1 if one else 2)
    if batch < 1 or (full and 8 % batch):
        p.error("Full training batch size must divide 8; batch must be positive")
    if args.clips_per_epoch < 8 or args.clips_per_epoch % 8:
        p.error("--clips-per-epoch must be a positive multiple of 8")
    if args.epochs is not None and args.epochs < 1:
        p.error("--epochs must be positive")
    if args.run.exists() and any(args.run.iterdir()):
        p.error("Choose an empty --run directory")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Install CUDA-enabled PyTorch or use --device cpu")
    args.run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    pairs = prepare(args.data, args.cache, args.run, args.seed, full=full)
    normalize = True
    if args.init_from:
        source_split = args.init_from.parent/"split.json"
        if source_split.is_file():
            source_train = json.loads(source_split.read_text())["train"]
            new_valid = json.loads((args.run/"split.json").read_text())["valid"]
            if set(source_train) & set(new_valid):
                raise ValueError("Validation includes source training songs; use the original split and seed")
        state = torch.load(args.init_from, map_location="cpu", weights_only=True)
        normalize = state.get("normalize", False)
    model = Separator(normalize=normalize).to(device)
    if args.init_from:
        model.load_state_dict(state["model"])
        del state
    assert sum(p.numel() for p in model.parameters()) == 1940817
    fixed = None if full else tiny_clips(pairs["train"], 1 if one else 8, args.seed)
    train = Clips(pairs["train"], args.clips_per_epoch, fixed,
                  bass_gain_prob=args.bass_gain_prob, bass_gain_range=args.bass_gain_range)
    sample = train[0][0].to(device)
    recovered = model.invert(model.spectrum(sample))
    if (recovered-sample).norm() > 1e-5 * sample.norm().clamp_min(1e-10):
        raise RuntimeError("STFT round trip failed")
    valid = Clips(pairs["valid"], 0, [])
    for i in range(len(valid.paths)):
        starts = list(range(0, valid.array(i).shape[1]-LENGTH+1, LENGTH))
        if not full:
            starts = starts[len(starts)//2:len(starts)//2+1]
        valid.fixed.extend((i, s) for s in starts)
    (args.run / "experiment.json").write_text(json.dumps(
        dict(options=vars(args), fixed_train=fixed, validation=valid.fixed), default=str, indent=2))
    train_loader = DataLoader(train, batch_size=batch, shuffle=not full)
    valid_loader = DataLoader(valid, batch_size=batch)
    lr = args.lr or (3e-5 if args.init_from else 1e-3 if one else 3e-4)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    amp = full and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    accum = 8 // batch if full else 1
    epochs = args.epochs or (80 if full else 20 if one else 60)
    writer = SummaryWriter(str(args.run))
    best, stale = -float("inf"), 0
    if args.init_from:
        initial_loss, initial_si, _, _ = evaluate(model, valid_loader, device)
        if not np.isfinite(initial_si):
            raise ValueError("Missing validation reference for fine-tuning")
        reference = dict(validation_loss=initial_loss, validation_si_sdr=initial_si)
        (args.run/"initial_validation.json").write_text(json.dumps(reference, indent=2))
        print("Initial checkpoint:", reference, flush=True)
    for epoch in range(1, epochs+1):
        model.train()
        total, objective_total, seen = 0., 0., 0
        opt.zero_grad(set_to_none=True)
        steps = len(train_loader) if full else 25
        iterator = iter(train_loader)
        for step in range(steps):
            try:
                clip = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                clip = next(iterator)
            clip = clip.to(device)
            spectrum = model.spectrum(clip[:, 0])
            x = spectrum.abs()
            s = model.spectrum(clip[:, 1]).abs()
            with torch.autocast(device.type, enabled=amp):
                mask = model(x)
            l1 = (mask*x-s).abs().mean()
            loss = l1
            if args.si_sdr_weight:
                loss = l1 + args.si_sdr_weight * active_wave_loss(model, spectrum, mask, clip[:, 1])
            if not loss.isfinite():
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss/accum).backward()
            if (step+1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            total += l1.item()*len(clip)
            if args.si_sdr_weight:
                objective_total += loss.item()*len(clip)
            seen += len(clip)
        val_loss, val_db, _, _ = evaluate(model, valid_loader, device)
        metrics = dict(train_loss=total/seen, validation_loss=val_loss, validation_si_sdr=val_db)
        if args.si_sdr_weight:
            metrics["train_objective"] = objective_total/seen
        if full:
            criterion = val_db
            if not np.isfinite(criterion):
                raise ValueError("Validation SI-SDR unavailable; inspect validation data")
        else:
            fit_loss, _, fit, win = evaluate(model, train_loader if one else
                                             DataLoader(train, batch_size=batch), device)
            metrics.update(fixed_loss=fit_loss, recoverable_fraction=fit, fraction_beating_mix=win)
            criterion = -fit_loss
        print(f"Epoch {epoch}: " + "  ".join(f"{k}={v:.5g}" for k,v in metrics.items()), flush=True)
        for name, value in metrics.items():
            writer.add_scalar(name, value, epoch)
        writer.add_scalars("loss", {"training": total/seen, "validation": val_loss}, epoch)
        writer.flush()
        with (args.run/"history.csv").open("a", newline="") as f:
            log = csv.DictWriter(f, fieldnames=["epoch", *metrics])
            if epoch == 1:
                log.writeheader()
            log.writerow(dict(epoch=epoch, **metrics))
        improved = criterion > best + (0.1 if full else 0.)
        if improved:
            best, stale = criterion, 0
        else:
            stale += 1
        if full and stale in (4, 8):
            for group in opt.param_groups:
                group["lr"] = max(min(lr, 1e-5), group["lr"]/2)
        names = ["last", "best"] if improved else ["last"]
        for name in names:
            tmp = args.run/f"{name}.tmp"
            torch.save(dict(model=model.state_dict(), normalize=normalize, epoch=epoch, optimizer=opt.state_dict(),
                            scaler=scaler.state_dict()), tmp)
            tmp.replace(args.run/f"{name}.pt")
        if not full and fit >= (0.8 if one else 0.6) and win > 0.5:
            print("Fixed-set fitting check PASSED")
            break
        if full and stale >= 12:
            break
    else:
        if not full:
            print("Fixed-set fitting threshold NOT reached. Inspect history before full training.")
    writer.close()


if __name__ == "__main__":
    main()
