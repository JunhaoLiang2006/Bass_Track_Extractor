# Bass U-Net · Single-GPU Training and Listening

A small spectrogram-mask U-Net that extracts the bass track from a music mixture, trained on MUSDB18-HQ. The project contains:

| File | Purpose |
|---|---|
| `model.py` | U-Net (1,940,817 parameters), STFT and inverse STFT |
| `data.py` | Song validation, train/validation split, cache, random clips and bass-gain augmentation |
| `train.py` | Training in `one`, `tiny` and `full` modes, including fine-tuning |
| `extract.py` | Extract bass from a local WAV, FLAC or MP3 file |
| `baseline.py` | Low-pass filter baseline: tune the cutoff, score the test split, extract audio |
| `make_report_figures.py` | Reproduce the spectrogram and learning-curve figures of the progress report |
| `get_dataset_stats.py` | Print the song counts, hours and clip counts of the training and validation sets |

## Installation

This project uses Python 3.14 in a virtual environment in the project folder. First, use the [official PyTorch installation page](https://pytorch.org/get-started/locally/) to choose the CUDA build of PyTorch for Windows, pip, and your local driver, then install the remaining dependencies. Run the following commands in PowerShell.

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

For GPU training, the last value should be True.

## Data

Download the official uncompressed MUSDB18-HQ release (WAV). The examples below use `E:\musdb18hq`, which should contain `train/<song name>/` and `test/<song name>/`, each with `mixture.wav`, `bass.wav`, `drums.wav`, `vocals.wav`, and `other.wav`.

Training only reads the 100 songs under `train`. The 50 songs under `test` are reserved for the final evaluation. The first run checks every song and caches its mixture and bass as mono 16 kHz audio. By default, the cache is the `cache` folder in the current directory; change it with `--cache`. The cache takes several GB, so keep it outside a synced folder such as OneDrive if possible.

## Run in Order

If you have only downloaded some of the songs, start with `one` and `tiny`. They accept at least two complete songs and hold out about 15% (at least one song) for independent validation. `full` requires all 100 songs in the official training directory.

```powershell
python train.py one  --data "E:\musdb18hq" --run runs/one
python train.py tiny --data "E:\musdb18hq" --run runs/tiny
python train.py full --data "E:\musdb18hq" --run runs/full
```

Choose an empty run directory each time. Add `--device cpu` if no GPU is available.

### Fitting checks: `one` and `tiny`

`one` fixes a single clip that contains bass and runs 25 steps per epoch for at most 20 epochs. `tiny` fixes 8 clips and runs 25 steps per epoch for at most 60 epochs. Both train from scratch and compute the validation loss on one fixed clip from each held-out validation song.

On the training clips, `recoverable_fraction` is how much of the reducible magnitude error is removed relative to an all-zero output, and `fraction_beating_mix` is the share of active clips whose SI-SDR beats the original mixture. The single clip requires the former to reach 0.8 and the eight clips require 0.6; in both cases the latter must exceed one half. Move on to the next stage only after you see `PASSED`. You can use `extract.py` to load a small-set model and listen to the corresponding training song.

### Full training

`full` samples 2,048 random clips per epoch (`--clips-per-epoch`) and updates with an effective batch size of 8. The default physical batch is 2; use `--batch 1` if GPU memory runs out. The default learning rate is 3e-4 (`--lr`). It is halved after 4 and 8 epochs without a 0.1 dB improvement.

Each epoch evaluates every non-overlapping complete 4-second clip of the 15 validation songs, computing the linear-magnitude L1 loss and the per-song mean SI-SDR. Training runs for at most 80 epochs (`--epochs`) and stops early after 12 consecutive epochs without a 0.1 dB improvement.

Each run saves `best.pt`, `last.pt`, `history.csv`, `split.json`, and `experiment.json`. The clip lists in `experiment.json` are indexed by the song order in `split.json`, and start positions are in 16 kHz samples.

### Loss options and bass-gain augmentation

The training loss is the L1 distance between magnitude spectrograms. `--si-sdr-weight` adds that coefficient times the negative waveform SI-SDR, computed on clips that contain bass; the default 0 uses L1 alone.

By default, `full` mode randomly changes the bass volume of 25% of training clips. `--bass-gain-prob` sets this probability; `--bass-gain-range 0.5` means each selected clip draws a linear amplitude gain uniformly between 0.5 and 1.5. The input becomes mixture + (gain − 1) × bass and the target becomes gain × bass. The anti-clipping gain is applied to both. Validation, `one`, and `tiny` keep the original pairs. Set `--bass-gain-prob 0` to train without augmentation.

### Fine-tuning

`--init-from` starts `full` training from an existing checkpoint with a fresh Adam optimizer; the default learning rate then becomes 3e-5. Use the same `--data` and `--seed` as the source run, otherwise the validation split could contain songs the source model was trained on, and training stops with an error. Before the first epoch, the starting checkpoint is evaluated and saved to `initial_validation.json`.

The three stages in the progress report were trained with earlier versions of this code. With the current code, they can be approximately reproduced with:

```powershell
# Stage 1: L1 loss from scratch
python train.py full --data "E:\musdb18hq" --run runs/full --bass-gain-prob 0
# Stage 2: add the SI-SDR term
python train.py full --data "E:\musdb18hq" --run runs/ft_sisdr005 --init-from runs/full/best.pt --si-sdr-weight 0.005 --epochs 12 --bass-gain-prob 0
# Stage 3: add bass-gain augmentation
python train.py full --data "E:\musdb18hq" --run runs/ft005_bassgain25 --init-from runs/ft_sisdr005/best.pt --si-sdr-weight 0.005 --lr 1e-5 --epochs 20
```

## View the Loss Each Epoch

Open another terminal in the same environment and run the following command from the project directory. Open the local address shown in the terminal and go to the `loss` chart under Scalars to see training and validation together. The chart is written and refreshed after each epoch's validation; `history.csv` and the training terminal update at the same time.

```powershell
tensorboard --logdir runs --reload_interval 2
```

## Input Local Audio, Output Bass

```powershell
python extract.py --checkpoint runs/ft005_bassgain25/best.pt --input "D:\Music\song.mp3" --output "listening/song_bass.wav"
```

The same interface supports WAV, FLAC, and MP3. The output is a 16 kHz mono 24-bit PCM WAV. Long audio is processed in 4-second windows with 50% overlap and weighted overlap-add, keeping the length of the resampled input. Existing output files are not overwritten. You can pass `--device cpu`. Model weights are produced by training and are not stored in the repository.

## Low-Pass Baseline

The baseline is a 4th-order Butterworth low-pass filter applied with zero phase. `tune` chooses the cutoff from 80, 120, 160, 200, 300 and 400 Hz on the validation clips of a `full` run and saves it to `runs/baseline/validation.json`. `test` scores that cutoff once on the 50 official test songs. Add `--checkpoint` to either command to score a U-Net on exactly the same clips. `extract` writes the low-pass version of a local file for listening. Run `tune` first; `test` and `extract` use the cutoff it saves.

```powershell
python baseline.py tune --data "E:\musdb18hq" --run runs/full --checkpoint runs/ft005_bassgain25/best.pt
python baseline.py test --data "E:\musdb18hq" --checkpoint runs/ft005_bassgain25/best.pt
python baseline.py extract --input "D:\Music\song.mp3" --output "listening/song_lowpass.wav"
```

## Report Figures and Data Statistics

`make_report_figures.py` redraws three figures of the progress report and saves them to `figures/`:

| Output | Content | Needs |
|---|---|---|
| `sample.pdf` | Spectrograms of one cleaned training clip (mixture and bass) | cache, checkpoint |
| `qualitative.pdf` | True bass, low-pass output, U-Net output and predicted mask for one validation clip | cache, checkpoint |
| `curves.pdf` | Stage 1 loss curves and validation SI-SDR of every training stage | `history.csv` of each run |

```powershell
python make_report_figures.py                 # all three figures
python make_report_figures.py --only curves   # learning curves only; no checkpoint or cache needed
```

The learning curves read Stages 1 to 3 from `--curve-runs` (default: `runs/full`, `runs/ft_sisdr005`, `runs/ft005_bassgain25`), the abandoned silent-bass run from `--removed-run` (default: `runs/full_no_bass`) and the low-pass score from `--baseline` (default: `runs/baseline/validation.json`). A missing removed run or baseline file is skipped. Run `python make_report_figures.py --help` for the other options.

`get_dataset_stats.py` reads `runs/full/split.json` and the cache, and prints for each split the number of songs, the total hours, the number of non-overlapping 4-second clips and, for validation, the clips that contain bass.

```powershell
python get_dataset_stats.py
```

## Data Source

Z. Rafii, A. Liutkus, F.-R. Stöter, S. I. Mimilakis, and R. Bittner, "MUSDB18-HQ – an uncompressed version of MUSDB18," Zenodo, 2019, doi: [10.5281/zenodo.3338373](https://doi.org/10.5281/zenodo.3338373).

MUSDB18-HQ may only be used for academic and educational purposes. This repository does not include any audio or trained weights.
