# Bass Track Extractor

Extracts the bass line from a song, and optionally a backing track without the bass, so a bass player can transcribe the line or practise along. The model is trained on MUSDB18-HQ (100 training songs) and scores 3.65 dB SI-SDR on the 50 MUSDB18-HQ test songs, against −2.68 dB for a 200 Hz low-pass filter.

## Model

- **Input**: the song is converted to 16 kHz mono and cut into 4 s windows (50% overlap). A 2048-point STFT (hop 256) gives a complex spectrum X; the network sees log(1 + |X|) of the lowest 256 bins (0–2 kHz).
- **Network**: a spectrogram U-Net (8.35M parameters) that predicts a bass mask M in [0, 1]. Five levels with 32, 64, 128, 256 and 256 channels and a 256-channel bottleneck; each level has two 3×3 convolutions with GroupNorm and LeakyReLU, max pooling going down and transposed convolutions going up, with skip connections. The mask is 0 above 2 kHz.
- **Output**: the estimated bass is the inverse STFT of M·X (mixture phase); overlapping windows are cross-faded with Hann weights.
- **Final model**: three U-Nets trained with different seeds (42, 7, 123); their masks are averaged, a gate silences stretches where the estimate is more than 40 dB below the mixture, and a +4.7 dB gain restores the level.
- **Training**: loss = L1 on magnitudes raised to the power 0.3 − 0.05 × SI-SDR of the waveform; AdamW (weight decay 0.05), learning rate 3e-4 cosine-decayed to 1e-5 over 80 epochs of 2,048 random clips (batch 8), EMA of the weights (decay 0.9995). Augmentation: remixing stems from different songs with random gains and signs, random left/right balance, ±2-semitone speed change and shelving EQ.

| File | Purpose |
|---|---|
| `audio.py` | Constants (16 kHz, 4 s, STFT) and audio decoding (WAV, FLAC, MP3, ...) |
| `data.py` | Song split, stem cache, training clips and augmentation |
| `model.py` | U-Net, mask ensemble and leakage gate |
| `metrics.py` | Losses, SI-SDR, leakage, evaluation |
| `train.py` | Training |
| `extract.py` | Command-line extraction |
| `batch_extract.py` | The extractor window (source of `BassExtractor.exe`) |
| `build_exe.ps1` | Builds `BassExtractor.exe` |
| `models/` | Weights of the three final U-Nets (about 33 MB each) |

## Using BassExtractor.exe

Download `BassExtractor.exe` (Windows, about 330 MB) from the [Releases](https://github.com/JunhaoLiang2006/Bass_Track_Extractor/releases) page of this repository; it is not stored in the repository itself, as it exceeds GitHub's 100 MB file limit.

1. Put `BassExtractor.exe` in a folder with your .mp3, .flac or .wav files (it looks only in that folder, not in subfolders), and double-click it.
2. Optionally choose another folder with **Change folder...**.
3. Tick the tracks to create: **Bass track** (`name_bass.wav`) and/or **No-bass track** (`name_no_bass.wav`), then press **Start**.
4. The files are written to a `bass_extraction` subfolder, at each song's own sample rate. Existing outputs are skipped, never overwritten.

The .exe runs on the CPU and needs no Python; on a 16-thread CPU it takes about 15 s per minute of audio. Without the .exe, the same window opens with `python batch_extract.py`.

## Setup

Python 3.11 and PyTorch (a CUDA build for training):

```powershell
pip install -r requirements.txt
```

Training needs [MUSDB18-HQ](https://sigsep.github.io/datasets/musdb.html) (`train/` and `test/` folders). The first run caches the songs at 16 kHz in `--cache` (about 7 GB, plus 12 GB for the stereo copy used by the channel augmentation).

## Commands

Extract the bass and the backing track of one song with the final model:

```powershell
python extract.py --checkpoint models\combo_s42.pt models\combo_s7.pt models\combo_s123.pt --gate-db -40 --gain-db 4.7 --input "song.mp3" --output song_bass.wav --backing song_backing.wav
```

Train the three final models on all 100 training songs (about 20 minutes each on an RTX 3080); add `--resume` to continue an interrupted run:

```powershell
foreach ($seed in 42, 7, 123) {
    python train.py --data D:\musdb18hq --cache D:\bassunet_cache --run runs\final\combo_s$seed --all-songs --epochs 80 --ema 0.9995 --flip --channel-prob 0.5 --speed-prob 0.5 --eq-prob 0.5 --compress 0.3 --si-sdr-weight 0.05 --seed $seed
}
python batch_extract.py --export-models models
```

The last line copies the weights of `runs\final\combo_s*\last.pt` into `models\`. Cross-validation, as used to choose the settings, trains one network per fold with the same options, replacing `--all-songs` by `--folds 5 --fold k` (k = 0 to 4); each epoch then logs the validation scores to `history.csv` and TensorBoard (`tensorboard --logdir runs`).

Rebuild the .exe (CPU-only PyTorch in its own virtual environment; the weights of `models\` are bundled):

```powershell
.\build_exe.ps1 -Python <path to a Python 3.11 python.exe>
```

## Dataset and citation

The model is trained and evaluated on [MUSDB18-HQ](https://sigsep.github.io/datasets/musdb.html), whose tracks may only be used for academic purposes (each track keeps its own licence, many of them Creative Commons BY-NC-SA). The weights in `models/` and the .exe are therefore for non-commercial, academic use only, and no dataset audio is included in this repository. If you use this code or the weights, please cite the dataset as its authors ask:

> Z. Rafii, A. Liutkus, F.-R. Stöter, S. I. Mimilakis, and R. Bittner, "MUSDB18-HQ - an uncompressed version of MUSDB18," Aug. 2019. doi: [10.5281/zenodo.3338373](https://doi.org/10.5281/zenodo.3338373)

```bibtex
@misc{musdb18-hq,
  author       = {Rafii, Zafar and
                  Liutkus, Antoine and
                  Stöter, Fabian-Robert and
                  Mimilakis, Stylianos Ioannis and
                  Bittner, Rachel},
  title        = {MUSDB18-HQ - an uncompressed version of MUSDB18},
  month        = aug,
  year         = 2019,
  doi          = {10.5281/zenodo.3338373},
  url          = {https://doi.org/10.5281/zenodo.3338373}
}
```
