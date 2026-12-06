"""Batch bass extractor with a small window (the source of BassExtractor.exe).

Finds every .mp3, .flac and .wav file in a folder (by default the folder the program sits in, not its
subfolders), asks which tracks to write, and runs the final model on each file:

  <name>_bass.wav      the estimated bass, mono, at the file's own sample rate (24-bit)
  <name>_no_bass.wav   the original minus the estimated bass, same rate and channels (32-bit float)

Outputs go to a "bass_extraction" subfolder; existing outputs are skipped, never overwritten.
The model is the final system of the report: three U-Nets averaged, gate -40 dB, gain +4.7 dB.

  python batch_extract.py                         # open the window
  python batch_extract.py --tracks bass no_bass   # no window: process the folder and exit
  python batch_extract.py --export-models models  # after retraining: slim weights from runs/final

The weights are in models/ (combo_s42.pt, combo_s7.pt, combo_s123.pt: the averaged weights and config
of each final checkpoint); the .exe bundles them.
"""
import argparse
import queue
import sys
import threading
import traceback
from pathlib import Path

import torch

from extract import at_original_rate, estimate_bass, write
from model import load_separator

EXTENSIONS = {".mp3", ".flac", ".wav"}
OUTPUT_FOLDER = "bass_extraction"
SEEDS = (42, 7, 123)
GATE_DB = -40.0
GAIN_DB = 4.7
HERE = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
CHECKPOINTS = HERE / "dev" / "runs" / "final"   # training checkpoints of the final models (local only)


def weight_files():
    """The final weights: bundled inside the .exe, or in models/ next to this file."""
    folder = Path(getattr(sys, "_MEIPASS", HERE)) / "models"
    files = [folder / f"combo_s{seed}.pt" for seed in SEEDS]
    if not all(f.exists() for f in files):
        raise FileNotFoundError(f"Model weights not found: expected {folder / 'combo_s{42,7,123}.pt'}")
    return files


def export_models(target):
    """Keep only the averaged weights and the config of each final checkpoint (about 33 MB each)."""
    target.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        state = torch.load(CHECKPOINTS / f"combo_s{seed}" / "last.pt", map_location="cpu",
                           weights_only=True)
        torch.save(dict(config=state["config"], model=state["model"]), target / f"combo_s{seed}.pt")
        print(f"Saved {target / f'combo_s{seed}.pt'}")


def audio_files(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS
                  and not p.stem.endswith(("_bass", "_no_bass")))


def load_system(device):
    return load_separator(weight_files(), device, GATE_DB)


def process(model, path, out_dir, want_bass, want_backing, device):
    """Returns the list of files written for one song."""
    targets = {}
    if want_bass:
        targets["bass"] = out_dir / f"{path.stem}_bass.wav"
    if want_backing:
        targets["no_bass"] = out_dir / f"{path.stem}_no_bass.wav"
    targets = {k: v for k, v in targets.items() if not v.exists()}
    if not targets:
        return []
    lifted, full, rate = at_original_rate(path, estimate_bass(model, path, device, GAIN_DB))
    if "bass" in targets:
        write(targets["bass"], lifted, rate)
    if "no_bass" in targets:
        write(targets["no_bass"], full - lifted[None], rate, subtype="FLOAT")
    return list(targets.values())


def run_without_window(folder, want_bass, want_backing):
    """Returns 1 if any file failed. Errors go to bass_extraction/errors.txt (the .exe has no console)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, out_dir, failed = load_system(device), folder / OUTPUT_FOLDER, []
    for path in audio_files(folder):
        try:
            process(model, path, out_dir, want_bass, want_backing, device)
        except Exception as error:
            failed.append(f"{path.name}: {error}")
    if failed:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "errors.txt").write_text("\n".join(failed), encoding="utf8")
    return 1 if failed else 0


class App:
    def __init__(self, folder):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.root = tk.Tk()
        self.root.title("Bass Extractor")
        self.root.resizable(False, False)
        self.folder = folder
        frame = ttk.Frame(self.root, padding=14)
        frame.grid()
        self.folder_label = ttk.Label(frame, wraplength=420)
        self.folder_label.grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Button(frame, text="Change folder...", command=self.choose).grid(row=1, column=0, sticky="w", pady=(4, 10))
        ttk.Label(frame, text="Tracks to create for each file:").grid(row=2, column=0, columnspan=2, sticky="w")
        self.want_bass, self.want_backing = tk.BooleanVar(value=True), tk.BooleanVar(value=False)
        ttk.Checkbutton(frame, text="Bass track  (name_bass.wav)", variable=self.want_bass,
                        command=self.refresh).grid(row=3, column=0, columnspan=2, sticky="w", padx=10)
        ttk.Checkbutton(frame, text="No-bass track  (name_no_bass.wav)", variable=self.want_backing,
                        command=self.refresh).grid(row=4, column=0, columnspan=2, sticky="w", padx=10)
        self.progress = ttk.Progressbar(frame, length=420, mode="determinate")
        self.progress.grid(row=5, column=0, columnspan=2, pady=(12, 4))
        self.status = ttk.Label(frame, text="", wraplength=420)
        self.status.grid(row=6, column=0, columnspan=2, sticky="w")
        buttons = ttk.Frame(frame)
        buttons.grid(row=7, column=0, columnspan=2, sticky="e", pady=(10, 0))
        self.start_button = ttk.Button(buttons, text="Start", command=self.start)
        self.start_button.grid(row=0, column=0, padx=4)
        self.close_button = ttk.Button(buttons, text="Close", command=self.root.destroy)
        self.close_button.grid(row=0, column=1)
        self.running = False
        self.refresh()

    def choose(self):
        from tkinter import filedialog
        chosen = filedialog.askdirectory(initialdir=self.folder, title="Folder with music files")
        if chosen:
            self.folder = Path(chosen)
            self.refresh()

    def refresh(self):
        self.files = audio_files(self.folder)
        self.folder_label.config(text=f"Folder: {self.folder}\n{len(self.files)} audio file(s) found "
                                      "(.mp3, .flac, .wav)")
        ready = self.files and (self.want_bass.get() or self.want_backing.get()) and not self.running
        self.start_button.state(["!disabled"] if ready else ["disabled"])

    def set_status(self, text, value=None):
        """Called from the worker thread: Tk is only touched by the main thread, via poll()."""
        self.messages.put(("status", text, value))

    def poll(self):
        while not self.messages.empty():
            kind, *payload = self.messages.get()
            if kind == "status":
                text, value = payload
                self.status.config(text=text)
                if value is not None:
                    self.progress["value"] = value
            else:
                self.finish(*payload)
                return
        self.root.after(100, self.poll)

    def start(self):
        self.running = True
        self.refresh()
        self.close_button.state(["disabled"])
        self.progress["maximum"] = len(self.files)
        self.messages = queue.Queue()
        threading.Thread(target=self.work, args=(list(self.files), self.want_bass.get(), self.want_backing.get()),
                         daemon=True).start()
        self.root.after(100, self.poll)

    def work(self, files, want_bass, want_backing):
        written, failed = 0, []
        out_dir = self.folder / OUTPUT_FOLDER
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.set_status(f"Loading the model ({device})...", 0)
            model = load_system(device)
            for i, path in enumerate(files):
                self.set_status(f"[{i + 1}/{len(files)}] {path.name}", i)
                try:
                    written += len(process(model, path, out_dir, want_bass, want_backing, device))
                except Exception as error:  # keep going with the other files
                    failed.append(f"{path.name}: {error}")
        except Exception:
            failed.append(traceback.format_exc(limit=2))
        self.messages.put(("done", len(files), written, failed, out_dir))

    def finish(self, total, written, failed, out_dir):
        from tkinter import messagebox
        self.running = False
        self.progress["value"] = total
        self.close_button.state(["!disabled"])
        self.status.config(text=f"Done: {written} file(s) written to {out_dir}")
        self.refresh()
        message = f"{written} file(s) written to\n{out_dir}"
        if failed:
            message += f"\n\nFailed ({len(failed)}):\n" + "\n".join(failed[:10])
            messagebox.showwarning("Bass Extractor", message)
        else:
            messagebox.showinfo("Bass Extractor", message)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", type=Path, default=HERE, help="Folder with the music files")
    p.add_argument("--tracks", nargs="+", choices=("bass", "no_bass"),
                   help="Skip the window: write these tracks for every file, then exit (exit code 1 if any file failed)")
    p.add_argument("--export-models", type=Path, metavar="DIR", help="Write slim weights for the .exe and exit")
    args = p.parse_args()
    if args.export_models:
        export_models(args.export_models)
        return
    if args.tracks:
        sys.exit(run_without_window(args.folder.resolve(), "bass" in args.tracks, "no_bass" in args.tracks))
    App(args.folder.resolve()).root.mainloop()


if __name__ == "__main__":
    main()
