import json, glob, os, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # run from the project folder
split = json.load(open("runs/full/split.json"))
for group in ("train", "valid"):
    samples, clips, active = 0, 0, 0
    for name in split[group]:
        arr = np.load(glob.glob(f"cache/{glob.escape(name)}-*-16k-v1.npy")[0], mmap_mode="r")
        n = arr.shape[1]
        samples += n
        clips += n // 64000
        if group == "valid":
            for t in range(0, n - 64000 + 1, 64000):
                active += float((arr[1, t:t+64000] ** 2).mean()) >= 1e-6
    print(group, len(split[group]), "songs", round(samples / 16000 / 3600, 2), "hours", clips, "clips", active, "active")