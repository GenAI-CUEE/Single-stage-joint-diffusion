"""PVMM data: windows from the frame store written by dataloader/build_cache.py.

Image  x = uint8 / 127.5 - 1 (MM-Diffusion multimodal_datasets.py:191), (16, 3, 64, 64).
PV     k_f = clip(I / max(Iclr, 50), 0, 2); network value x = k_f - 1 in [-1, 1], (1, 16).
       Reconstruction  I_hat = (clip(x, -1, 1) + 1) * max(Iclr, 50)  with Iclr of the TARGET time:
       this uses the future clear-sky irradiance, which is known in advance (PORTING_NOTES.md, "PV target").
"""
import os

import numpy as np
import torch

K_FLOOR, K_MAX = 50.0, 2.0
CTX, FUT = 8, 8
FRAMES = CTX + FUT


def pv_encode(I, Iclr):
    return np.clip(np.asarray(I, np.float64) / np.maximum(np.asarray(Iclr, np.float64), K_FLOOR), 0.0, K_MAX) - 1.0


def pv_decode(x, Iclr):
    return (np.clip(np.asarray(x, np.float64), -1.0, 1.0) + 1.0) * np.maximum(np.asarray(Iclr, np.float64), K_FLOOR)


def instance_id(key):
    """Stable integer id of a window: minutes from 2023-01-01 00:00 (local) to its first future frame."""
    t = np.datetime64(key.replace(" ", "T"), "m")
    return int((t - np.datetime64("2023-01-01T00:00", "m")).astype(np.int64))


class WindowStore:
    def __init__(self, cache_dir, in_ram=False):
        # in_ram: read the whole 1.54 GB frame store once (0.5 s) instead of memory-mapping it
        self.frames = np.load(os.path.join(cache_dir, "frames_uint8.npy"), mmap_mode=None if in_ram else "r")
        m = np.load(os.path.join(cache_dir, "frames_meta.npz"), allow_pickle=False)
        self.dt, self.I, self.Iclr = m["datetime"], m["I"], m["Iclr"]
        w = np.load(os.path.join(cache_dir, "windows.npz"), allow_pickle=False)
        self.start, self.key = w["start"], w["key"]
        self.flags = {k: w[k] for k in w.files if k.startswith("in_")}
        self.pos = {k: i for i, k in enumerate(self.key)}

    def indices(self, split=None, keys=None):
        if keys is not None:
            return np.array([self.pos[k] for k in keys], dtype=np.int64)
        return np.flatnonzero(self.flags[f"in_{split}"])

    def window(self, w):
        """Raw arrays of window w (index into the window table)."""
        s = int(self.start[w])
        sl = slice(s, s + FRAMES)
        return dict(frames=np.asarray(self.frames[sl]), I=self.I[sl].copy(), Iclr=self.Iclr[sl].copy(),
                    datetime=self.dt[sl].copy(), key=str(self.key[w]))

    def batch(self, ws, device="cpu"):
        """Network tensors for windows ws: video (B,16,3,64,64), pv (B,1,16), both float32 in [-1, 1]."""
        raw = [self.window(w) for w in ws]
        v = np.stack([r["frames"] for r in raw]).astype(np.float32) / 127.5 - 1.0          # B,16,64,64,3
        video = torch.from_numpy(np.ascontiguousarray(v.transpose(0, 1, 4, 2, 3))).to(device)
        pv = torch.from_numpy(np.stack([pv_encode(r["I"], r["Iclr"]) for r in raw]).astype(np.float32))[:, None, :]
        return video, pv.to(device), raw
