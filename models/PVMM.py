"""PVMM (PV-MM-Diffusion, Huang et al., Applied Energy 413 (2026) 127816) for SIRTA 2x8 windows.

Model wrapper: builds the coupled U-Net (PVMM_utils/pvmm_net.py) and the conditional diffusion
(PVMM_utils/pvmm_diffusion.py), runs training steps with AdamW + EMA, and saves checkpoints as

    <Main_logging_path>/<folder>/<version>/checkpoints/checkpoint-step%07d.pth
                                           /stats/Train.csv

Every value without a PVMM source is an MM-Diffusion default (PORTING_NOTES.md, "Values the paper
does not state").
"""
import copy
import csv
import datetime as dt
import hashlib
import os
import random

import numpy as np
import torch
import yaml

from .PVMM_utils import pvmm_diffusion as D
from .PVMM_utils.pvmm_net import build_net, count_params


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def folder_name(cfg):
    t = cfg["Training"]
    n = cfg["PVMM"]["Network"]
    return "PVMM_B%dlr%s-C%d-T%d-%s" % (t["batch_size"], ("%.1E" % t["learning_rate"]).replace(".", "p"),
                                         n["model_channels"], cfg["PVMM"]["Diffusion"]["steps"], cfg["Data"]["split_tag"])


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Model:
    """Random sources, all saved in every checkpoint so a resumed run continues bit-for-bit:
    window order (g_data), timesteps (g_t), placeholder modes (g_mode): dedicated CPU generators;
    q_sample noise and dropout: global CUDA RNG; cross-attention window shift: global CPU RNG
    (pvmm_net.ShiftRNG); plus numpy and Python `random` for completeness."""

    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        t = cfg["Training"]
        seed = int(t["seed"])
        torch.manual_seed(seed)                                    # initial weights + global CPU RNG
        torch.cuda.manual_seed_all(seed)
        net_cfg = {k: (tuple(v) if k == "channel_mult" else v) for k, v in cfg["PVMM"]["Network"].items()}
        self.net = build_net(**net_cfg).to(device)
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)
        self.diffusion = D.make_diffusion(cfg["PVMM"]["Diffusion"]["steps"])
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
        self.ema_rate = t["ema_rate"]
        self.bf16 = t["precision"] == "bf16"
        self.batch_size = int(t["batch_size"])
        self.g_data = torch.Generator().manual_seed(seed + 1)
        self.g_t = torch.Generator().manual_seed(seed + 2)
        self.g_mode = torch.Generator().manual_seed(seed + 3)
        self.step = 0
        self.num_param = count_params(self.net)

    def train_step(self, store, train_idx):
        """One optimisation step: B windows drawn uniformly with replacement from train_idx,
        modes p = 1/3 each (Eq. 12), t ~ U{0..999} [MM uniform sampler]."""
        self.net.train()
        b = self.batch_size
        ws = train_idx[torch.randint(0, len(train_idx), (b,), generator=self.g_data).numpy()]
        video0, pv0, _ = store.batch(ws, self.device)
        modes = D.draw_modes(b, self.g_mode, self.device)
        t = torch.randint(0, self.diffusion.num_timesteps, (b,), generator=self.g_t).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            out = D.training_loss(self.net, self.diffusion, video0, pv0, t, modes)
        loss = out["loss"].mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        with torch.no_grad():                                  # MM-Diffusion nn.update_ema
            for pe, p in zip(self.ema.parameters(), self.net.parameters()):
                pe.mul_(self.ema_rate).add_(p.detach(), alpha=1 - self.ema_rate)
        self.step += 1
        return {k: float(v.mean()) for k, v in out.items()}

    def rng_state(self):
        return dict(torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state_all(),
                    g_data=self.g_data.get_state(), g_t=self.g_t.get_state(), g_mode=self.g_mode.get_state(),
                    numpy=np.random.get_state(), python=random.getstate())

    def set_rng_state(self, s):
        torch.set_rng_state(s["torch_cpu"])
        torch.cuda.set_rng_state_all(s["torch_cuda"])
        self.g_data.set_state(s["g_data"])
        self.g_t.set_state(s["g_t"])
        self.g_mode.set_state(s["g_mode"])
        np.random.set_state(s["numpy"])
        random.setstate(s["python"])

    def state(self):
        return dict(step=self.step, net=self.net.state_dict(), ema=self.ema.state_dict(),
                    opt=self.opt.state_dict(), rng=self.rng_state(), cfg=self.cfg)

    def save(self, ckpt_dir):
        os.makedirs(ckpt_dir, exist_ok=True)
        path = os.path.join(ckpt_dir, "checkpoint-step%07d.pth" % self.step)
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists; checkpoints are never overwritten")
        torch.save(self.state(), path)
        return path

    def load(self, path, weights_only_ema=False):
        # map to CPU: RNG states must stay CPU ByteTensors; weights and optimizer state are moved to the
        # parameters' device by load_state_dict
        s = torch.load(path, map_location="cpu", weights_only=False)
        self.net.load_state_dict(s["net"])
        self.ema.load_state_dict(s["ema"])
        if not weights_only_ema:
            self.opt.load_state_dict(s["opt"])
            self.set_rng_state(s["rng"])
        self.step = s["step"]
        return s


def new_run_dirs(cfg, version=None):
    version = version or dt.datetime.now().strftime("D%dM%mY%y_H%HM%M") + "_" + cfg.get("Note", "")
    run = os.path.join(cfg["Main_logging_path"], folder_name(cfg), version.rstrip("_"))
    dirs = dict(run=run, ckpt=os.path.join(run, "checkpoints"), stats=os.path.join(run, "stats"))
    return dirs


class TrainLog:
    def __init__(self, stats_dir):
        os.makedirs(stats_dir, exist_ok=True)
        self.path = os.path.join(stats_dir, "Train.csv")
        self.new = not os.path.exists(self.path)

    def write(self, row):
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if self.new:
                w.writeheader()
                self.new = False
            w.writerow(row)
