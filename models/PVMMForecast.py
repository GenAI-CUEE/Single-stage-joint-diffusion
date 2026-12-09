"""
PV-MM-Diffusion (Huang et al., Applied Energy 413 (2026) 127816), released SIRTA checkpoint, run
through main.py like Xiong: inference only (Training.is_train must be False).

The network, diffusion and sampler are the vendored, unchanged code in models/PVMM.py and
models/PVMM_utils/ (PV-MM-Diffusion repository, see models/PVMM_utils/NOTICE). This file is the
only glue:

  __init__    builds PVMM.Model from the checkpoint's own cfg and loads its EMA weights (as
              PV-MM's examples/load_model.py load_pvmm does); builds the same frozen U-Net
              regressor that Xiong, SkyGPT and the joint model are read with.
  evaluation  no training or validation pass exists for a released checkpoint; returns an empty
              record so exp_valid.infer() can continue to forecast().
  forecast    for every window of the test subset (PVMM.Network.subset_indices): inputs from
              this repo's SeqDataset_SIRTA (8 past frames, 8 past GHI, clear-sky GHI of all 16
              times), then PV-MM's forecast() (a copy of examples/load_model.py forecast(): DPM-Solver++
              single-step, steps/order/skip_type from the checkpoint cfg, bf16), n_ensemble members,
              seed_id = instance_id(first future frame), the denoiser run in microbatches of
              PVMM.Network.microbatch (as PV-MM's eval/sample.py memory_options()).
              Writes <ckpt_path>/pvmm_forecast_stats.npz:
                S [N,M,8] float32      PV-MM's own GHI forecast (its PV output), W/m^2
                GT [N,8], subset_indices [N], keys [N], seed_id [N]
                ens_ghi [N,M,8]        the generated frames read by the frozen U-Net regressor
                k_origin [N], iclr_y [N,8]   for the SPM baseline (as Xiong's npz)
              and <ckpt_path>/pvmm_forecast_frames.npy uint8 [N,M,8,3,64,64].

              PVMM.Network.max_windows (optional) keeps only the first N windows of the subset (a quick
              check; the npz then has N rows).

Config: configs/2023/PVMM_SIRTA16x15.yaml. Needs einops (env diffusers_pvmm = diffusers + einops==0.8.2);
main.py imports this module only inside its PVMM branch, so other networks do not need einops.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # as PV-MM's examples/load_model.py

import numpy as np
import torch
import torch.nn as nn
from termcolor import colored
from tqdm import tqdm

from models import PVMM
from models.PVMM_utils import pvmm_diffusion as D
from models.PVMM_utils.pvmm_data import CTX, FUT, instance_id, pv_decode, pv_encode
from models.common.unet_regressor import Model as Unet_regressor


@torch.no_grad()
def pvmm_forecast(net, diffusion, cfg, frames, ghi, iclr, samples=10, seed_id=0, device="cuda"):
    """Copy of PV-MM-Diffusion examples/load_model.py forecast() (commit 9ca5b35).
    frames uint8 (8,64,64,3); ghi (8,); iclr (16,) -> ghi_fc (samples,8) W/m^2, frames_fc uint8 (samples,8,64,64,3)."""
    assert samples >= 2, "the vendored DPM-Solver needs a batch of at least 2"
    frames, ghi, iclr = np.asarray(frames), np.asarray(ghi, np.float64), np.asarray(iclr, np.float64)
    assert frames.shape == (CTX, 64, 64, 3) and ghi.shape == (CTX,) and iclr.shape == (CTX + FUT,)
    video = np.zeros((CTX + FUT, 64, 64, 3), np.float32)
    video[:CTX] = frames.astype(np.float32) / 127.5 - 1.0
    pv = np.zeros(CTX + FUT, np.float32)
    pv[:CTX] = pv_encode(ghi, iclr[:CTX])
    video = torch.from_numpy(video.transpose(0, 3, 1, 2).copy())[None].repeat(samples, 1, 1, 1, 1).to(device)
    pv = torch.from_numpy(pv)[None, None].repeat(samples, 1, 1).to(device)
    s = cfg["PVMM"]["Sampler"]
    solver = D.ContextDPMSolver(D.AutocastNet(net, bf16=True), diffusion, video, pv)
    x_T = D.initial_noise([seed_id] * samples, list(range(samples)), device)
    x = solver.sample_singlestep(x_T, steps=s["steps"], order=s["order"], skip_type=s["skip_type"])
    pv_fc = x["audio"][:, 0, CTX:].float().cpu().numpy()
    ghi_fc = pv_decode(pv_fc, iclr[CTX:])
    frames_fc = ((x["video"][:, CTX:].float().clamp(-1, 1) + 1) * 127.5).round().byte()
    return ghi_fc, frames_fc.permute(0, 1, 3, 4, 2).cpu().numpy()


def _microbatched(mb):
    """AutocastNet whose forward runs the denoiser in chunks of mb samples (PV-MM eval/sample.py memory_options())."""
    base = D.AutocastNet

    class MB(base):
        def forward(self, video, audio, t, **k):
            if mb and video.shape[0] > mb:
                parts = [super(MB, self).forward(video[i:i + mb], audio[i:i + mb], t[i:i + mb], **k)
                         for i in range(0, video.shape[0], mb)]
                return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
            return super(MB, self).forward(video, audio, t, **k)
    return MB


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        assert not configs["Training"]["is_train"], "PVMM runs the released checkpoint only (Training.is_train: False)"
        self.is_train = False
        self.which_model = "PVMM"
        dev = "cuda:%d" % configs["Training"]["gpu_id"]
        self.device = torch.device(dev if torch.cuda.is_available() else "cpu")
        net_cfg = configs["PVMM"]["Network"]
        self.pvmm_ckpt = net_cfg["checkpoint"]
        ck = torch.load(self.pvmm_ckpt, map_location="cpu", weights_only=False)   # holds numpy RNG state: trusted file only
        self.pvmm_cfg, self.pvmm_step = ck["cfg"], int(ck["step"])
        pv = PVMM.Model(self.pvmm_cfg, self.device)
        pv.net.load_state_dict(ck[net_cfg.get("weights", "ema")])
        self.model = pv.net.eval().requires_grad_(False)
        self.diffusion = pv.diffusion
        self.num_param = sum(p.numel() for p in self.model.parameters())
        del ck

        configs["Regressor"]["image_resize"] = configs["ImageSequence"]["image_resize"]
        self.regressor = Unet_regressor(configs["Regressor"])
        self.regressor.model.load_state_dict(
            torch.load(configs["Regressor"]["ckpt_path"], map_location=self.device, weights_only=False)["state_dict"])
        self.regressor.model.eval()
        print("[PVMM] checkpoint %s (step %d, %s weights), Num. params = %d"
              % (self.pvmm_ckpt, self.pvmm_step, net_cfg.get("weights", "ema"), self.num_param))
        print("[PVMM] sampler %s" % self.pvmm_cfg["PVMM"]["Sampler"])

    def evaluation(self, dataset, config, epoch, mode="valid"):
        """No validation pass for a released checkpoint; forecast() is the test-set path."""
        return {"samples_list": []}

    def _subset(self, config, n):
        idx_file = config["PVMM"]["Network"].get("subset_indices", None)
        if not idx_file:
            return np.arange(n)
        path = idx_file if os.path.isabs(idx_file) else os.path.join(config["Main_logging_path"], idx_file)
        chosen = np.load(path)
        print(colored("[PVMM] scoring the %d samples from %s" % (len(chosen), path), "cyan"))
        return chosen

    def _regress(self, frames_u8):
        """uint8 [..., 3, 64, 64] -> frozen-regressor GHI [...], frames fed as float in [0, 255]."""
        x = torch.from_numpy(np.ascontiguousarray(frames_u8)).float().reshape(-1, 3, 64, 64).to(self.device)
        with torch.no_grad():
            g = self.regressor(x)
        return g.float().cpu().numpy().reshape(frames_u8.shape[:-3])

    def forecast(self, dataset, config, epoch, mode="test"):
        net = config["PVMM"]["Network"]
        M, mb = int(net.get("n_ensemble", 10)), int(net.get("microbatch", 5))
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        ds = dataset(config, torch.device("cpu"), mode=mode, attribute_list=["label", "feature", "image"])
        chosen = self._subset(config, len(ds))
        if net.get("max_windows", None):
            chosen = chosen[:int(net["max_windows"])]
            print(colored("[PVMM] max_windows: first %d windows of the subset only" % len(chosen), "yellow"))
        N = len(chosen)
        S = np.zeros((N, M, FUT), np.float32); ENS = np.zeros((N, M, FUT), np.float32)
        GT = np.zeros((N, FUT), np.float64); KO = np.zeros(N); ICY = np.zeros((N, FUT))
        FR = np.zeros((N, M, FUT, 3, 64, 64), np.uint8); keys, seeds = [], []
        orig = D.AutocastNet
        D.AutocastNet = _microbatched(mb)
        try:
            for p, di in enumerate(tqdm(chosen)):
                it = ds[int(di)]
                h, mi, d, mo, y = [int(v) for v in np.asarray(it["ref_y"])[0]]
                key = "%04d-%02d-%02d %02d:%02d:00" % (y, mo, d, h, mi)
                frames = np.asarray(it["image_x"]).transpose(0, 2, 3, 1)
                ghi = np.asarray(it["label_x"], np.float64)[:, 0]
                iclr = np.concatenate([np.asarray(it["feature_x"], np.float64)[:, 3], np.asarray(it["feature_y"], np.float64)[:, 3]])
                sid = instance_id(key)
                g, f = pvmm_forecast(self.model, self.diffusion, self.pvmm_cfg, frames, ghi, iclr, samples=M, seed_id=sid, device=self.device)
                S[p] = g; FR[p] = f.transpose(0, 1, 4, 2, 3); ENS[p] = self._regress(FR[p])
                GT[p] = np.asarray(it["label_y"], np.float64)[:, 0]
                ICY[p] = np.clip(iclr[CTX:], 1.0, None); KO[p] = np.float32(ghi[-1]) / np.float32(max(iclr[CTX - 1], 1.0))   # float32 division, as the other models' k_origin (eval/check_synthetic.py compares them bit for bit)
                keys.append(key); seeds.append(sid)
        finally:
            D.AutocastNet = orig
        spm = KO[:, None] * ICY
        pt = S.mean(1).astype(np.float64)
        rmse = float(np.sqrt(((pt - GT) ** 2).mean())); rmse_spm = float(np.sqrt(((spm - GT) ** 2).mean()))
        result = {"samples_list": [], "GHI[RMSE]": rmse, "GHI[FS]": 1.0 - rmse / rmse_spm,
                  "REG[RMSE]": float(np.sqrt(((ENS.astype(np.float64) - GT[:, None]) ** 2).mean())), "N": N}
        if mode == "test":
            npz_file = os.path.join(config["ckpt_path"], "pvmm_forecast_stats.npz")
            np.savez_compressed(npz_file, S=S, GT=GT.astype(np.float32), subset_indices=np.asarray(chosen, np.int64),
                                keys=np.array(keys), seed_id=np.array(seeds, np.int64), ens_ghi=ENS,
                                k_origin=KO.astype(np.float32), iclr_y=ICY.astype(np.float32), checkpoint=str(self.pvmm_ckpt), step=self.pvmm_step,
                                arm="pvmm", n_ensemble=M, microbatch=mb)
            np.save(os.path.join(config["ckpt_path"], "pvmm_forecast_frames.npy"), FR)
            print("[PVMM forecast-eval] saved -> %s  ([%d,%d,%d]); RMSE %.2f FS %+.3f" % (npz_file, N, M, FUT, rmse, result["GHI[FS]"]))
        return result
