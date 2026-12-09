"""PVMM conditional diffusion on top of the vendored MM-Diffusion GaussianDiffusion and DPM-Solver++.

Conditioning (PVMM Alg. 1 p. 4, Alg. 2 p. 7): frames 0-7 of BOTH modalities are clean values during
training and at every sampler step; noise and loss only on frames 8-15. MM-Diffusion is unconditional
(it noises everything, multimodal_gaussian_diffusion.py:1138-1139), so masking is new code here.

Placeholder (PVMM §2.5 p. 6, Eq. 12 p. 7): per training sample, mode with p = 1/3 each
  MODE_BOTH     (SI PV -> SI PV)  both histories kept
  MODE_IMG_ONLY (SI -> SI PV)     PV history replaced by a zero tensor
  MODE_PV_ONLY  (PV -> PV)        image history replaced by a zero tensor; image loss term dropped
"Zero" is the literal zero tensor in network input space. Known limitation (PORTING_NOTES.md,
"Empty-frame placeholder"): 0 is a valid value there (mid-grey image; k_f = 1, clear sky), not a
"missing" marker.

Sampler: DPM-Solver++ (data prediction), SINGLE-STEP, `steps` = network evaluations (NFE, the
DPM-Solver `steps` argument; the paper uses 60, the released configuration 50), order 3 and logSNR
spacing as in MM-Diffusion's own singlestep call (py_scripts/multimodal_sample_sr.py:127-130).
Context is re-imposed (clean) on every network input, on every x0 prediction, and after every update.
"""
import numpy as np
import torch

from . import mm_gd, mm_dpm
from .pvmm_net import CTX, FRAMES, SHIFT_RNG

MODE_BOTH, MODE_IMG_ONLY, MODE_PV_ONLY = 0, 1, 2
MODE_NAMES = {MODE_BOTH: "SI PV -> SI PV", MODE_IMG_ONLY: "SI -> SI PV", MODE_PV_ONLY: "PV -> PV"}
SAMPLER = dict(name="dpm_solver++", method="singlestep", steps="from config PVMM.Sampler.steps", order=3, skip_type="logSNR",
               predict_x0=True, video_thresholding="dynamic p=0.995, scale from x0 with the clean context imposed",
               pv_clamp=[-1.0, 1.0],
               shift_seed_base=777, noise_seed="seed_base + instance_id * 1000 + sample_index",
               batch_layout="10 samples of one instance per batch, sample_index block 10b..10b+9")
NOISE_SEED_BASE = 20261005


def make_diffusion(steps=1000):
    betas = mm_gd.get_named_beta_schedule("linear", steps)        # beta 1e-4 .. 0.02 (:26-33)
    return mm_gd.GaussianDiffusion(betas=betas, model_mean_type=mm_gd.ModelMeanType.EPSILON,
                                   model_var_type=mm_gd.ModelVarType.FIXED_LARGE,
                                   loss_type=mm_gd.LossType.MSE, rescale_timesteps=False)


def future_masks(device):
    """1 on future frames 8-15, 0 on history 0-7: video (1,16,1,1,1), pv (1,1,16)."""
    m = (torch.arange(FRAMES, device=device) >= CTX).float()
    return m.view(1, FRAMES, 1, 1, 1), m.view(1, 1, FRAMES)


def draw_modes(n, generator=None, device="cpu"):
    return torch.randint(0, 3, (n,), generator=generator).to(device)


def apply_placeholder(video, pv, modes):
    """Zero the history of the dropped modality per sample. Returns new tensors."""
    video, pv = video.clone(), pv.clone()
    video[modes == MODE_PV_ONLY, :CTX] = 0.0
    pv[modes == MODE_IMG_ONLY, :, :CTX] = 0.0
    return video, pv


def impose(x, ctx_video, ctx_pv):
    """Overwrite history frames with their clean (placeholder-applied) values."""
    v, a = x["video"].clone(), x["audio"].clone()
    v[:, :CTX] = ctx_video[:, :CTX]
    a[:, :, :CTX] = ctx_pv[:, :, :CTX]
    return {"video": v, "audio": a}


def noised_inputs(diffusion, video0, pv0, t, noise_v, noise_p):
    """x_t on future frames, clean x_0 on history (both modalities)."""
    mv, mp = future_masks(video0.device)
    vt = mv * diffusion.q_sample(video0, t, noise=noise_v) + (1 - mv) * video0
    pt = mp * diffusion.q_sample(pv0, t, noise=noise_p) + (1 - mp) * pv0
    return vt, pt


def masked_mse(pred, target, mask):
    """Per-sample MSE over masked (future) elements only."""
    m = mask.expand_as(pred)
    dims = tuple(range(1, pred.dim()))
    return ((pred - target) ** 2 * m).sum(dims) / m.sum(dims)


def training_loss(net, diffusion, video0, pv0, t, modes, noise_v=None, noise_p=None, pred_hook=None):
    """PVMM Eq. 9/12: L = L_S + L_P on future frames; L_S dropped in PV-only mode. Returns dict of (B,)."""
    video0, pv0 = apply_placeholder(video0, pv0, modes)
    noise_v = torch.randn_like(video0) if noise_v is None else noise_v
    noise_p = torch.randn_like(pv0) if noise_p is None else noise_p
    vt, pt = noised_inputs(diffusion, video0, pv0, t, noise_v, noise_p)
    eps_v, eps_p = net(vt, pt, t)
    if pred_hook is not None:                      # tests: perturb predictions before the loss
        eps_v, eps_p = pred_hook(eps_v, eps_p)
    mv, mp = future_masks(video0.device)
    l_s = masked_mse(eps_v.float(), noise_v, mv)
    l_p = masked_mse(eps_p.float(), noise_p, mp)
    l_s = l_s * (modes != MODE_PV_ONLY).float()
    return {"loss": l_s + l_p, "loss_image": l_s, "loss_pv": l_p}


# ------------------------------------------------------------------------------- DDPM sampler
@torch.no_grad()
def ddpm_sample(model, diffusion, ctx_video, ctx_pv, x_T, clip_denoised=True, step_hook=None):
    """Ancestral DDPM over all 1,000 steps (vendored p_sample), history re-imposed after every step."""
    x = impose(x_T, ctx_video, ctx_pv)
    b = ctx_video.shape[0]
    for i in reversed(range(diffusion.num_timesteps)):
        t = torch.full((b,), i, device=ctx_video.device, dtype=torch.long)
        x = impose(diffusion.p_sample(model, x, t, clip_denoised=clip_denoised)["sample"], ctx_video, ctx_pv)
        if step_hook is not None:
            step_hook(x)
    return x


# ------------------------------------------------------------------------- DPM-Solver++ sampler
class ContextDPMSolver(mm_dpm.DPM_Solver):        # imported as multimodal_DPM_Solver in py_scripts/multimodal_sample_sr.py
    """Vendored multimodal DPM-Solver++ with clean history on every network input and x0 prediction,
    per-evaluation window-shift seeds, dynamic thresholding on video, plain clamp on PV."""

    def __init__(self, model, diffusion, ctx_video, ctx_pv, video_thresholding=True, shift_seed_base=777):
        betas = torch.tensor(diffusion.betas, dtype=torch.float32)
        super().__init__(model=model, betas=betas, predict_x0=True, thresholding=False)
        self.ctx_video, self.ctx_pv = ctx_video, ctx_pv
        self.video_thresholding = video_thresholding
        self.shift_seed_base = shift_seed_base
        self.nfe = 0

    def data_prediction_fn(self, x, t):
        x = impose(x, self.ctx_video, self.ctx_pv)
        SHIFT_RNG.gen = torch.Generator().manual_seed(self.shift_seed_base + self.nfe)
        try:
            noise = self.noise_prediction_fn(x, t)
        finally:
            SHIFT_RNG.gen = None
        self.nfe += 1
        ns = self.noise_schedule
        alpha_t, sigma_t = ns.marginal_alpha(t), ns.marginal_std(t)
        v_x0 = (x["video"] - mm_dpm.expand_dims(sigma_t, 5) * noise["video"].float()) / mm_dpm.expand_dims(alpha_t, 5)
        a_x0 = (x["audio"] - mm_dpm.expand_dims(sigma_t, 3) * noise["audio"].float()) / mm_dpm.expand_dims(alpha_t, 3)
        # the history positions of x0 are known (clean context) and the network is never trained there (masked loss),
        # so impose them BEFORE the threshold scale is computed; otherwise their untrained values (up to ~160) set s
        # and shrink the future frames towards grey (PORTING_NOTES.md, "Sampler")
        x0 = impose({"video": v_x0, "audio": a_x0}, self.ctx_video, self.ctx_pv)
        v_x0, a_x0 = x0["video"], x0["audio"]
        if self.video_thresholding:                # vendored dynamic thresholding (:431-434), video only
            p = 0.995
            s = torch.quantile(torch.abs(v_x0).reshape((v_x0.shape[0], -1)), p, dim=1)
            s = mm_dpm.expand_dims(torch.maximum(s, torch.ones_like(s)), 5)
            v_x0 = torch.clamp(v_x0, -s, s) / s
        a_x0 = torch.clamp(a_x0, -1.0, 1.0)
        return impose({"video": v_x0, "audio": a_x0}, self.ctx_video, self.ctx_pv)

    @torch.no_grad()
    def sample_singlestep(self, x_T, steps=60, order=3, skip_type="logSNR", step_hook=None):
        """The vendored singlestep loop (multimodal_dpm_solver_plus.py:1277-1294) plus re-imposition."""
        assert x_T["video"].shape[0] >= 2, "vendored model_wrapper breaks at batch 1 (:347-348)"
        x = impose(x_T, self.ctx_video, self.ctx_pv)
        device, b = x["video"].device, x["video"].shape[0]
        t_0, t_T = 1.0 / self.noise_schedule.total_N, self.noise_schedule.T
        orders = self.get_orders_for_singlestep_solver(steps=steps, order=order)
        ts = self.get_time_steps(skip_type=skip_type, t_T=t_T, t_0=t_0, N=steps, device=device)
        lam = self.noise_schedule.marginal_lambda
        i = 0
        for o in orders:
            vec_s, vec_t = ts[i].expand(b), ts[i + o].expand(b)
            h = lam(ts[i + o]) - lam(ts[i])
            r1 = None if o <= 1 else (lam(ts[i + 1]) - lam(ts[i])) / h
            r2 = None if o <= 2 else (lam(ts[i + 2]) - lam(ts[i])) / h
            x = self.singlestep_dpm_solver_update(x, vec_s, vec_t, o, solver_type="dpm_solver", r1=r1, r2=r2)
            x = impose(x, self.ctx_video, self.ctx_pv)
            if step_hook is not None:
                step_hook(x)
            i += o
        return x


def initial_noise(instance_ids, sample_indices, device):
    """x_T per sample from its own generator: seed = NOISE_SEED_BASE + instance_id * 1000 + sample_index."""
    vs, ps = [], []
    for iid, si in zip(instance_ids, sample_indices):
        assert 0 <= si < 1000
        g = torch.Generator().manual_seed(NOISE_SEED_BASE + int(iid) * 1000 + int(si))
        vs.append(torch.randn((FRAMES, 3, 64, 64), generator=g))
        ps.append(torch.randn((1, FRAMES), generator=g))
    return {"video": torch.stack(vs).to(device), "audio": torch.stack(ps).to(device)}


class AutocastNet(torch.nn.Module):
    """Wraps the net for sampling: optional bf16 autocast, float32 outputs, attributes the solver reads."""

    def __init__(self, net, bf16=True):
        super().__init__()
        self.net, self.bf16 = net, bf16
        self.video_out_channels, self.audio_out_channels = net.video_out_channels, net.audio_out_channels

    def forward(self, video, audio, t, **kw):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16 and video.is_cuda):
            v, a = self.net(video.float(), audio.float(), t, **kw)
        return v.float(), a.float()
