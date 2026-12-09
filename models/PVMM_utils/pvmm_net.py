"""PVMM coupled U-Net: MM-Diffusion's MultimodalUNet with the audio branch turned into the PV branch.

PVMM §2.4 (p. 5): image branch = 2D spatial + 1D temporal conv with spatial and temporal attention;
PV branch = 1D conv + temporal attention, channels growing with depth, NO temporal downsampling.
The vendored network is built unchanged (all values: PORTING_NOTES.md, "Values the paper does not
state"), then three PV-branch changes are applied to the built modules (PORTING_NOTES.md, "PV branch"):

  (b) every ResBlock's PV up/down sampler (ah_upd, ax_upd: stride-4 pool / nearest upsample,
      multimodal_unet.py:353-362) -> nn.Identity. Required by PVMM, and by the code: the
      cross-attention uses int(l / f) PV tokens per frame (:618), 1 at l = f = 16, 0 after a pool.
  (c) the PV in-conv dilation 2**(k % 10) (:821) -> cycling PV_DILATIONS (default 1, 2, 4; on 16
      positions a dilation >= 8 only reaches zero padding). Configurable as Network.pv_dilations; the
      released configuration uses [1], the paper's plain "1D convolution" (Fig. 3b, p. 5).
  (d) PV temporal attention at ds 2, 4, 8 (audio_attention_resolutions), off in MM-Diffusion's launch.
"""
import torch
import torch.nn as nn

from .mm_diffusion import multimodal_unet as mm_unet

FRAMES, CTX = 16, 8
VIDEO_SIZE = [FRAMES, 3, 64, 64]
PV_SIZE = [1, FRAMES]
PV_DILATIONS = (1, 2, 4)

NET_DEFAULTS = dict(                        # MM-Diffusion multimodal_train.sh / model_defaults [chosen]
    model_channels=128, channel_mult=(1, 2, 3, 4), num_res_blocks=2,
    cross_attention_resolutions=[2, 4, 8], cross_attention_windows=[1, 4, 8], cross_attention_shift=True,
    video_attention_resolutions=[2, 4, 8], audio_attention_resolutions=[2, 4, 8],
    dropout=0.1, num_heads=4, num_head_channels=64, use_scale_shift_norm=True, resblock_updown=True,
    use_checkpoint=True,
)


class ShiftRNG:
    """Stands in for Python's `random` inside multimodal_unet (only .randint is used, :620).

    Draws from torch's CPU RNG, which torch.utils.checkpoint saves and restores, so a recomputed
    block sees the same window shift as its forward pass. For sampling, `gen` is set to a
    torch.Generator seeded per network evaluation, so shifts depend only on the evaluation index:
    identical for every sample, instance and batch layout. `log` (a list) records draws for tests.
    """

    def __init__(self):
        self.gen = None
        self.log = None

    def randint(self, a, b):
        v = int(torch.randint(a, b + 1, (1,), generator=self.gen).item())
        if self.log is not None:
            self.log.append(v)
        return v


SHIFT_RNG = ShiftRNG()


def build_net(**overrides):
    cfg = dict(NET_DEFAULTS, **overrides)
    dil = tuple(cfg.pop("pv_dilations", PV_DILATIONS))
    net = mm_unet.MultimodalUNet(video_size=VIDEO_SIZE, audio_size=PV_SIZE, video_out_channels=3,
                                 audio_out_channels=1, use_fp16=False, **cfg)
    cfg["pv_dilations"] = dil
    k = 0
    for m in net.modules():
        if isinstance(m, mm_unet.ResBlock):
            if m.updown:
                m.ah_upd = nn.Identity()
                m.ax_upd = nn.Identity()
            m.audio_in_layers[2] = mm_unet.AudioConv(m.channels, m.out_channels, 3, conv_type="1d",
                                                     dilation=dil[k % len(dil)])
            k += 1
    net.pvmm_config = cfg
    return net


def count_params(net):
    return sum(p.numel() for p in net.parameters())
