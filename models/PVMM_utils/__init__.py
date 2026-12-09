"""PVMM utilities. Importing this package prepares the vendored MM-Diffusion code (unchanged
files in ./mm_diffusion, see VENDORED_FROM.txt) without editing it:

1. A stub replaces mm_diffusion.dist_util, which imports mpi4py/blobfile at import time;
   the diffusion code only calls dist_util.dev().
2. multimodal_unet.checkpoint -> torch.utils.checkpoint (non-reentrant). The vendored
   CheckpointFunction recomputes outside autocast; torch's version keeps the autocast state
   and the CPU/CUDA RNG state on recompute.
3. multimodal_unet.random -> SHIFT_RNG (pvmm_net.ShiftRNG): the cross-attention window shift is
   drawn from torch's CPU RNG, so a checkpoint recompute replays the same shift. With the
   vendored Python `random`, forward and recompute draw different shifts (upstream bug).

einops (used by the vendored U-Net) is an ordinary dependency (requirements.txt, einops==0.8.2).
"""
import sys
import types

import torch
import torch.utils.checkpoint

_stub = types.ModuleType(__name__ + ".mm_diffusion.dist_util")
_stub.dev = lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu")
sys.modules[_stub.__name__] = _stub

from .mm_diffusion import multimodal_unet as mm_unet  # noqa: E402
from .mm_diffusion import multimodal_gaussian_diffusion as mm_gd  # noqa: E402
from .mm_diffusion import multimodal_dpm_solver_plus as mm_dpm  # noqa: E402
from .mm_diffusion import nn as mm_nn  # noqa: E402
from . import mm_diffusion as _pkg  # noqa: E402

_pkg.dist_util = _stub


def _checkpoint(func, inputs, params, flag):
    if flag and torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(func, *inputs, use_reentrant=False)
    return func(*inputs)


mm_unet.checkpoint = _checkpoint

from .pvmm_net import SHIFT_RNG  # noqa: E402

mm_unet.random = SHIFT_RNG
