# Model weights

The trained weights for every method compared in the paper are hosted externally:

**https://www.dropbox.com/scl/fo/x7s7gckh90pung1j7zyxh/ABofwPOVd7Bl_vKC9Ld5P0E?rlkey=5y5s7kyzhe4to297s182h2q68&dl=0**

Download them into this directory. `CHECKSUMS.tsv` lists, for every file, its SHA-256, its size in
bytes, the method it belongs to and the epoch it is scored at; verify a download with

    sha256sum -c <(awk -F'\t' 'NR>1 {print $3"  "$6}' CHECKSUMS.tsv)

`eval/reproduce_comparison.py` expects the files in this directory under the names given in
`CHECKSUMS.tsv`.

## Hugging Face mirror

The proposed model's two checkpoints (`proposed_joint_future_sky_seed1_ep0959.pth`,
`proposed_joint_past_sky_seed1_ep0954.pth`) are also mirrored on the Hugging Face Hub at
https://huggingface.co/GenAI-CUEE/single-stage-joint-diffusion as identical copies (same SHA-256 as in `CHECKSUMS.tsv`).
Dropbox remains the primary source and the only one that holds the baselines' weights. To fetch the mirror and
verify every file against `CHECKSUMS.tsv`:

    pip install huggingface_hub
    python weights/download.py --source hf

Without `--source hf`, `python weights/download.py` only checks the files you downloaded from Dropbox.

## Two files that differ from the first release

- `phydnetgan_ep0021.pth` is now the **corrected** PhyDNetGAN (adversarial term reaches the generator; epoch 21, the best validation epoch;
  code `models/PhyDNetGANFixed.py`, config `configs/phydnetgan.yaml`). The checkpoint first submitted, trained without an adversarial
  gradient to the generator (the paper's Appendix A, not in Table 1), is listed in `CHECKSUMS.tsv` as arm `PhyDNetGAN_noadv`, file
  `phydnetgan_noadv_ep0021.pth`, config `configs/phydnetgan_noadv.yaml`; its bytes are those of the earlier `phydnetgan_ep0021.pth`.
- `pvmm_sirta_c64_step100000.pth` (576,417,111 bytes, SHA-256 `b9abc5643094e73be638b1510c084277c3335fcc483ee599ec6e083f5c76b198`) is PV-MM-Diffusion's
  checkpoint after 100,000 steps, evaluated with its EMA weights (arm `PVMM`; its original name was `checkpoint-step0100000.pth`). It was trained with our
  re-implementation of Huang et al. (Applied Energy 413 (2026) 127816, https://doi.org/10.1016/j.apenergy.2026.127816), https://github.com/GenAI-CUEE/PV-MM-Diffusion, which also lists the file
  (Google Drive) and its checksum; this folder hosts the same file with the others. `configs/pvmm.yaml` reads it directly from `weights/`
  (`PVMM.Network.checkpoint`), so `eval/run_config.py` and `--mode regenerate` do not copy it. Running it needs `einops` (`requirements.txt`).

## Licensing

The weights of the proposed model are derivatives of Stable Diffusion v1-5 and are distributed
under the CreativeML Open RAIL-M licence, whose use restrictions apply to them. The baseline
weights, including PV-MM-Diffusion's, were trained from scratch and are released under the same licence as the code; see
`../LICENSE`.
