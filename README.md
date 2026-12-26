# Single-stage joint diffusion of sky images and clear-sky index for probabilistic ultra-short-term solar irradiance forecasting

Code, trained weights and stored forecasts for:

> K. Suwandee and S. Suwanwimolkul. *Single-stage joint diffusion of sky images and clear-sky index for probabilistic ultra-short-term solar irradiance forecasting.* Revised version under review at *Energy and AI*, 2026 (the preprint below carries the earlier title).
> https://www.researchgate.net/publication/414963178 (preprint; also arXiv:2610.21795)

Table, section and appendix numbers in this repository follow the current preprint (ResearchGate, and
arXiv:2610.21795v2). In the first arXiv version (v1) the comparison table reproduced here is Table 2; its
content is unchanged.

The model forecasts the next sixteen minutes of sky images and clear-sky index together, in one diffusion
process, from eight past sky images and no measured irradiance at the input. This repository reproduces the
paper's comparison of the proposed model against thirteen baseline configurations (Table 1).

![Graphical abstract](docs/graphical_abstract.png)

*Single-stage joint diffusion. The clear-sky-index denoiser reads the denoised future sky inside one diffusion
process (pooled RMSE 104.1 W/m²); a separately trained regressor reading the same generated frames reaches
132.2 W/m² (mean of the ten members' regressed forecasts, scored like Table 1). RMSEs are over the 1998-window matched 2023 test subset; the frames shown are one ramp-up case
(2023-04-01 14:06).*

## Compared models

**Compared models of Table 1.** ☑ means that their codes have already been included in this repo. The
groups follow the paper's comparison; each entry links to the paper, the model code in this repository and
its configuration.

*Scalar forecasters*, which read the measured irradiance history only; each is run without and with the
clear-sky irradiance I<sub>clr</sub> as an additional input:
  - [x] **DLinear** - Are Transformers Effective for Time Series Forecasting? [[AAAI 2023]](https://doi.org/10.1609/aaai.v37i9.26317) [[Code]](models/DLinear.py) [[Config]](configs/dlinear_noiclr.yaml) [[Config with I<sub>clr</sub>]](configs/dlinear_wiclr.yaml)
  - [x] **PatchTST** - A Time Series is Worth 64 Words: Long-term Forecasting with Transformers [[ICLR 2023]](https://openreview.net/forum?id=Jbdc0vTOcol) [[Code]](models/PatchTST.py) [[Config]](configs/patchtst_noiclr.yaml) [[Config with I<sub>clr</sub>]](configs/patchtst_wiclr.yaml)
  - [x] **TimeXer** - TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables [[NeurIPS 2024]](https://arxiv.org/abs/2402.19072) [[Code]](models/TimeXer.py) [[Config]](configs/timexer_noiclr.yaml) [[Config with I<sub>clr</sub>]](configs/timexer_wiclr.yaml)

*Deterministic sky-image network*, which reads past sky images and the irradiance history:
  - [x] **SUNSET** - Short-term solar power forecast with deep learning: Exploring optimal input and output configuration [[Solar Energy 2019]](https://doi.org/10.1016/j.solener.2019.06.041) [[Code]](models/Sunset.py) [[Config]](configs/sunset_wiclr.yaml) [[Config without I<sub>clr</sub>]](configs/sunset_noiclr.yaml) (the variant without I<sub>clr</sub> is shown in the paper's per-horizon figures, not in Table 1)

*Video predictors*, which forecast future frames only; their irradiance is read from the generated frames by
a frozen image-to-irradiance U-Net regressor [[Code]](models/common/unet_regressor.py):
  - [x] **ConvLSTM** - Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting [[NeurIPS 2015]](https://arxiv.org/abs/1506.04214) [[Code]](models/ConvLSTM.py) [[Config]](configs/convlstm.yaml)
  - [x] **PhyDNet** - Disentangling Physical Dynamics from Unknown Factors for Unsupervised Video Prediction [[CVPR 2020]](https://arxiv.org/abs/2003.01460) [[Code]](models/PhyDNet.py) [[Config]](configs/phydnet.yaml)
  - [x] **PhyDNetGAN** - PhyDNet with a frame discriminator (PhyDNet+GAN), as implemented for SkyGPT: Probabilistic Ultra-short-term Solar Forecasting Using Synthetic Sky Images from Physics-constrained VideoGPT [[Advances in Applied Energy 2024]](https://doi.org/10.1016/j.adapen.2024.100172) [[Code]](models/PhyDNetGANFixed.py) [[Config]](configs/phydnetgan.yaml) (the adversarial term reaches the generator and the discriminator sees detached frames; the variant first submitted, in which it did not, is `models/PhyDNetGAN.py` with `configs/phydnetgan_noadv.yaml`, kept for the paper's Appendix A and not in Table 1)

*Published generative forecasters*:
  - [x] **SkyGPT** - SkyGPT: Probabilistic Ultra-short-term Solar Forecasting Using Synthetic Sky Images from Physics-constrained VideoGPT [[Advances in Applied Energy 2024]](https://doi.org/10.1016/j.adapen.2024.100172) [[Code]](models/SkyGPT.py) [[Config]](configs/skygpt.yaml)
  - [x] **Xiong et al.** - Multimodal Ultra-short-term Probabilistic Solar Power Forecasting with Generative AI and Transformer [[Advances in Applied Energy 2025]](https://doi.org/10.1016/j.adapen.2025.100250) [[Code]](models/Xiong.py) [[Config]](configs/xiong.yaml)
  - [x] **PV-MM-Diffusion** - PV-MM-diffusion: An end-to-end multi-modal diffusion model for ultra-short-term probabilistic photovoltaic forecasting [[Applied Energy 2026]](https://doi.org/10.1016/j.apenergy.2026.127816) [[Code]](models/PVMM.py) [[Config]](configs/pvmm.yaml) (our re-implementation, [GenAI-CUEE/PV-MM-Diffusion](https://github.com/GenAI-CUEE/PV-MM-Diffusion); not the original authors' code; checkpoint released, inference only; needs `einops`)

*This work*:
  - [x] **Proposed (joint, future sky)** and **Proposed (joint, past sky)** - Single-stage joint diffusion of sky images and clear-sky index for probabilistic ultra-short-term solar irradiance forecasting [[Preprint 2026, earlier title]](https://www.researchgate.net/publication/414963178) [[Code]](models/Text2ImageJoint.py) [[Config, future sky]](configs/joint_x0hat_seed1.yaml) [[Config, past sky]](configs/joint_clean_seed1.yaml)

Every skill score is measured against **smart persistence**, which is not a trained model: `eval/score.py`
reconstructs it from the irradiance data. Where each baseline's code came from, and under which licence, is
listed in `NOTICE`.

## What is here

| Path | Contents |
|---|---|
| `models/`, `losses/`, `main.py`, `exp_valid.py`, `train.py`, `train/` | the proposed model and every baseline in the comparison |
| `utils/` | shared helper code used by the models and scripts |
| `configs/` | one configuration per method |
| `weights/` | download instructions and checksums for the trained weights of every method; see `weights/README.md` |
| `prediction_samples/` | the stored forecasts behind Table 1 (downloaded separately) and the tables they are checked against; see below and `prediction_samples/README.md` |
| `eval/` | `reproduce_comparison.py` (checks every cell of Table 1), `run_config.py` (runs one configuration), `check_synthetic.py` (runs every method on the synthetic set), `check_window_alignment.py` and `make_subset_indices.py` |
| `preprocessing/` | fetches SIRTA's raw files and builds the dataset; see `preprocessing/README.md` |
| `splits/sirta_2023/` | the training, validation and test lists used in the paper, and `test_window_timestamps.csv` (each of the 1998 test windows' 16 frame timestamps, Europe/Paris local time as in `test_subset_ids.csv`, for `eval/check_window_alignment.py`) |
| `samples/` | `synthetic_2023/` is shipped: a small synthetic set for trying the code without SIRTA data; `sirta_2023/` is not shipped and is built from SIRTA's files |
| `environment.yml`, `requirements.txt` | the software environment (conda and pip) |
| `LICENSE`, `NOTICE`, `LICENSES/` | the licence of this code, and the credits and licences of third-party code and weights |
| `PORTING_NOTES.md` | how the release was assembled, and every known discrepancy |

### The reference files in `prediction_samples/`

| File | What it is | Why it is here |
|---|---|---|
| `expected_table2.csv` | every cell of Table 1 (RMSE, FS, CRPS, CRPSS and their 95 % intervals) on the paper's 1998 test samples, at full precision | the scoring script compares your result against it, cell by cell |
| `expected_rebuild.csv` | the same table computed on 1912 of those samples | SIRTA re-issued its 2023 irradiance files in February 2025 and marked some minutes that were provisional in the paper's copy as unusable; a dataset built from today's files therefore lacks 86 test samples. The script uses this table when it detects that case, so a recent download can still be checked exactly |
| `rebuild_excluded.csv` | the 86 test samples missing from a dataset built from today's files, by timestamp | lets the script recognise that case, and lets you see which samples are affected |
| `expected_synthetic.csv` | point scores (RMSE, FS, CRPS, CRPSS) of the methods that run on `samples/synthetic_2023`, with the smart-persistence reference and per-method tolerances; no intervals, no Xiong | `eval/check_synthetic.py` compares your runs against it, method by method; a consistency check, not a performance result |
| `CHECKSUMS.tsv`, `MANIFEST.tsv` | hashes and contents of the downloadable forecast files | to verify the download |

## Quick start

1. **Environment.** `conda env create -f environment.yml` (PyTorch with CUDA; tested on one RTX 4090).
2. **Weights.** Download the trained weights and check their checksums as described in `weights/README.md`. The proposed model's two checkpoints are also mirrored on the Hugging Face Hub at https://huggingface.co/GenAI-CUEE/single-stage-joint-diffusion (see weights/README.md).

**Try it on synthetic data.** SIRTA's data is not redistributed, but a small synthetic set is: 24 windows
over three 2023 days, images generated by a diffusion model trained on SIRTA 2023 images, invented
irradiance, timestamps on odd minutes (not real observations). Nothing needs to be requested from SIRTA.

**Approach 1. Run with our script.**
```
python eval/run_config.py --config configs/samples/synthetic/propFuture.yaml --like propFuture
```
This stages the checkpoint itself and writes to `outputs/` (gitignored). The scores it prints are not
meaningful -- this only demonstrates that the pipeline runs. See `samples/synthetic_2023/README.md` for
what the set contains and how it was made.

To run every method on this set at once and check that each still runs correctly on your machine:
```
python eval/check_synthetic.py
```
This runs every method and compares the result with `prediction_samples/expected_synthetic.csv`: EXACT is
expected on hardware and software like ours, CLOSE on others -- both mean the method runs correctly. A
consistency check only, not a measure of performance; see the table in `samples/synthetic_2023/README.md`.

The code also runs on CPU-only machines, slowly. On CPU, the baselines and SkyGPT reproduce the synthetic
sample's expected values. The two proposed arms run but draw a different ensemble from the GPU reference,
because their noise comes from the device's random-number generator, which differs between CPU and CUDA. To
reproduce the reported numbers, use a GPU.

**Approach 2. Run with `main.py`.** For readers new to the code, the same run can be made directly instead.
`run_config.py` stages the checkpoint automatically; `main.py` does not, so do that once first:
```
mkdir -p outputs/Text2ImageJoint-X0HAT_pretrained/seed1/checkpoints
cp weights/proposed_joint_future_sky_seed1_ep0959.pth \
   outputs/Text2ImageJoint-X0HAT_pretrained/seed1/checkpoints/context_joint-0959.pth
```
then set `main.py`'s one config line and run it:
```
file_h5 = process(config_file = "configs/samples/synthetic/propFuture.yaml")
file_h5.main()
```
```
python main.py
```
This produces the same forecasts as the `run_config.py` command in Approach 1, in `outputs/`.

The scores these runs print are not comparable with the paper. The set's irradiance is invented as smooth
curves, so on its steady windows methods that read the irradiance history, including smart persistence, are
almost exact, and only the ramp windows are hard. Xiong does not run on this set: it fits its
observation-noise term on the validation split, which the set leaves empty.

## Reproduce Table 1

1. **Data.** SIRTA's data is not redistributed. **Follow `preprocessing/README.md`**: it explains how to request
   FTP access from SIRTA, download the 2023 irradiance files and sky images (about 45 GB), and run the build
   steps in order, and what to expect from a rebuild. The result is a folder named
   `sirta_2023_image64-localtime_ICHP-daytime-dhi`, placed or linked in the repository root.
2. **Stored forecasts.** Download them as described in `prediction_samples/README.md`.
3. **Score.**
   ```
   python eval/reproduce_comparison.py
   ```
   This scores every method's stored forecasts against your ground truth and compares every cell of Table 1
   with `prediction_samples/expected_table2.csv`. It should end with `195/195 cells PASS`. If your SIRTA
   download is recent, your dataset lacks the 86 samples in `rebuild_excluded.csv`; the script detects this and
   checks against `expected_rebuild.csv` instead, which should also pass on every cell. On any other sample
   set it lists the missing samples and does not report a match.

**A rebuilt window can shift even when it isn't excluded.** The 86 excluded samples aren't the whole story:
some of the other 1912 are built from shifted input or target frames while still keeping their test_id
(see `PORTING_NOTES.md`, "Data", for what causes this and how often it happens). To see exactly which of
the 1998 canonical windows your own build matches frame for frame, run this against the folder from Data
above, once it's placed or linked in the repository root as that step describes:
```
python eval/check_window_alignment.py --data-folder sirta_2023_image64-localtime_ICHP-daytime-dhi
```
Scores computed from a shifted window are not directly comparable to ours one to one.

**Regenerating the forecasts** from the weights instead of scoring the stored ones: download the weights
(`weights/README.md`), then

```
python eval/reproduce_comparison.py --mode regenerate [--rows SunSet,Xiong] [--force]
```

Deterministic methods reproduce exactly, and so does the proposed model on both its arms, given the same
data, subset order and batch size. SkyGPT's sampler is unseeded and Xiong's forward pass is not bit-for-bit
deterministic, so their ensembles change from run to run; regenerated scores fall within the confidence
intervals of Table 1. See `PORTING_NOTES.md`. To run a model on a chosen set of test
windows, `eval/make_subset_indices.py` selects them by timestamp; see
`configs/samples/joint_x0hat_sample2023.yaml` for an example.

**Run one configuration.** `eval/reproduce_comparison.py --mode regenerate` runs the fixed set of rows behind
Table 1; to run a single config on its own (for example the sample config above), instead:

```
python eval/run_config.py --config configs/samples/joint_x0hat_sample2023.yaml --like propFuture
```

Output goes to `outputs/` (gitignored), not `results/` -- `results/` is where `--mode regenerate` writes, and
this script never touches it.

The RMSE a run prints does not always match Table 1's: for the proposed model and Xiong, the printout is
the mean of per-horizon RMSEs, while Table 1 (`eval/score.py`, as used by `eval/reproduce_comparison.py`)
pools every error under one square root; every other method that prints an RMSE already equals that pooled
value.

For readers new to the code, the same run can be made directly from `main.py` instead. `run_config.py` stages
the checkpoint automatically; `main.py` does not, so do that once first:
```
mkdir -p outputs/Text2ImageJoint-X0HAT_pretrained/seed1/checkpoints
cp weights/proposed_joint_future_sky_seed1_ep0959.pth \
   outputs/Text2ImageJoint-X0HAT_pretrained/seed1/checkpoints/context_joint-0959.pth
```
then set `main.py`'s one config line and run it:
```
file_h5 = process(config_file = "configs/samples/joint_x0hat_sample2023.yaml")
file_h5.main()
```
```
python main.py
```
This produces the same forecasts as the `run_config.py` command above, in `outputs/`.

## Oracle arms (diagnostics, not forecasts)

Two diagnostic arms use the trained weights of the future-sky model (`scalar_image_source: x0hat`) and change one
thing: what the irradiance head reads in its second (loss-bearing) pass at each reverse step. The generated frames
come from the model's own trajectory in both. Both read the true future frames, which do not exist at forecast time,
so **neither is a forecast** and neither belongs in a comparison table of forecasters. They are switched on by
`oracle_scalar_eval: true`; `oracle_mode` (read only then) selects the arm.

| Config | `oracle_mode` | What the irradiance head reads | Output folder |
|---|---|---|---|
| [`configs/joint_x0hat_oracle_clean.yaml`](configs/joint_x0hat_oracle_clean.yaml) | `clean` (default) | the tokens of the true future frames' VAE latent, encoded once and used at every reverse step, instead of those of the denoised estimate x̂₀ (the clean-frame oracle, paper Appendix B) | `Text2ImageJoint-ORACLE_...` |
| [`configs/joint_x0hat_oracle_train_matched.yaml`](configs/joint_x0hat_oracle_train_matched.yaml) | `train_matched` | the denoised estimate formed from the true future frames: at each reverse step the true latent is noised to that step's level (fresh Gaussian noise from a dedicated generator), the image branch denoises it with the same conditioning and the same pass-1 irradiance tokens, and x̂₀ is formed from that as in training (the "training-matched" oracle, paper Table 9) | `Text2ImageJoint-ORACLE-TM_...` |

Any other `oracle_mode` value is rejected with an error. Both configs are the future-sky config
(`configs/joint_x0hat_seed1.yaml`: 50 sampler steps, 10 members, checkpoint `context_joint-0959.pth`) with the two oracle
keys added and `seeding_mode: corrected`, the seeding of the matched-subset comparison below. Run one as any other
configuration, for example
```
python eval/run_config.py --config configs/joint_x0hat_oracle_train_matched.yaml --like propFuture
```

Expected RMSE (Convention B, mean of the ten members' direct irradiance forecasts) on the 1998-window matched 2023
test subset, with corrected seeding: training-matched oracle **101.61 W m⁻²**, clean-frame oracle **102.06 W m⁻²**; the
future-sky model itself, same seeding and subset, 104.58 W m⁻² (the Table 1 row, 104.1, uses the default periodic seeding).
The 0.45 W m⁻² difference between the two oracles is within the day-block bootstrap interval (95 % CI -3.2 to +4.5).

## Training

Training code is included for every method but has been verified in this repository for inference only.
The proposed model is trained in five stages run in sequence, each starting from the checkpoint the
previous one selected (the paper's Appendix C, Table C.1). The released configurations describe the
model and its sampling; they do not set this stage schedule, which has to be applied by hand.

| Stage | Trains | Frozen | Learning rate | Stopping and checkpoint |
|---|---|---|---|---|
| 1 | VAE | — | 1e-6 | early stopping on validation LPIPS (patience 20) |
| 2 | UNet | VAE | 1e-5, then 1e-6 for the final epochs | best validation LPIPS (patience 20) |
| 3 | ControlNet | VAE, UNet | 1e-5, cosine schedule | best validation LPIPS (patience 20) |
| 4 | Joint diffusion, phase 1: image tokenizer, CSI denoiser, temporal refiner | VAE, UNet, ControlNet | 1e-4 | 19–20 epochs; best validation LPIPS + CSI RMSE |
| 5 | Joint diffusion, phase 2: all except the VAE | VAE | 1e-6, halved on plateau | at most 31 epochs; best validation LPIPS + CSI RMSE |

The released future-sky and past-sky checkpoints are the phase-2 checkpoints at epochs 959 and 954.

## Citation

The paper is available as a preprint (earlier title): https://www.researchgate.net/publication/414963178

```bibtex
@misc{suwandee2026singlestage,
  author       = {Suwandee, Kanawut and Suwanwimolkul, Suwichaya},
  title        = {Single-stage joint diffusion of sky images and clear-sky index for
                  probabilistic ultra-short-term solar irradiance forecasting},
  year         = {2026},
  howpublished = {Preprint, ResearchGate},
  url          = {https://www.researchgate.net/publication/414963178},
  note         = {Revised version under review at Energy and AI; the preprint carries an earlier title}
}
```

## Licence

The code is licensed under the Apache License 2.0 (`LICENSE`). Third-party code and the proposed model's
weights, which derive from Stable Diffusion v1-5 and are under the CreativeML Open RAIL-M licence, are listed
with their licences in `NOTICE`; full texts are in `LICENSES/`. PV-MM-Diffusion's code (`models/PVMM*.py`, `models/PVMM_utils/`) is our Apache-2.0 re-implementation of Huang et al. (Applied Energy 413 (2026) 127816, https://doi.org/10.1016/j.apenergy.2026.127816) built on MM-Diffusion's MIT-licensed U-Net and sampler (https://github.com/researchmm/MM-Diffusion); its weights are in `weights/` (see `weights/README.md`).

## Data and acknowledgement

The sky images and irradiance measurements come from the SIRTA atmospheric observatory and are subject to its
data policy. The authors would like to acknowledge SIRTA for providing the data used in this study. Please cite:

Haeffelin, M., et al. (2005). SIRTA, a ground-based atmospheric observatory for cloud and aerosol research.
*Annales Geophysicae*, 23(2), 253–275. https://doi.org/10.5194/angeo-23-253-2005

## Funding

This work was supported by the 111th Anniversary Engineering Research Catalyst Fund Towards U Top 100,
Chulalongkorn University.
