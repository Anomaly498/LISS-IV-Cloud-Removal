# Generative AI Based Cloud Removal and Reconstruction for LISS-IV Satellite Imagery

## Live Demo

🚀 [Try the Cloud Reconstruction Demo](https://liss-iv-cloud-removal-mjpyszjctd42nrlp6dokiz.streamlit.app/)

> **Prototype status:** this repository currently contains a small synthetic-cloud RGB reconstruction baseline. It does not yet implement a GAN or diffusion model, has not been validated on real cloud cover, and has not been tested with LISS-IV imagery.

## Motivation and current scope

Cloud cover can obscure land features in satellite imagery. This project is intended to explore image reconstruction methods that may eventually support cloud removal for LISS-IV imagery. The current milestone establishes a runnable data, corruption, training, inference, and evaluation workflow using ordinary 3-channel RGB images.

The current experiment uses 100 clean EuroSAT RGB Sentinel-2 image chips. During training and demonstration, a software utility overlays simplified synthetic clouds on those clean images; the U-Net learns to map the cloudy RGB image back toward its clean source. This is a controlled software prototype, not an operational cloud-removal system.

## What is implemented

- Recursive discovery of supported image files and resizing to a square model input.
- On-demand synthetic cloud overlays and soft opacity masks.
- A compact RGB-to-RGB U-Net reconstruction model.
- L1 training loss, deterministic file-level train/validation split, per-epoch validation MAE and PSNR, CSV logs, and best/last checkpoints.
- Command-line prediction that creates a synthetic cloudy version of a clean input before reconstruction.
- A Streamlit demonstration and controlled in-sample evaluation artifacts.

The model has three RGB input channels and three RGB output channels. It uses a four-level U-Net encoder/decoder with skip connections, a base width of 16 channels, and a sigmoid output in `[0, 1]`. It is trained with an L1 reconstruction loss. There is no adversarial discriminator, GAN objective, or diffusion process in this implementation.

## Repository layout

```text
app.py                                      Streamlit demonstration
data/raw/eurosat_rgb_subset/                100 RGB JPEG chips and attribution
outputs/eurosat_15_epoch_run/               15-epoch run; best checkpoint is epoch 12
outputs/eurosat_5_epoch_run/                5-epoch run and log
outputs/controlled_evaluation/              In-sample per-image metrics and sample panels
outputs/reconstructions/                    Selected demo image
src/data/clouds.py                          Synthetic cloud creation
src/data/dataset.py                         Image discovery and pair generation
src/models/unet.py                           U-Net model
src/training/train.py                        Training loop
src/training/predict.py                      Command-line prediction
src/utils/metrics.py                         MAE and PSNR
src/utils/visualize.py                       Four-panel visualization
requirements.txt                             Python dependencies
```

## Dataset and attribution

The included subset contains **100 JPEG images**, balanced as 10 images from each of EuroSAT's 10 land-use classes. These are 64×64 Sentinel-2 RGB chips, sampled from the training split of the `mteb/eurosat-rgb` dataset mirror. They are **not LISS-IV imagery**. The subset is small and was selected for a preliminary runnable experiment; results should not be treated as a representative scientific benchmark.

Dataset sources and attribution:

- [EuroSAT RGB dataset card](https://huggingface.co/datasets/mteb/eurosat-rgb)
- [Original EuroSAT repository](https://github.com/phelber/EuroSAT)
- [EuroSAT license](https://github.com/phelber/EuroSAT/blob/master/LICENSE)
- Helber, P. et al. (2019), “EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification,” *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*.

Keep [`data/raw/eurosat_rgb_subset/ATTRIBUTION.txt`](data/raw/eurosat_rgb_subset/ATTRIBUTION.txt) with the images. It records the subset source and notes that the EuroSAT license and Copernicus Sentinel data terms should be consulted when redistributing or publishing. Please verify the applicable source terms before further redistribution.

## Environment and installation

The project was developed and smoke-tested with Python 3.13 and CPU-only PyTorch. CPU inference is used by the demo. Training can select CUDA if available, but commands below explicitly use CPU. A virtual environment is recommended.

PowerShell, from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch wheels differ by operating system and accelerator. If the PyTorch install selected by pip is unsuitable for your machine, use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) and then install the remaining packages from `requirements.txt`.

## Training

From the repository root, a new run can be written to its own output directory:

```powershell
python -m src.training.train `
  --data-dir data/raw/eurosat_rgb_subset `
  --output-dir outputs/my_run `
  --epochs 15 `
  --batch-size 2 `
  --image-size 64 `
  --device cpu
```

The script uses a seeded 80/20 file split for this 100-image subset (80 training files and 20 validation files). Training corruptions are generated on demand, so a training image can receive different synthetic patterns on different accesses/epochs. Validation corruption is fixed for a given seed. The script writes `training_log.csv` plus `checkpoints/last.pt` and `checkpoints/best.pt` under the chosen output directory. The best checkpoint is selected by the lowest validation L1 loss. Choose a new `--output-dir` for each experiment to preserve previous runs.

## Prediction

The command-line predictor takes a **clean RGB source image**, resizes a copy to the checkpoint's recorded model size, applies synthetic clouds, runs the U-Net, and saves a four-panel visualization:

```powershell
python -m src.training.predict `
  --image data/raw/eurosat_rgb_subset/Highway/Highway_1108.jpg `
  --checkpoint outputs/eurosat_15_epoch_run/checkpoints/best.pt `
  --output outputs/reconstructions/my_reconstruction.png `
  --device cpu `
  --no-show
```

This interface is designed to demonstrate the learned synthetic-corruption mapping. It does not accept or validate real cloudy satellite imagery as a scientific cloud-removal input.

## Streamlit demonstration

Run from the repository root after installing requirements:

```powershell
python -m streamlit run app.py
```

The app loads `outputs/eurosat_15_epoch_run/checkpoints/best.pt`, accepts a normal RGB upload, creates synthetic clouds, and shows the original, cloudy image, cloud mask, and U-Net reconstruction. It runs inference on CPU and allows the reconstruction to be downloaded. The app and its results are explicitly labeled as a preliminary synthetic-cloud RGB demonstration.

## Evaluation methodology and current results

The saved controlled evaluation is **in-sample**: it reproduces the training script's seed-42 split, chooses 10 of the 80 training images, resizes them to 64×64, and applies synthetic corruption with fixed seed 2026. For each image, both the cloudy input and reconstruction are compared to the same clean target. The reported aggregates are arithmetic means of the per-image metrics.

| Metric (vs. clean target) | Cloudy input | Reconstruction | Change |
|---|---:|---:|---:|
| Mean MAE | 0.08296 | 0.05085 | 38.71% lower |
| Mean PSNR | 17.72 dB | 24.01 dB | +6.29 dB |

MAE improved on 7 of the 10 images; PSNR improved on all 10. The mixed per-image MAE outcome and the small, in-sample sample size matter: this is evidence about this fixed synthetic experiment, not unseen-image generalization or real-cloud removal.

Artifacts are in [`outputs/controlled_evaluation/`](outputs/controlled_evaluation/):

- [`per_image_metrics.csv`](outputs/controlled_evaluation/per_image_metrics.csv) and [`summary.json`](outputs/controlled_evaluation/summary.json)
- Three four-panel sample visualizations, such as [`sample_01_Highway_Highway_1108.png`](outputs/controlled_evaluation/sample_01_Highway_Highway_1108.png)
- A selected demo visualization: [`eurosat_15_epoch_demo.png`](outputs/reconstructions/eurosat_15_epoch_demo.png)

The best checkpoint from the 15-epoch CPU run was saved at epoch 12 based on validation L1. The repository also contains the earlier 5-epoch run log. Training logs are useful context, but the controlled evaluation above is a separate fixed-corruption, in-sample measurement.

## Limitations

- Only 100 EuroSAT RGB images are included; the evaluation uses 10 images from the training split and does not show generalization.
- Synthetic clouds are generated by a simple blurred random field and pale tint/opacity blend. They do not model real atmospheric scattering, cloud shadows, sensor response, or spatially correlated acquisition conditions.
- EuroSAT images are Sentinel-2 RGB chips, not LISS-IV data. No LISS-IV images, band mapping, bit-depth/radiometric scaling, metadata handling, or paired cloudy/clear LISS-IV targets have been established.
- Resizing to 64×64 loses detail and square resizing may distort the input aspect ratio.
- The model can produce plausible-looking fills without recovering the true hidden surface. Metrics against synthetic clean targets do not establish physical accuracy.
- This is a small U-Net reconstruction baseline, not a GAN, diffusion model, or validated operational system.

## Planned LISS-IV extension

Before claiming LISS-IV compatibility, obtain authorized LISS-IV data and document its file format, band order, channel count, spatial resolution, bit depth, radiometric scale, nodata handling, and geospatial metadata. Build a loader that preserves the relevant radiometry and geometry, define a realistic cloud mask/corruption process or acquire suitable paired observations, and evaluate on geographically and temporally held-out scenes. Only then should the model input/output channels and architecture be adapted and tested for LISS-IV.
