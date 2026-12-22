# Recognizing rare solar-panel faults in thermal images

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25504935.svg)](https://doi.org/10.5281/zenodo.25504935)

This project compares **standard** and **class-weighted** CNN training for classifying 12 classes (11 fault types + No-Anomaly) in the [InfraredSolarModules](https://www.kaggle.com/datasets/marcosgabriel/infrared-solar-modules) dataset. An ImageNet-pretrained **ResNet-18** serves as the transfer-learning comparison model.

## Dataset

InfraredSolarModules (originally released by Raptor Maps): 20,000 infrared images of single solar modules, each labelled with one of 12 classes.

| | |
|---|---|
| Images | 20,000 |
| Image type | single-channel (grayscale) 8-bit JPEG, 24 × 40 px (width × height) |
| Classes | 12: No-Anomaly + 11 anomaly types |
| Labels | `module_metadata.json`, mapping image id → `image_filepath`, `anomaly_class` |

Class distribution (strongly imbalanced; No-Anomaly is half of the data):

| Class | Images | Share |
|---|---:|---:|
| No-Anomaly | 10,000 | 50.00 % |
| Cell | 1,877 | 9.38 % |
| Vegetation | 1,639 | 8.20 % |
| Diode | 1,499 | 7.50 % |
| Cell-Multi | 1,288 | 6.44 % |
| Shadowing | 1,056 | 5.28 % |
| Cracking | 940 | 4.70 % |
| Offline-Module | 827 | 4.14 % |
| Hot-Spot | 249 | 1.25 % |
| Hot-Spot-Multi | 246 | 1.23 % |
| Soiling | 204 | 1.02 % |
| Diode-Multi | 175 | 0.88 % |

The stratified 70/15/15 split (seed 42) gives 14,000 / 3,000 / 3,000 images; the rarest class, Diode-Multi, has 123 / 26 / 26. The dataset itself is not part of this repository (see *Setup*).

## Layout

```
src/infrared_solar/
  config.py     class names, paths, split ratios, per-model hyper-parameters
  data.py       loading, stratified 70/15/15 split, resizing, normalisation, augmentation, class weights
  models.py     custom CNN (ThermalCNN) and ResNet-18
  engine.py     training loop, early stopping, test evaluation, checkpointing
  metrics.py    accuracy, macro P/R/F1, per-class recall, false-alarm and miss rate, ROC-AUC
  results.py    load saved runs, aggregate over seeds
  plots.py      every figure (RQ1-RQ3 figures, curves, confusion matrices, ROC, Grad-CAM)
  gradcam.py    Grad-CAM
scripts/
  train.py         train the experiment grid (models x losses x seeds)
  make_figures.py  figures (results/figures) and CSV tables (results/tables)
  predict.py       classify images with a checkpoint (Predictor class for the web backend)
  export_samples.py  copy random test-set images per class to app/frontend/samples/ for the web demo
notebooks/InfraredSolar.ipynb   the whole pipeline with explanations
models/          the best checkpoint of each model/loss combination (used by the web app)
results/         figures, tables and per-run metrics/predictions of the experiments
app/             web application: FastAPI backend, static frontend, Docker Compose file
```

## Web application (Docker)

The repository includes a web interface for classifying infrared solar-panel images with the four trained models and exploring the experiment results.

### Requirements

- Docker with Docker Compose (Docker Desktop on Windows/macOS, or Docker Engine with the Compose plugin on Linux)

No local Python or Node.js installation is required to run the web application.

### Start the application

From the repository root, run:

```bash
docker compose -f app/docker-compose.yml up --build
```

After the containers start, open:

- **Web application:** http://localhost:5173
- **Backend API:** http://localhost:8000
- **API documentation:** http://localhost:8000/docs

### Features

- Upload an infrared solar-panel image (or drag and drop it) and classify it; the image is shown in false colour with a thermal scale.
- Pick one of 24 sample images from the held-out test set (2 per class) to classify it with one click; the true label and whether each model is correct are shown.
- Compare predictions from the four trained models side by side:
  - CNN, standard training
  - CNN, class-weighted training
  - ResNet-18 (transfer learning), standard training
  - ResNet-18 (transfer learning), class-weighted training
- View the predicted class, confidence, faulty/normal verdict, top-k class probabilities and each model's test-set macro F1, false-alarm rate and miss rate.
- See whether the models agree, with vote counts when they disagree.
- Explore the training results: a summary table of the main experiment, evaluation figures, confusion matrices and Grad-CAM visualisations.

### Stop the application

Press `Ctrl+C` in the terminal running Docker Compose, or run:

```bash
docker compose -f app/docker-compose.yml down
```

The trained model checkpoints are stored in `models/`, and the visualisation assets are stored in `results/`. Both directories are included in the repository.

## Setup

```bash
python3 -m venv .venv
# CPU-only PyTorch (use the ROCm/CUDA index URL on a GPU machine, see requirements.txt)
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

Unzip the dataset to `./InfraredSolarModules/` (it must contain `module_metadata.json` and `images/`), or pass `--data-dir` / set `INFRARED_SOLAR_DATA`.

## Running

```bash
# smoke test (about 1-2 min on CPU: 50 images per class, 2 epochs, all four model/loss combinations)
.venv/bin/python scripts/train.py --limit-per-class 50 --epochs 2 --seeds 0 --out results/smoke
.venv/bin/python scripts/make_figures.py --runs results/smoke --out results/smoke --limit-per-class 50

# full experiment: (custom CNN, ResNet-18) x (standard, class-weighted) x 5 seeds = 20 runs
.venv/bin/python scripts/train.py
.venv/bin/python scripts/make_figures.py

# inference with a committed checkpoint (any models/*/model.pt, or results/runs/*/model.pt after training)
.venv/bin/python scripts/predict.py models/best_weighted_cnn/model.pt InfraredSolarModules/images/0.jpg
```

`train.py` skips finished runs, so an interrupted grid can simply be restarted. Use `--models cnn` to train only the custom CNN.

Optional training settings (the defaults reproduce the main experiment):

- `--aug full|flip|none`: training augmentation. `full` = flips + random resized crop + brightness/contrast jitter, `flip` = flips only, `none` = no augmentation.
- `--weight-power p`: class weights `(N / (K · n_c))^p` for the weighted loss. `1` = inverse frequency, `0.5` = square-root weights.
- `--patience n`: override the early-stopping patience.

```bash
# square-root class weights with flip-only augmentation, written to a separate folder
.venv/bin/python scripts/train.py --losses weighted --weight-power 0.5 --aug flip --out results/probes/wsqrt_flip
```

**Compute:** on a 6-core laptop CPU, the custom CNN takes about 1 min per epoch and ResNet-18 about 12 min per epoch. Train ResNet-18 on a GPU machine. Selecting the GPU is automatic (`cuda` also covers ROCm builds).

## Notebook

`notebooks/InfraredSolar.ipynb` runs the whole pipeline step by step with explanations: dataset loading, preprocessing, model design, training, evaluation for RQ1–RQ3, explainability and error analysis. The committed notebook already contains the outputs of the full experiment, so it can be read on GitHub without running anything.

To run it, install Jupyter into the same environment (after the steps in *Setup*) and open the notebook:

```bash
.venv/bin/pip install jupyterlab
.venv/bin/jupyter lab notebooks/InfraredSolar.ipynb
```

VS Code works as well; select `.venv` as the kernel. The notebook finds the dataset in the same way as the scripts (`./InfraredSolarModules/` or `INFRARED_SOLAR_DATA`).

Settings, read in the *Experiment settings* cell from environment variables (or edit the values in that cell):

- `TRAIN=1` (default): train missing runs. Runs that already have a `metrics.json` in `results/runs/` are skipped, so with the committed results nothing is retrained. `TRAIN=0` never trains.
- `QUICK=1`: 2 seeds and few epochs (5 for the CNN, 2 for ResNet-18) for a fast test run.
- `RESULTS_DIR`: output folder for runs, figures and tables (default `results/`).

Every section works from the committed results except Grad-CAM (section 6.1), which needs the per-run checkpoints (`results/runs/*/model.pt`). Checkpoints are not committed, so train into a fresh folder to produce them, for example `RESULTS_DIR=results_new` (the full grid; use a GPU).

Run the notebook without a browser and save the outputs into it:

```bash
cd notebooks
TRAIN=0 ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --allow-errors InfraredSolar.ipynb
```

`--allow-errors` lets the run finish when the Grad-CAM cell has no checkpoints to load.

## Method summary

| | |
|---|---|
| Split | stratified 70/15/15, fixed seed 42; the same for every run |
| CNN input | 1×40×24, normalised with training-set mean/std |
| ResNet-18 input | resized to 160×96, gray channel replicated to 3, ImageNet mean/std |
| Augmentation (train only) | horizontal/vertical flip, random resized crop (85–100 %), brightness/contrast ±20 % |
| Class weights | `w_c = N / (K · n_c)` from the training split, used in `CrossEntropyLoss(weight=…)` |
| Optimisation | AdamW, LR halved on plateau, early stopping on validation macro F1, best epoch restored |
| Seeds | 0–4 per configuration; paired t-tests between losses |
| Metrics | accuracy, macro P/R/F1, per-class recall, false-alarm rate (normal → any fault), miss rate (fault → normal), macro OvR ROC-AUC |

## Outputs

`results/runs/<model>_<loss>_s<seed>/` holds the config, history, metrics, classification report and test predictions of each run. Training also writes the best checkpoint (`model.pt`) there; checkpoints are not committed, except for the best one per model/loss combination, which is in `models/<name>/` together with its config, metrics and report. `results/figures/` and `results/tables/` are created by `make_figures.py`.

## License

The code is released under the MIT License; see [`LICENSE`](LICENSE). The repository also contains third-party material under its own license: sample images and figures from the InfraredSolarModules dataset (MIT, Raptor Maps, Inc.), the IBM Plex fonts (SIL Open Font License 1.1) and ResNet-18 models fine-tuned from torchvision's ImageNet weights (BSD 3-Clause). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the files involved and the full license texts.

## Citation

The code, the trained models and the experiment results are archived on Zenodo: [doi:10.5281/zenodo.25504935](https://doi.org/10.5281/zenodo.25504935).

```bibtex
@software{khisamova_dogan_2026_25504935,
  author    = {Khisamova, Larisa and Doğan, Asrın},
  title     = {Recognizing rare solar-panel faults in thermal images},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25504935},
  url       = {https://doi.org/10.5281/zenodo.25504935}
}
```
