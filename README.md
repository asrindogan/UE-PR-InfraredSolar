# Recognizing rare solar-panel faults in thermal images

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
notebooks/InfraredSolar.ipynb   the whole pipeline with explanations (local or Kaggle)
```

## Web application (Docker)

The repository includes a web interface for classifying infrared solar-panel images using three trained models and exploring the experiment results.

### Requirements

- Docker Desktop
- Docker Compose (included with Docker Desktop)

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

- Upload an infrared solar-panel image and classify it.
- Compare predictions from three trained models:
  - ResNet-18 (transfer-learning baseline)
  - Standard CNN
  - Class-weighted CNN
- View predicted classes, confidence scores and top predictions.
- Detect disagreements between models.
- Explore training results, evaluation metrics, confusion matrices and Grad-CAM visualisations.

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
# smoke test (~3 min on CPU)
.venv/bin/python scripts/train.py --limit-per-class 50 --epochs 2 --seeds 0 --out results/smoke
.venv/bin/python scripts/make_figures.py --runs results/smoke --out results/smoke --limit-per-class 50

# full experiment: 2 models x 2 losses x 5 seeds = 20 runs
.venv/bin/python scripts/train.py
.venv/bin/python scripts/make_figures.py

# inference
.venv/bin/python scripts/predict.py results/runs/cnn_weighted_s0/model.pt InfraredSolarModules/images/0.jpg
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

**Compute:** on a 6-core laptop CPU, the custom CNN takes about 1 min per epoch and ResNet-18 about 12 min per epoch. Train ResNet-18 on a GPU (training server or Kaggle GPU). Selecting the GPU is automatic (`cuda` also covers ROCm builds).

**Kaggle:** upload `notebooks/InfraredSolar_kaggle.ipynb`. This is a self-contained copy that writes `src/` itself, so nothing needs to be cloned. Attach the dataset `marcosgabriel/infrared-solar-modules` and select the GPU T4 x2 accelerator. ResNet-18 needs internet for its ImageNet weights; with internet off, attach a dataset containing `resnet18-f37072fd.pth` instead. Run with *Save Version → Save & Run All*; the results are kept in `/kaggle/working/results`. After changing any code, rebuild the notebook with `.venv/bin/python scripts/build_kaggle_notebook.py`.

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

`results/runs/<model>_<loss>_s<seed>/` holds the config, history, metrics, classification report, test predictions and the best checkpoint. `results/figures/` and `results/tables/` are created by `make_figures.py`.
