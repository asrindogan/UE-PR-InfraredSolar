# Recognizing rare solar-panel faults in thermal images

This project compares **standard** and **class-weighted** CNN training for classifying 12 classes (11 fault types + No-Anomaly) in the [InfraredSolarModules](https://www.kaggle.com/datasets/marcosgabriel/infrared-solar-modules) dataset. An ImageNet-pretrained **ResNet-18** serves as the transfer-learning comparison model.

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
notebooks/InfraredSolar.ipynb   the whole pipeline with explanations (local or Kaggle)
```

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
