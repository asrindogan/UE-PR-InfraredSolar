import csv
import json
import os
import sys
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image

# Resolve project directories from environment variables or use container defaults
REPO_ROOT = Path(os.getenv("REPO_ROOT", "/repo")).resolve()
MODELS_DIR = Path(os.getenv("MODELS_DIR", "/models")).resolve()
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "/results")).resolve()

# Add project source directories so the backend can import the prediction module
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from predict import Predictor  # noqa: E402

app = FastAPI(title="InfraredSolar API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PREDICTORS: dict[str, Predictor] = {}
METRICS: dict[str, dict] = {}
METRIC_KEYS = ("accuracy", "macro_f1", "macro_recall", "false_alarm_rate", "miss_rate")


# Load available model checkpoints and their optional test metrics at startup
@app.on_event("startup")
def load_models() -> None:
    if not MODELS_DIR.exists():
        return
    for folder in sorted(MODELS_DIR.iterdir()):
        ckpt = folder / "model.pt"
        if folder.is_dir() and ckpt.is_file():
            try:
                PREDICTORS[folder.name] = Predictor(ckpt, device="cpu")
            except Exception as exc:
                print(f"Skip {folder.name}: {exc}")
                continue
            # Test-set metrics saved next to the checkpoint (optional)
            metrics_file = folder / "metrics.json"
            if metrics_file.is_file():
                m = json.loads(metrics_file.read_text())
                METRICS[folder.name] = {k: m[k] for k in METRIC_KEYS if k in m}


@app.get("/api/models")
def list_models():
    items = []
    for name, pred in PREDICTORS.items():
        cfg = pred.cfg or {}
        items.append({
            "id": name,
            "model": cfg.get("model"),
            "loss": cfg.get("loss"),
            "seed": cfg.get("seed"),
            "input_size": cfg.get("input_size"),
            "aug": cfg.get("aug", "full"),
            "weight_power": cfg.get("weight_power", 1.0),
            "test_metrics": METRICS.get(name),
        })
    return {"models": items}


@app.post("/api/predict")
async def predict_image(
    file: UploadFile = File(...),
    models: str = Form("best_standard_cnn,best_weighted_cnn"),
    top: int = Form(3),
):
    selected = [m.strip() for m in models.split(",") if m.strip()]
    if not selected:
        raise HTTPException(400, "No models selected")

    raw = await file.read()
    try:
        img = Image.open(BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image file")

    # Run inference independently for each selected model
    outputs = {}
    for m in selected:
        pred = PREDICTORS.get(m)
        if not pred:
            outputs[m] = {"error": "Model not loaded"}
            continue
        res = pred.predict([img], top=top)[0]
        outputs[m] = res

    return {"filename": file.filename, "results": outputs}


@app.get("/api/results/figures")
def list_figures():
    fig_dir = RESULTS_DIR / "figures"
    if not fig_dir.exists():
        return {"figures": []}
    files = sorted(p.name for p in fig_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    return {"figures": files}


@app.get("/api/results/figures/{name}")
def get_figure(name: str):
    # Resolve the requested path to prevent access outside the figures directory
    path = (RESULTS_DIR / "figures" / name).resolve()
    if not path.parent == (RESULTS_DIR / "figures").resolve() or not path.is_file():
        raise HTTPException(404, "Figure not found")
    return FileResponse(path)


@app.get("/api/results/tables/{name}")
def get_table(name: str):
    # Resolve the requested path to prevent access outside the tables directory
    path = (RESULTS_DIR / "tables" / name).resolve()
    if not path.parent == (RESULTS_DIR / "tables").resolve() or not path.is_file() or path.suffix != ".csv":
        raise HTTPException(404, "Table not found")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {"name": name, "rows": rows}
