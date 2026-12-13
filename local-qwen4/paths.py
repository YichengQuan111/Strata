"""Keep weights and release binaries outside the repository."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ROOT = Path(os.getenv("Q4_HOME", REPO.parent / "Qwen4_35B_A3B")).resolve()
WORK = HERE / "work"
RELEASE = ROOT / "runtime" / "control"
CONTROL = Path(os.getenv("Q4_CONTROL", RELEASE)).resolve()
COMPONENTS = ROOT / "runtime" / "components"
RELEASE_ENGINE = COMPONENTS / "shapes/q4_lite/engine/0.1.77-windows-x86_64-cuda-cuda13"
ENGINE = Path(os.getenv("Q4_ENGINE", RELEASE_ENGINE / "strata.exe")).resolve()
VISION_EXE = Path(
    os.getenv("Q4_VISION", RELEASE_ENGINE / "strata-vision.exe")
).resolve()
MODEL_PATH_FILE = ROOT / "data" / "ud-q4_k_m" / "model-dir.txt"
_model_dir = os.getenv("Q4_MODEL_DIR")
if not _model_dir and MODEL_PATH_FILE.is_file():
    _model_dir = MODEL_PATH_FILE.read_text(encoding="utf-8-sig").strip()
MODEL_DIR = Path(_model_dir).resolve() if _model_dir else ROOT / "models" / "ud-q4_k_m"
STATE = WORK / "data"
LOGS = WORK / "logs"
CONFIG = STATE / "strata-qwen4-ud-q4_k_m.json"
PORT = int(os.getenv("Q4_PORT", "8084"))
LIBS = list(
    dict.fromkeys([str(ENGINE.parent), str(VISION_EXE.parent), str(RELEASE_ENGINE)])
)
