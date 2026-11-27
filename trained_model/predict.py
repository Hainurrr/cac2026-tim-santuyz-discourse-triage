"""Helper inferensi siap pakai untuk memuat ulang artefak dari trained_model/."""

from pathlib import Path
import sys

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import (
    apply_agitatif_threshold,
    clear_model_cache,
    load_best_model_artifact,
    predict_comment as _predict_comment,
    predict_proba_dataframe,
)


def load_model(device=None):
    return load_best_model_artifact(model_dir=MODEL_DIR, device=device)


def predict_comment(text: str, author: str = "demo_user", likes: int = 0) -> dict:
    return _predict_comment(text=text, author=author, likes=likes, model_dir=MODEL_DIR)


if __name__ == "__main__":
    sample = "Secara konstitusi UUD 1945, mekanisme pemakzulan harus melalui DPR, MK, dan MPR."
    print(predict_comment(sample))
