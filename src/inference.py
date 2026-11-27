"""Modul inferensi reusable untuk memuat bobot dari trained_model/ dan memanggil predict_comment(text)."""

import json
from pathlib import Path
from typing import Any, Dict, Optional
import joblib
import numpy as np
import pandas as pd

from src.preprocessing import clean_text_bert, clean_text_classic

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "trained_model"

LABEL_MAP: Dict[int, str] = {
    0: "Opini_Umum",
    1: "Substantif",
    2: "Skeptis",
    3: "Agitatif",
}
LABEL_NAMES = [LABEL_MAP[i] for i in range(len(LABEL_MAP))]

_MODEL_BUNDLE_CACHE: Dict[str, Dict[str, Any]] = {}


def clear_model_cache() -> None:
    """Menghapus cache model yang sedang dimuat di memori."""
    _MODEL_BUNDLE_CACHE.clear()


def apply_agitatif_threshold(
    probs: np.ndarray,
    agitatif_threshold: Optional[float] = None,
) -> np.ndarray:
    """Mengonversi matriks probabilitas (N x 4) menjadi label prediksi dengan opsi threshold kelas Agitatif (3).

    Jika `agitatif_threshold` disetel (misal `0.38`), sampel dengan `prob_3 >= agitatif_threshold`
    diklasifikasikan sebagai kelas `3` (Agitatif); sampel lain memakai `argmax` dari seluruh kelas.
    """
    probs = np.asarray(probs, dtype=np.float64)
    preds = np.argmax(probs, axis=-1).astype(np.int64)
    if agitatif_threshold is not None:
        agitatif_mask = probs[:, 3] >= float(agitatif_threshold)
        preds = np.where(agitatif_mask, 3, preds)
    return preds


def load_best_model_artifact(
    model_dir: Path = DEFAULT_MODEL_DIR,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Memuat model terbaik beserta metadata & threshold dari direktori `trained_model/`."""
    model_dir = Path(model_dir)
    meta_path = model_dir / "best_model_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata model tidak ditemukan: {meta_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    m_type = meta["model_type"]
    artifact_full_path = model_dir / meta["artifact_path"]

    if m_type == "indobert":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        resolved_device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        tokenizer = AutoTokenizer.from_pretrained(str(artifact_full_path))
        model = AutoModelForSequenceClassification.from_pretrained(str(artifact_full_path))
        model.to(resolved_device)
        model.eval()
        return {
            "meta": meta,
            "model": model,
            "tokenizer": tokenizer,
            "device": resolved_device,
        }

    model = joblib.load(artifact_full_path)
    return {"meta": meta, "model": model, "tokenizer": None, "device": None}


def predict_proba_dataframe(
    bundle: Dict[str, Any],
    input_df: pd.DataFrame,
    batch_size: int = 64,
    show_progress: bool = False,
) -> np.ndarray:
    """Menghitung matriks probabilitas (N x 4) secara batch untuk semua tipe model."""
    meta = bundle["meta"]
    m_type = meta["model_type"]
    model = bundle["model"]

    if m_type in ("sklearn_classic", "sklearn_classic_svm"):
        clean_series = input_df["comment"].apply(clean_text_classic)
        return np.asarray(model.predict_proba(clean_series), dtype=np.float64)

    if m_type == "sklearn_hybrid":
        feat_df = pd.DataFrame(
            {
                "text_classic": input_df["comment"].apply(clean_text_classic),
                "comment": input_df["comment"],
                "author": input_df["author"] if "author" in input_df.columns else "unknown_author",
                "likes": input_df["likes"] if "likes" in input_df.columns else 0,
            },
            index=input_df.index,
        )
        return np.asarray(model.predict_proba(feat_df), dtype=np.float64)

    if m_type == "indobert":
        import torch
        from tqdm.auto import tqdm

        tokenizer = bundle["tokenizer"]
        device = bundle["device"]
        max_len = int(meta.get("bert_max_len", 128))
        texts = input_df["comment"].apply(clean_text_bert).tolist()
        all_probs = []

        iterator = range(0, len(texts), batch_size)
        if show_progress and len(texts) > batch_size:
            iterator = tqdm(iterator, desc="IndoBERT Inference")

        with torch.no_grad():
            for start in iterator:
                batch_texts = texts[start : start + batch_size]
                enc = tokenizer(
                    batch_texts,
                    truncation=True,
                    max_length=max_len,
                    padding=True,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                if device.type == "cuda":
                    with torch.amp.autocast("cuda"):
                        logits = model(**enc).logits
                else:
                    logits = model(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                all_probs.append(probs)

        return np.vstack(all_probs).astype(np.float64)

    raise ValueError(f"Tipe model tidak didukung: {m_type}")


def predict_comment(
    text: str,
    author: str = "demo_user",
    likes: int = 0,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> Dict[str, Any]:
    """Memprediksi kategori diskursus & skor probabilitas untuk satu komentar YouTube."""
    cache_key = str(Path(model_dir).resolve())
    if cache_key not in _MODEL_BUNDLE_CACHE:
        _MODEL_BUNDLE_CACHE[cache_key] = load_best_model_artifact(Path(model_dir))

    bundle = _MODEL_BUNDLE_CACHE[cache_key]
    meta = bundle["meta"]
    label_map_raw = meta.get("label_map", {str(k): v for k, v in LABEL_MAP.items()})
    label_map = {int(k): v for k, v in label_map_raw.items()}
    agitatif_threshold = meta.get("agitatif_threshold", None)

    single_df = pd.DataFrame({"comment": [text], "author": [author], "likes": [likes]})
    probs = predict_proba_dataframe(bundle, single_df, batch_size=1, show_progress=False)
    pred_id = int(apply_agitatif_threshold(probs, agitatif_threshold=agitatif_threshold)[0])
    row_probs = probs[0]

    return {
        "comment": text,
        "pred_label": pred_id,
        "pred_name": label_map[pred_id],
        "confidence": round(float(row_probs[pred_id]), 4),
        "agitatif_threshold": agitatif_threshold,
        "probabilities": {
            label_map[i]: round(float(row_probs[i]), 4) for i in range(len(label_map))
        },
        "model_name": meta.get("model_name", "unknown"),
    }
