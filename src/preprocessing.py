"""Modul preprocessing teks untuk pipeline Klasik (TF-IDF), Ekspresif (Metadata), dan Deep Learning (IndoBERT)."""

import re
import unicodedata
from typing import Any
import pandas as pd

# Regex terkompilasi agar eksekusi cepat pada puluhan ribu baris
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_ZERO_WIDTH_AND_CONTROL_PATTERN = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b-\u200f\u202a-\u202e\u2060\ufeff]"
)
_CLASSIC_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE_PATTERN = re.compile(r"\s+")
_EXCESSIVE_PUNCT_PATTERN = re.compile(r"([!?.\",'\-]){4,}")


def _is_null_or_empty(text: Any) -> bool:
    """Memeriksa apakah input bernilai None, NaN, atau kosong (misal baris C01504)."""
    if text is None:
        return True
    try:
        if pd.isna(text):
            return True
    except (TypeError, ValueError):
        pass
    return False


def normalize_unicode(text: Any) -> str:
    """Melakukan normalisasi Unicode NFKC dan pembersihan karakter zero-width secara aman dari null/NaN.

    Normalisasi NFKC mengubah karakter gaya/full-width (misal `𝐁𝐔𝐁𝐀𝐑𝐊𝐀𝐍` atau
    `ＢＵＢＡＲＫＡＮ`) menjadi huruf Latin standar sambil tetap mempertahankan huruf
    kapital, tanda baca ekspresif, dan emoji.
    """
    if _is_null_or_empty(text):
        return ""
    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = _ZERO_WIDTH_AND_CONTROL_PATTERN.sub("", normalized)
    return normalized


def clean_text_expressive(text: Any) -> str:
    """Pembersihan ringan untuk ekstraksi fitur ekspresif & metadata.

    Mempertahankan huruf kapital (untuk `upper_ratio`/`caps_ratio` dan `has_spaced_caps`),
    tanda baca penting (`!`, `?`), serta emoji, sambil menghapus karakter zero-width
    dan merapikan newline/spasi berlebih.
    """
    normalized = normalize_unicode(text)
    if not normalized:
        return ""
    return _MULTI_SPACE_PATTERN.sub(" ", normalized).strip()


def clean_text_classic(text: Any) -> str:
    """Pembersihan teks untuk model klasik berbasis TF-IDF.

    Langkah pembersihan:
    1. Aman terhadap nilai null/NaN (mengembalikan string kosong `""`).
    2. Normalisasi Unicode NFKC & penghapusan karakter zero-width.
    3. Konversi ke huruf kecil (lowercase).
    4. Hapus URL (`http://`, `https://`, `www.`).
    5. Hapus simbol berlebih, tanda baca, dan emoji (diganti spasi agar kata tidak menyatu).
    6. Normalisasi newline & spasi ganda menjadi satu spasi tunggal.

    Args:
        text: Input komentar (string atau nilai null/NaN).

    Returns:
        String bersih siap diproses oleh `TfidfVectorizer`.
    """
    normalized = normalize_unicode(text)
    if not normalized:
        return ""

    cleaned = normalized.lower()
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = _CLASSIC_NON_ALNUM_PATTERN.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def clean_text_bert(text: Any) -> str:
    """Pembersihan teks ringan untuk fine-tuning / inferensi IndoBERT.

    Langkah pembersihan:
    1. Aman terhadap nilai null/NaN (mengembalikan string kosong `""`).
    2. Normalisasi Unicode NFKC & penghapusan karakter zero-width/kontrol.
    3. Hapus URL agar tokenisasi subword tidak tercemar string tautan.
    4. Pertahankan huruf kapital, struktur kalimat, dan tanda baca penting
       (`. , ! ? ' " - : ; ( ) / %`) untuk menjaga konteks semantik & intonasi.
    5. Batasi pengulangan tanda baca ekstrem (>3 beruntun diringkas menjadi 3).
    6. Normalisasi baris baru, tab, dan spasi ganda menjadi satu spasi tunggal.

    Args:
        text: Input komentar (string atau nilai null/NaN).

    Returns:
        String bersih ringan siap diproses oleh tokenizer IndoBERT.
    """
    normalized = normalize_unicode(text)
    if not normalized:
        return ""

    cleaned = _URL_PATTERN.sub(" ", normalized)
    cleaned = _EXCESSIVE_PUNCT_PATTERN.sub(r"\1\1\1", cleaned)
    cleaned = _MULTI_SPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned
