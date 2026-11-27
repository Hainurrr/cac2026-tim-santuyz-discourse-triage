"""Modul ekstraksi fitur metadata & indikator domain anti-leakage untuk klasifikasi komentar YouTube."""

import re
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.preprocessing import clean_text_expressive

# Allowlist kolom input: kolom target/label dan sampling_source tidak pernah dibaca
ALLOWED_METADATA_INPUT_COLUMNS: Tuple[str, ...] = ("comment", "author", "likes")
FORBIDDEN_TARGET_COLUMNS = frozenset(
    {
        "label",
        "label_name",
        "catatan",
        "target",
        "y",
        "pred_label",
        "pred_name",
        "sampling_source",
        "exclude_reason",
        "labelable",
    }
)

METADATA_FEATURE_COLUMNS: List[str] = [
    # 8 fitur metadata inti (nama dipertahankan konsisten untuk pipeline TIM SANTUYZ)
    "word_count",
    "char_count",
    "upper_ratio",
    "emoji_count",
    "exclamation_count",
    "author_comment_freq",
    "likes_log1p",
    "has_spaced_caps",
    # Stabilisasi panjang teks log1p untuk komentar panjang (>500 karakter)
    "char_count_log1p",
    "word_count_log1p",
    # Fitur ekspresif kapitalisasi, tanda baca (!, ?), dan non-alfabet/emoji
    "caps_ratio",
    "all_caps_word_count",
    "exclamation_ratio",
    "question_count",
    "question_ratio",
    "non_alpha_ratio",
    "emoji_ratio",
    # Fitur indikator domain berbasis rubrik 4 kelas (Substantif, Skeptis, Agitatif, Opini_Umum)
    "substantif_cue_count",
    "has_substantif_cue",
    "skeptis_cue_count",
    "has_skeptis_cue",
    "agitatif_cue_count",
    "has_agitatif_cue",
    "opini_cue_count",
    "has_opini_cue",
    "agitatif_minus_substantif",
]

# Pola spasi antar huruf kapital (minimal 3 huruf kapital tunggal terpisah spasi, misal "B U B A R K A N")
_SPACED_CAPS_PATTERN = re.compile(r"(?:^|(?<=\s))[A-Z](?:\s+[A-Z]){2,}(?=$|(?=\s|[^A-Za-z]))")

# Kata ALL-CAPS panjang >= 4 huruf (memisahkan teriakan kapital dari akronim lembaga seperti DPR/MPR/MK/UU/AI)
_ALL_CAPS_WORD_PATTERN = re.compile(r"\b[A-Z]{4,}\b")

# Rentang Unicode emoji standar (Emoticons, Pictographs, Transport, Dingbats, Supplemental, Flags)
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # Emoticons
    "\U0001F300-\U0001F5FF"  # Misc Symbols and Pictographs
    "\U0001F680-\U0001F6FF"  # Transport and Map
    "\U0001F700-\U0001F77F"  # Alchemical Symbols
    "\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
    "\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
    "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
    "\U0001FA00-\U0001FA6F"  # Chess Symbols
    "\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
    "\U00002702-\U000027B0"  # Dingbats
    "\U00002600-\U000026FF"  # Misc Symbols (termasuk ❤, ⚠, dll.)
    "\U0001F1E0-\U0001F1FF"  # Regional Indicator Symbols (bendera)
    "]"
)

_EXCLAMATION_PATTERN = re.compile(r"[!\u203c\u2757\u2755]")
_QUESTION_PATTERN = re.compile(r"[?\u2753\u2754]")

# Pola domain Substantif (rubrik kelas 1: hukum, konstitusi, DPR/MPR/MK, prosedur & kebijakan)
_SUBSTANTIF_PATTERN = re.compile(
    r"\b("
    r"hukum|konstitusi\w*|inkonstitusional|uud|uu|ruu|pasal|ayat|undang|peraturan|regulasi|"
    r"dpr|mpr|mk|ma|ptun|kpu|bawaslu|kpk|mahkamah|parlemen|dewan|fraksi|komisi|"
    r"pemakzulan|memakzulkan|dimakzulkan|makzul\w*|impeachment|"
    r"prosedur\w*|mekanisme|kebijakan|demokrasi|kedaulatan|putusan|vonis|sidang|paripurna|"
    r"etika|norma|legislatif|eksekutif|yudikatif|amandemen|reformasi|legitimasi|"
    r"diskualifikasi|gugatan|sengketa|yurisprudensi|interpelasi|ketatanegaraan|"
    r"perampasan\s+aset|hak\s+angket|tata\s+negara|pengamat|pakar|akademisi|"
    r"apbn|anggaran|koalisi|parpol|partai|pemilu|pilpres|purnawirawan|ijazah|ijasah"
    r")\b",
    flags=re.IGNORECASE,
)

# Pola domain Skeptis (rubrik kelas 2: hoaks, clickbait, editan/AI, bohong, cek fakta, keraguan sumber)
_SKEPTIS_PATTERN = re.compile(
    r"\b("
    r"hoax\w*|hoaks\w*|hoak|clickbait|klikbait|editan|edit|deepfake|"
    r"rekayasa|settingan|setingan|skenario|gimmick|gimik|drama|"
    r"bohong\w*|pembohong\w*|tipu\w*|menipu|palsu|abal|ngibul|kibul|ngarang|mengarang|fitnah|"
    r"fakta|cek\s+fakta|klarifikasi|bukti|sumber\w*|valid\w*|kebenaran|"
    r"benarkah|benar\s+kah|beneran|bener\s+kah|seriusan|belum\s+tentu|ragu|meragukan|skeptis|"
    r"jangan\s+percaya|jgn\s+percaya|gak\s+percaya|ga\s+percaya|tidak\s+percaya|tdk\s+percaya|"
    r"pengalihan\s+isu|pengalihan\s+opini|penggiringan\s+opini|"
    r"judul\w*|thumbnail|tumbnail|konten|sensasi|buzzer|bazer|propaganda|manipulasi|"
    r"ai|teknologi\s+ai|suara\s+ai|video\s+ai|buatan\s+ai|gak\s+viral|ga\s+viral"
    r")\b",
    flags=re.IGNORECASE,
)

# Pola domain Agitatif (rubrik kelas 3: seruan konfrontatif/provokasi, ujaran kasar/toxic, label merendahkan)
_AGITATIF_PATTERN = re.compile(
    r"\b("
    r"bubarkan|dibubarkan|bubar|turunkan|turunin|lengserkan|gulingkan|"
    r"lawan|melawan|perlawanan|hancurkan|hancur|dihancurkan|hancuu+rkan|"
    r"duduki|geruduk|revolusi|nepalkan|usir|tendang|seret|penjarakan|gantung|bakar|sikat|habisi|"
    r"perang|berontak|makar|blokade|serbu|turun\s+ke\s+jalan|tutup\s+jakarta|"
    r"anjing|anj\w*|bangsat|bajingan|babi|monyet|kunyuk|binatang|"
    r"tolol|goblok|goblog|bodoh|bego|dungu|pekok|bloon|idiot|sinting|gila|sarap|waras|"
    r"bacot\w*|congor\w*|cocot\w*|sampah|tai|tahi|taik|najis|busuk|bosok|"
    r"biadab|laknat|keparat|brengsek|sialan|maling\w*|rampok|perampok|pencuri|"
    r"pengkhianat|penghianat|penjilat|benalu|parasit|bedebah|pecundang|pengecut|"
    r"munafik|rakus|serakah|tamak|tengik|memalukan|kurang\s+ajar|barbar|bar\s+bar|"
    r"gak\s+punya\s+malu|ga\s+punya\s+malu|tidak\s+punya\s+malu|"
    r"gak\s+punya\s+otak|ga\s+punya\s+otak|nggak\s+pakek?\s+otak|otak\s+udang|"
    r"fufufafa|termul|plonga\s+plongo|cebong|kadrun|geng\s+solo|penipu|koruptor|mafia|oligarki"
    r")\b",
    flags=re.IGNORECASE,
)

# Pola domain Opini Umum (rubrik kelas 0: doa, dukungan, reaksi singkat/afektif)
_OPINI_UMUM_PATTERN = re.compile(
    r"\b("
    r"semoga|smoga|semogga|aamiin|amiin|amin|sehat\s+selalu|semangat|sukses|lancar|"
    r"dukung|mendukung|setuju|mantap|keren|bagus|hebat|terbaik|lanjutkan|maju\s+terus|"
    r"barokah|berkah|alhamdulillah|bismillah|insyaallah|sabar|hormat|"
    r"terima\s+kasih|terimakasih|makasih|selamat|doa|mendoakan|amanah"
    r")\b",
    flags=re.IGNORECASE,
)


def _compute_text_stats(comment_series: pd.Series) -> pd.DataFrame:
    """Mengekstrak fitur statistik teks, ekspresif, dan indikator domain secara baris-per-baris."""
    n_rows = len(comment_series)

    word_counts = np.zeros(n_rows, dtype=np.float64)
    char_counts = np.zeros(n_rows, dtype=np.float64)
    upper_ratios = np.zeros(n_rows, dtype=np.float64)
    caps_ratios = np.zeros(n_rows, dtype=np.float64)
    all_caps_word_counts = np.zeros(n_rows, dtype=np.float64)
    emoji_counts = np.zeros(n_rows, dtype=np.float64)
    exclamation_counts = np.zeros(n_rows, dtype=np.float64)
    question_counts = np.zeros(n_rows, dtype=np.float64)
    non_alpha_ratios = np.zeros(n_rows, dtype=np.float64)
    has_spaced_caps = np.zeros(n_rows, dtype=np.float64)

    substantif_counts = np.zeros(n_rows, dtype=np.float64)
    skeptis_counts = np.zeros(n_rows, dtype=np.float64)
    agitatif_counts = np.zeros(n_rows, dtype=np.float64)
    opini_counts = np.zeros(n_rows, dtype=np.float64)

    for idx, raw_text in enumerate(comment_series):
        text = clean_text_expressive(raw_text)
        if not text:
            continue

        c_len = len(text)
        char_counts[idx] = float(c_len)
        word_counts[idx] = float(len(text.split()))

        upper_cnt = sum(1 for ch in text if ch.isupper())
        alpha_cnt = sum(1 for ch in text if ch.isalpha())
        non_alpha_non_space = sum(1 for ch in text if (not ch.isalpha()) and (not ch.isspace()))

        upper_ratios[idx] = float(upper_cnt) / float(max(c_len, 1))
        caps_ratios[idx] = float(upper_cnt) / float(max(alpha_cnt, 1))
        non_alpha_ratios[idx] = float(non_alpha_non_space) / float(max(c_len, 1))

        all_caps_word_counts[idx] = float(len(_ALL_CAPS_WORD_PATTERN.findall(text)))
        emoji_counts[idx] = float(len(_EMOJI_PATTERN.findall(text)))
        exclamation_counts[idx] = float(len(_EXCLAMATION_PATTERN.findall(text)))
        question_counts[idx] = float(len(_QUESTION_PATTERN.findall(text)))
        has_spaced_caps[idx] = 1.0 if _SPACED_CAPS_PATTERN.search(text) else 0.0

        substantif_counts[idx] = float(len(_SUBSTANTIF_PATTERN.findall(text)))
        skeptis_counts[idx] = float(len(_SKEPTIS_PATTERN.findall(text)))
        agitatif_counts[idx] = float(len(_AGITATIF_PATTERN.findall(text)))
        opini_counts[idx] = float(len(_OPINI_UMUM_PATTERN.findall(text)))

    denom_chars = np.maximum(char_counts, 1.0)
    char_count_log1p = np.log1p(np.clip(char_counts, a_min=0.0, a_max=None))
    word_count_log1p = np.log1p(np.clip(word_counts, a_min=0.0, a_max=None))

    return pd.DataFrame(
        {
            "word_count": word_counts,
            "char_count": char_counts,
            "upper_ratio": upper_ratios,
            "emoji_count": emoji_counts,
            "exclamation_count": exclamation_counts,
            "has_spaced_caps": has_spaced_caps,
            "char_count_log1p": char_count_log1p,
            "word_count_log1p": word_count_log1p,
            "caps_ratio": caps_ratios,
            "all_caps_word_count": all_caps_word_counts,
            "exclamation_ratio": exclamation_counts / denom_chars,
            "question_count": question_counts,
            "question_ratio": question_counts / denom_chars,
            "non_alpha_ratio": non_alpha_ratios,
            "emoji_ratio": emoji_counts / denom_chars,
            "substantif_cue_count": substantif_counts,
            "has_substantif_cue": (substantif_counts > 0).astype(np.float64),
            "skeptis_cue_count": skeptis_counts,
            "has_skeptis_cue": (skeptis_counts > 0).astype(np.float64),
            "agitatif_cue_count": agitatif_counts,
            "has_agitatif_cue": (agitatif_counts > 0).astype(np.float64),
            "opini_cue_count": opini_counts,
            "has_opini_cue": (opini_counts > 0).astype(np.float64),
            "agitatif_minus_substantif": agitatif_counts - substantif_counts,
        },
        index=comment_series.index,
    )


def extract_metadata_features(
    df: pd.DataFrame,
    author_freq_map: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """Mengekstrak 26 fitur metadata & indikator domain, aman dari null dan bebas target/sampling leakage.

    Isolasi anti-leakage:
    - Hanya mengakses kolom allowlist (`comment`, `author`, `likes`).
    - Kolom target (`label`, `label_name`, `catatan`) maupun metadata sampling (`sampling_source`,
      `labelable`, `exclude_reason`) TIDAK PERNAH dibaca.
    - `author_comment_freq` dihitung dari `author_freq_map` hasil fit data train saja saat CV.

    Args:
        df: DataFrame input yang memuat minimal kolom `comment`, serta opsional `author` & `likes`.
        author_freq_map: Dictionary `{author: frekuensi}` hasil fit dari data train saja.

    Returns:
        DataFrame berisi 26 kolom numerik (`float64`) bebas `NaN` dan `Infinity`.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input `df` harus berupa pandas.DataFrame.")

    # Isolasi ketat: hanya baca kolom fitur yang diizinkan
    safe_cols = [c for c in ALLOWED_METADATA_INPUT_COLUMNS if c in df.columns]
    work_df = df[safe_cols]

    # 1. Fitur statistik teks, ekspresif, & indikator domain dari `comment`
    if "comment" in work_df.columns:
        comment_series = work_df["comment"]
    else:
        comment_series = pd.Series([""] * len(df), index=df.index)

    text_stats_df = _compute_text_stats(comment_series)

    # 2. Fitur `author_comment_freq` (aman dari null & mendukung map anti-leakage)
    if "author" in work_df.columns:
        safe_authors = (
            work_df["author"]
            .fillna("__MISSING_AUTHOR__")
            .astype(str)
            .str.strip()
            .replace("", "__MISSING_AUTHOR__")
        )
        if author_freq_map is not None:
            author_freq = safe_authors.map(author_freq_map).fillna(1.0).astype(np.float64)
        else:
            counts = safe_authors.value_counts()
            author_freq = safe_authors.map(counts).fillna(1.0).astype(np.float64)
        author_freq = np.where(safe_authors == "__MISSING_AUTHOR__", 1.0, author_freq)
    else:
        author_freq = np.ones(len(df), dtype=np.float64)

    # 3. Fitur `likes_log1p` (aman dari null, string rusak, maupun angka negatif)
    if "likes" in work_df.columns:
        numeric_likes = (
            pd.to_numeric(work_df["likes"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        clipped_likes = np.clip(numeric_likes, a_min=0.0, a_max=None)
        likes_log1p = np.log1p(clipped_likes)
    else:
        likes_log1p = np.zeros(len(df), dtype=np.float64)

    result_df = text_stats_df.copy()
    result_df["author_comment_freq"] = author_freq
    result_df["likes_log1p"] = likes_log1p

    # Proteksi akhir terhadap NaN / +inf / -inf
    result_values = np.nan_to_num(
        result_df[METADATA_FEATURE_COLUMNS].to_numpy(dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return pd.DataFrame(result_values, index=df.index, columns=METADATA_FEATURE_COLUMNS)


class MetadataFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-Learn Transformer pembungkus `extract_metadata_features` untuk Pipeline CV anti-leakage."""

    def __init__(self) -> None:
        self.author_freq_map_: Optional[Dict[str, int]] = None

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "MetadataFeatureExtractor":
        """Mempelajari distribusi frekuensi komentar per author hanya dari data train."""
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if "author" in X.columns:
            safe_authors = (
                X["author"]
                .fillna("__MISSING_AUTHOR__")
                .astype(str)
                .str.strip()
                .replace("", "__MISSING_AUTHOR__")
            )
            valid_authors = safe_authors[safe_authors != "__MISSING_AUTHOR__"]
            self.author_freq_map_ = valid_authors.value_counts().to_dict()
        else:
            self.author_freq_map_ = {}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Mengekstrak 26 fitur metadata & indikator domain menggunakan `author_freq_map_` dari data train."""
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        return extract_metadata_features(X, author_freq_map=self.author_freq_map_)

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> np.ndarray:
        """Mengembalikan nama seluruh fitur metadata."""
        return np.array(METADATA_FEATURE_COLUMNS, dtype=object)
