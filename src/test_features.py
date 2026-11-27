"""Unit test untuk memverifikasi preprocessing, fitur domain/metadata anti-leakage, C01504, dan data final."""

from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    clean_text_bert,
    clean_text_classic,
    clean_text_expressive,
    normalize_unicode,
)
from src.features import (
    METADATA_FEATURE_COLUMNS,
    MetadataFeatureExtractor,
    extract_metadata_features,
)
from src.inference import apply_agitatif_threshold


class TestDiscourseTriagePipeline(unittest.TestCase):
    """Pengujian unit untuk memastikan tidak ada NaN/infinity, bebas leakage target/sampling_source, dan data valid."""

    def test_01_folder_structure(self) -> None:
        """Memastikan struktur folder repositori sesuai rencana."""
        required_dirs = [
            PROJECT_ROOT / "src",
            PROJECT_ROOT / "data",
            PROJECT_ROOT / "outputs",
            PROJECT_ROOT / "notebooks",
            PROJECT_ROOT / "trained_model",
        ]
        for folder in required_dirs:
            self.assertTrue(folder.is_dir(), f"Folder wajib belum ada: {folder}")

    def test_02_preprocessing_unicode_and_zero_width(self) -> None:
        """Memastikan normalisasi NFKC, penghapusan zero-width, dan pelestarian kapitalisasi/tanda baca ekspresif."""
        for null_val in [None, np.nan, pd.NA, ""]:
            self.assertEqual(normalize_unicode(null_val), "")
            self.assertEqual(clean_text_expressive(null_val), "")
            self.assertEqual(clean_text_classic(null_val), "")
            self.assertEqual(clean_text_bert(null_val), "")

        fancy = "  CEK\u200b https://youtu.be/abc123\n  𝐁 𝐔 𝐁 𝐀 𝐑 𝐊 𝐀 𝐍!!!!\u200d   Ｍａｎｔａｐ,  Pak? "
        exp_res = clean_text_expressive(fancy)
        classic_res = clean_text_classic(fancy)
        bert_res = clean_text_bert(fancy)

        self.assertNotIn("\u200b", exp_res)
        self.assertNotIn("\n", exp_res)
        self.assertIn("B U B A R K A N!!!!", exp_res)
        self.assertIn("Pak?", exp_res)
        self.assertEqual(classic_res, "cek b u b a r k a n mantap pak")
        self.assertNotIn("http", bert_res)
        self.assertIn("B U B A R K A N!!!", bert_res)

    def test_03_metadata_domain_features_and_edge_cases(self) -> None:
        """Menguji seluruh 26 fitur metadata & indikator domain pada kasus ekstrem dan komentar panjang >500 char."""
        long_comment = ("Sesuai konstitusi UUD 1945 pasal 7A DPR dan MK harus patuh aturan. " * 12).strip()
        self.assertGreater(len(long_comment), 500)

        edge_df = pd.DataFrame(
            {
                "video_id": ["v1", "v1", "v2", "v2", "v3", "v4"],
                "author": ["@userA", "@userA", None, np.nan, "@userB", "@userC"],
                "comment": [
                    None,
                    np.nan,
                    "B U B A R K A N DPR SEKARANG!!! BANGSAT PENIPU!!!",
                    "Ini berita HOAX dan editan AI clickbait ya??? Cek fakta dulu!",
                    long_comment,
                    "Semoga Mas Gibran sehat selalu dan sukses menjalankan amanah.",
                ],
                "likes": [0, np.nan, -10, "invalid", 100, 5],
            }
        )

        feats = extract_metadata_features(edge_df)
        self.assertEqual(list(feats.columns), METADATA_FEATURE_COLUMNS)
        self.assertEqual(len(feats), len(edge_df))
        self.assertFalse(feats.isna().any().any())
        self.assertTrue(np.all(np.isfinite(feats.to_numpy())))

        np.testing.assert_allclose(feats["word_count_log1p"], np.log1p(feats["word_count"]))
        np.testing.assert_allclose(feats["char_count_log1p"], np.log1p(feats["char_count"]))

        self.assertEqual(feats.loc[2, "has_spaced_caps"], 1.0)
        self.assertGreater(feats.loc[2, "caps_ratio"], 0.9)
        self.assertEqual(feats.loc[2, "exclamation_count"], 6.0)
        self.assertEqual(feats.loc[2, "has_agitatif_cue"], 1.0)
        self.assertEqual(feats.loc[3, "question_count"], 3.0)
        self.assertEqual(feats.loc[3, "has_skeptis_cue"], 1.0)
        self.assertEqual(feats.loc[4, "has_substantif_cue"], 1.0)
        self.assertEqual(feats.loc[5, "has_opini_cue"], 1.0)

    def test_04_anti_leakage_target_and_sampling_source(self) -> None:
        """Memastikan ekstraktor fitur tidak pernah membocorkan kolom label maupun sampling_source."""
        train_df = pd.DataFrame(
            {
                "author": ["@old_user", "@old_user", "@old_user"],
                "comment": ["satu", "dua", "tiga"],
                "likes": [1, 2, 3],
                "label": [0, 1, 2],
                "label_name": ["Opini_Umum", "Substantif", "Skeptis"],
                "sampling_source": ["acak_puncak", "booster_substantif", "booster_skeptis"],
            }
        )
        val_a = pd.DataFrame(
            {
                "author": ["@old_user", "@new_user"],
                "comment": ["empat", "lima"],
                "likes": [0, 10],
                "label": [0, 3],
                "label_name": ["Opini_Umum", "Agitatif"],
                "sampling_source": ["acak_puncak", "booster_agitatif"],
            }
        )
        val_b = val_a.copy()
        val_b["label"] = [3, 0]
        val_b["label_name"] = ["Agitatif", "Opini_Umum"]
        val_b["sampling_source"] = ["booster_skeptis", "acak_pra_lonjakan"]

        ext = MetadataFeatureExtractor()
        ext.fit(train_df)
        out_a = ext.transform(val_a)
        out_b = ext.transform(val_b)

        pd.testing.assert_frame_equal(out_a, out_b)
        self.assertEqual(out_a.loc[0, "author_comment_freq"], 3.0)
        self.assertEqual(out_a.loc[1, "author_comment_freq"], 1.0)

    def test_05_c01504_null_and_full_datasets(self) -> None:
        """Menguji penanganan aman baris C01504 (comment null) serta seluruh 1.200 & 31.402 baris."""
        labeled_path = PROJECT_ROOT / "data" / "labeled_final_1200.csv"
        master_path = PROJECT_ROOT / "data" / "data_master_31402.csv"

        df_labeled = pd.read_csv(labeled_path)
        self.assertEqual(len(df_labeled), 1200)
        self.assertEqual(df_labeled["id"].nunique(), 1200)
        labeled_feats = extract_metadata_features(df_labeled)
        self.assertFalse(labeled_feats.isna().any().any())
        self.assertTrue(np.all(np.isfinite(labeled_feats.to_numpy())))

        df_master = pd.read_csv(master_path)
        self.assertEqual(len(df_master), 31402)
        row_c01504 = df_master[df_master["id"] == "C01504"]
        self.assertEqual(len(row_c01504), 1)
        self.assertEqual(clean_text_classic(row_c01504["comment"].iloc[0]), "")
        self.assertEqual(clean_text_bert(row_c01504["comment"].iloc[0]), "")

        c01504_feats = extract_metadata_features(row_c01504)
        self.assertFalse(c01504_feats.isna().any().any())
        self.assertTrue(np.all(np.isfinite(c01504_feats.to_numpy())))
        self.assertEqual(c01504_feats["char_count"].iloc[0], 0.0)

        master_feats = extract_metadata_features(df_master)
        self.assertEqual(master_feats.shape, (31402, len(METADATA_FEATURE_COLUMNS)))
        self.assertFalse(master_feats.isna().any().any())
        self.assertTrue(np.all(np.isfinite(master_feats.to_numpy())))

    def test_06_agitatif_threshold_helper(self) -> None:
        """Memastikan helper threshold probabilitas kelas Agitatif bekerja akurat."""
        probs = np.array(
            [
                [0.60, 0.20, 0.10, 0.10],
                [0.45, 0.15, 0.05, 0.35],
                [0.10, 0.50, 0.05, 0.35],
            ]
        )
        default_preds = apply_agitatif_threshold(probs, agitatif_threshold=None)
        tuned_preds = apply_agitatif_threshold(probs, agitatif_threshold=0.33)
        np.testing.assert_array_equal(default_preds, np.array([0, 0, 1]))
        np.testing.assert_array_equal(tuned_preds, np.array([0, 3, 3]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
