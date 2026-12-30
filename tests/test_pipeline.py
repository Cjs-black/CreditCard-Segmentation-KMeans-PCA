"""Automated unit tests for the K-Means + PCA customer segmentation pipeline."""

from pathlib import Path
import unittest

import numpy as np

from src.pipeline import MODEL_FEATURES, run_full_pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "CC_GENERAL.csv"


class TestCreditCardSegmentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.artifacts = run_full_pipeline(DATA_PATH)

    def test_dataset_integrity_and_scaling(self) -> None:
        self.assertEqual(len(self.artifacts.raw_df), 8950)
        self.assertEqual(self.artifacts.clean_df.isna().sum().sum(), 0)
        self.assertEqual(self.artifacts.X_scaled.shape, (8950, len(MODEL_FEATURES)))
        self.assertTrue(np.isfinite(self.artifacts.X_scaled).all())

    def test_optimal_k_and_metrics(self) -> None:
        self.assertEqual(self.artifacts.best_k, 8)
        best_db_k = int(self.artifacts.metrics_k["Davies_Bouldin"].idxmin())
        self.assertEqual(best_db_k, 8)

        sil = float(self.artifacts.metrics_k.loc[8, "Silueta"])
        db = float(self.artifacts.metrics_k.loc[8, "Davies_Bouldin"])
        self.assertAlmostEqual(sil, 0.3260, places=3)
        self.assertAlmostEqual(db, 1.1363, places=3)

    def test_pca_variance_explained(self) -> None:
        cum_2d = float(np.sum(self.artifacts.pca.explained_variance_ratio_[:2]) * 100)
        self.assertAlmostEqual(cum_2d, 62.29, places=1)

    def test_cluster_partition_and_behavioral_contrasts(self) -> None:
        summary = self.artifacts.cluster_summary
        self.assertEqual(len(summary), 8)
        self.assertEqual(int(summary["Clientes"].sum()), 8950)

        # G3 vs G5 share identical median purchase count (10) but opposite payment discipline
        self.assertEqual(float(summary.loc["G3", "Mediana_Num_Compras"]), 10.0)
        self.assertEqual(float(summary.loc["G5", "Mediana_Num_Compras"]), 10.0)
        self.assertGreater(
            float(summary.loc["G5", "Mediana_Pago_Completo"]),
            float(summary.loc["G3", "Mediana_Pago_Completo"]),
        )
        # G2 isolates low-activity holders with zero median payments
        self.assertEqual(float(summary.loc["G2", "Mediana_Pagos"]), 0.0)


if __name__ == "__main__":
    unittest.main()
