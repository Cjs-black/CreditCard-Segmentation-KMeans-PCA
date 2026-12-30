"""CLI entrypoint to run the full K-Means + PCA customer segmentation pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline import export_results, run_full_pipeline

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run credit card customer segmentation (K-Means + PCA) and export verified results."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=BASE_DIR / "data" / "CC_GENERAL.csv",
        help="Path to CC_GENERAL.csv dataset.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=BASE_DIR / "results",
        help="Output directory for CSV/JSON results.",
    )
    args = parser.parse_args()

    print("=" * 72)
    print(" CREDIT CARD CUSTOMER SEGMENTATION — K-MEANS & PCA PIPELINE")
    print("=" * 72)

    artifacts = run_full_pipeline(args.data)
    summary = export_results(artifacts, args.out)

    m = summary["model"]
    p = summary["pca"]
    print(f"Clientes analizados : {summary['dataset']['rows']:,}")
    print(f"Variables de entrada: {len(m['features'])} (log1p en 5 montos + StandardScaler)")
    print(f"K óptimo (Silueta)  : K = {m['best_k_silhouette']} (Silueta = {m['silhouette']:.4f}, DB = {m['davies_bouldin']:.4f})")
    print(f"Varianza PCA (2D)   : {p['cumulative_2d_pct']:.2f}% (PC1={p['pc1_variance_pct']:.2f}%, PC2={p['pc2_variance_pct']:.2f}%)")
    print("\nResumen de segmentos (medianas en unidades originales):")
    print(artifacts.cluster_summary[["Perfil", "Clientes", "Porcentaje_Total", "Mediana_Compras", "Mediana_Saldo", "Mediana_Pago_Completo"]].to_string())
    print(f"\n[OK] Resultados exportados en: {args.out}")


if __name__ == "__main__":
    main()
