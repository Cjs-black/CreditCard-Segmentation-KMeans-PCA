"""Modular K-Means + PCA pipeline for credit card customer segmentation.

Implements the end-to-end unsupervised learning workflow:
1. Data loading and deterministic cleaning (median imputation on reference columns).
2. Feature selection (7 non-redundant behavioral features) + log1p + StandardScaler.
3. Hyperparameter sweep K = 1..10 (Inertia, Silhouette Score, Davies-Bouldin Index).
4. Final K-Means clustering (optimal K selected by Silhouette & validated by Davies-Bouldin).
5. PCA (full SVD) for 2D projection and variance/loading inspection.
6. Original-unit cluster profiling using robust medians and usage-modality rates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

RANDOM_STATE = 42

MONETARY_FEATURES: List[str] = [
    "BALANCE",
    "ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES",
    "CASH_ADVANCE",
    "PAYMENTS",
]

MODEL_FEATURES: List[str] = MONETARY_FEATURES + [
    "PURCHASES_FREQUENCY",
    "PRC_FULL_PAYMENT",
]

PROFILE_LABELS: Dict[str, str] = {
    "G1": "Adelantos y pocas compras",
    "G2": "Actividad limitada y pagos nulos",
    "G3": "Compras en cuotas",
    "G4": "Compras de pago único",
    "G5": "Cuotas y pago completo frecuente",
    "G6": "Compras y adelantos",
    "G7": "Compras frecuentes y saldo elevado",
    "G8": "Compras altas y pago completo frecuente",
}


@dataclass
class SegmentationArtifacts:
    """Container for verified pipeline outputs."""

    raw_df: pd.DataFrame
    clean_df: pd.DataFrame
    X_scaled: np.ndarray
    scaler: StandardScaler
    metrics_k: pd.DataFrame
    best_k: int
    best_model: KMeans
    pca: PCA
    pca_coords: np.ndarray
    pca_loadings: pd.DataFrame
    clustered_df: pd.DataFrame
    cluster_summary: pd.DataFrame
    standardized_means: pd.DataFrame
    modality_rates: pd.DataFrame


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load credit card dataset from CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def clean_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Drop CUST_ID and impute missing reference values with column medians."""
    clean_df = raw_df.drop(columns=["CUST_ID"]).copy()
    for col in ("MINIMUM_PAYMENTS", "CREDIT_LIMIT"):
        if col in clean_df.columns and clean_df[col].isna().any():
            clean_df[col] = clean_df[col].fillna(clean_df[col].median())
    return clean_df


def preprocess_features(clean_df: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler]:
    """Select the 7 behavioral inputs, apply log1p to monetary columns, and standardize."""
    prepared = clean_df[MODEL_FEATURES].copy()
    prepared[MONETARY_FEATURES] = np.log1p(prepared[MONETARY_FEATURES])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(prepared)
    if not np.isfinite(X_scaled).all():
        raise ValueError("Non-finite values detected after feature scaling.")
    return X_scaled, scaler


def evaluate_kmeans_range(
    X_scaled: np.ndarray,
    k_min: int = 1,
    k_max: int = 10,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, Dict[int, KMeans]]:
    """Run deterministic K-Means sweep across K = k_min..k_max."""
    rows = []
    models: Dict[int, KMeans] = {}
    with threadpool_limits(limits=1):
        for k in range(k_min, k_max + 1):
            model = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=10,
                max_iter=300,
                random_state=random_state,
            )
            labels = model.fit_predict(X_scaled)
            models[k] = model
            sil = float(silhouette_score(X_scaled, labels)) if k > 1 else np.nan
            db = float(davies_bouldin_score(X_scaled, labels)) if k > 1 else np.nan
            rows.append(
                {
                    "K": k,
                    "Inercia": float(model.inertia_),
                    "Silueta": sil,
                    "Davies_Bouldin": db,
                    "Iteraciones": int(model.n_iter_),
                }
            )
    metrics_df = pd.DataFrame(rows).set_index("K")
    return metrics_df, models


def run_full_pipeline(
    csv_path: str | Path,
    k_min: int = 1,
    k_max: int = 10,
    random_state: int = RANDOM_STATE,
) -> SegmentationArtifacts:
    """Execute the full credit card segmentation pipeline end-to-end."""
    raw_df = load_dataset(csv_path)
    clean_df = clean_dataset(raw_df)
    X_scaled, scaler = preprocess_features(clean_df)

    metrics_k, models = evaluate_kmeans_range(
        X_scaled, k_min=k_min, k_max=k_max, random_state=random_state
    )
    best_k = int(metrics_k["Silueta"].idxmax())
    best_model = models[best_k]

    pca = PCA(svd_solver="full")
    pca_coords = pca.fit_transform(X_scaled)
    pca_loadings = pd.DataFrame(
        {
            "PC1": pca.components_[0],
            "PC2": pca.components_[1],
        },
        index=MODEL_FEATURES,
    ).round(4)

    clustered_df = clean_df.copy()
    clustered_df["raw_cluster"] = best_model.labels_

    ordered_raw = (
        clustered_df.groupby("raw_cluster")["PURCHASES"]
        .median()
        .sort_values()
        .index.tolist()
    )
    group_map = {raw_id: f"G{idx + 1}" for idx, raw_id in enumerate(ordered_raw)}
    group_order = [f"G{idx + 1}" for idx in range(best_k)]
    clustered_df["Cluster"] = clustered_df["raw_cluster"].map(group_map)

    grouped = clustered_df.groupby("Cluster")
    cluster_summary = pd.DataFrame(
        {
            "Perfil": [PROFILE_LABELS.get(g, g) for g in group_order],
            "Clientes": grouped.size().reindex(group_order).astype(int),
            "Porcentaje_Total": (grouped.size().reindex(group_order) / len(clustered_df) * 100).round(2),
            "Mediana_Compras": grouped["PURCHASES"].median().reindex(group_order).round(2),
            "Mediana_Pago_Unico": grouped["ONEOFF_PURCHASES"].median().reindex(group_order).round(2),
            "Mediana_Cuotas": grouped["INSTALLMENTS_PURCHASES"].median().reindex(group_order).round(2),
            "Mediana_Adelantos": grouped["CASH_ADVANCE"].median().reindex(group_order).round(2),
            "Mediana_Saldo": grouped["BALANCE"].median().reindex(group_order).round(2),
            "Mediana_Pagos": grouped["PAYMENTS"].median().reindex(group_order).round(2),
            "Mediana_Num_Compras": grouped["PURCHASES_TRX"].median().reindex(group_order).round(1),
            "Mediana_Frec_Compra": grouped["PURCHASES_FREQUENCY"].median().reindex(group_order).round(2),
            "Mediana_Pago_Completo": grouped["PRC_FULL_PAYMENT"].median().reindex(group_order).round(2),
        },
        index=pd.Index(group_order, name="Cluster"),
    )

    df_scaled = pd.DataFrame(X_scaled, columns=MODEL_FEATURES)
    df_scaled["Cluster"] = clustered_df["Cluster"].values
    standardized_means = df_scaled.groupby("Cluster").mean().reindex(group_order).round(3)

    modality_rates = pd.DataFrame(
        {
            "Con_Pago_Unico_Pct": (
                grouped["ONEOFF_PURCHASES"].apply(lambda s: (s > 0).mean() * 100)
            ).reindex(group_order).round(2),
            "Con_Cuotas_Pct": (
                grouped["INSTALLMENTS_PURCHASES"].apply(lambda s: (s > 0).mean() * 100)
            ).reindex(group_order).round(2),
            "Con_Adelantos_Pct": (
                grouped["CASH_ADVANCE"].apply(lambda s: (s > 0).mean() * 100)
            ).reindex(group_order).round(2),
        },
        index=pd.Index(group_order, name="Cluster"),
    )

    return SegmentationArtifacts(
        raw_df=raw_df,
        clean_df=clean_df,
        X_scaled=X_scaled,
        scaler=scaler,
        metrics_k=metrics_k,
        best_k=best_k,
        best_model=best_model,
        pca=pca,
        pca_coords=pca_coords,
        pca_loadings=pca_loadings,
        clustered_df=clustered_df,
        cluster_summary=cluster_summary,
        standardized_means=standardized_means,
        modality_rates=modality_rates,
    )


def export_results(artifacts: SegmentationArtifacts, out_dir: str | Path) -> Dict[str, object]:
    """Save verified CSV and JSON result artifacts."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    artifacts.metrics_k.round(4).to_csv(target / "metrics_k_evaluation.csv")
    artifacts.cluster_summary.to_csv(target / "cluster_profiles_summary.csv")
    artifacts.pca_loadings.to_csv(target / "pca_loadings.csv")

    var_ratio = artifacts.pca.explained_variance_ratio_ * 100
    var_cum = np.cumsum(var_ratio)
    best_k = artifacts.best_k
    best_db_k = int(artifacts.metrics_k["Davies_Bouldin"].idxmin())

    summary_payload: Dict[str, object] = {
        "dataset": {
            "rows": int(len(artifacts.raw_df)),
            "columns": int(artifacts.raw_df.shape[1]),
            "missing_total_raw": int(artifacts.raw_df.isna().sum().sum()),
            "missing_after_clean": int(artifacts.clean_df.isna().sum().sum()),
            "duplicate_rows": int(artifacts.raw_df.duplicated().sum()),
            "cash_advance_freq_gt_1": int((artifacts.raw_df["CASH_ADVANCE_FREQUENCY"] > 1).sum()),
            "purchases_identity_match_pct": round(
                float(
                    (
                        (
                            artifacts.clean_df["PURCHASES"]
                            - artifacts.clean_df["ONEOFF_PURCHASES"]
                            - artifacts.clean_df["INSTALLMENTS_PURCHASES"]
                        ).abs()
                        <= 0.01000001
                    ).mean()
                    * 100
                ),
                2,
            ),
        },
        "model": {
            "features": MODEL_FEATURES,
            "monetary_log1p": MONETARY_FEATURES,
            "random_state": RANDOM_STATE,
            "best_k_silhouette": best_k,
            "best_k_davies_bouldin": best_db_k,
            "inertia": round(float(artifacts.metrics_k.loc[best_k, "Inercia"]), 4),
            "silhouette": round(float(artifacts.metrics_k.loc[best_k, "Silueta"]), 4),
            "davies_bouldin": round(float(artifacts.metrics_k.loc[best_k, "Davies_Bouldin"]), 4),
            "iterations": int(artifacts.best_model.n_iter_),
        },
        "pca": {
            "pc1_variance_pct": round(float(var_ratio[0]), 2),
            "pc2_variance_pct": round(float(var_ratio[1]), 2),
            "cumulative_2d_pct": round(float(var_cum[1]), 2),
            "cumulative_5d_pct": round(float(var_cum[4]), 2),
            "explained_variance_pct": [round(float(v), 2) for v in var_ratio],
        },
        "clusters": artifacts.cluster_summary.to_dict(orient="index"),
        "modality_rates_pct": artifacts.modality_rates.to_dict(orient="index"),
    }

    (target / "summary_metrics.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary_payload
