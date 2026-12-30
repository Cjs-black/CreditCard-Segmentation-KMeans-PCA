# Credit Card Customer Segmentation — K-Means & PCA

**Segmentación no supervisada de 8 950 clientes de tarjeta de crédito mediante K-Means en 7 dimensiones estandarizadas (`log1p` + `StandardScaler`) y visualización explicativa con Análisis de Componentes Principales (PCA).**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means%20%7C%20PCA-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Unsupervised ML](https://img.shields.io/badge/Machine%20Learning-Unsupervised%20Clustering-008475)
![Tests](https://img.shields.io/badge/Unit%20Tests-4%2F4%20Passing-1E7E6C)

---

## Resumen del Proyecto

Describir a los titulares de tarjeta de crédito únicamente por su volumen o número de compras oculta diferencias financieras críticas: dos clientes con exactamente **10 compras** pueden presentar hábitos opuestos de saldo, uso de cuotas, adelantos en efectivo y disciplina de pago completo.

Este proyecto implementa un pipeline reproducible de **aprendizaje no supervisado** sobre **8 950 clientes** (*Credit Card Dataset for Clustering*, Kaggle) que cubre el ciclo completo de ciencia de datos:

- **Auditoría de calidad y redundancia:** Detección de 314 valores faltantes (`MINIMUM_PAYMENTS`, `CREDIT_LIMIT`), 8 registros anómalos con `CASH_ADVANCE_FREQUENCY > 1`, colinealidad de compras (`PURCHASES ≈ ONEOFF_PURCHASES + INSTALLMENTS_PURCHASES` en el **99,79 %** de los casos) y fuerte correlación de Spearman (**0,92**) entre frecuencia y número de compras.
- **Ingeniería de características sin doble conteo:** Selección de **7 variables conductuales** no redundantes (`BALANCE`, `ONEOFF_PURCHASES`, `INSTALLMENTS_PURCHASES`, `CASH_ADVANCE`, `PAYMENTS`, `PURCHASES_FREQUENCY`, `PRC_FULL_PAYMENT`), aplicando compresión logarítmica **`np.log1p`** a los 5 montos asimétricos antes de **`StandardScaler`** para preservar valores extremos reales sin distorsionar la distancia euclidiana.
- **Selección objetiva de clústeres (`K = 1..10`):** Evaluación determinista (`k-means++`, `n_init=10`, `random_state=42`) con **Inercia (codo)**, **Coeficiente de Silueta** y **Índice de Davies-Bouldin**. **`K = 8`** optimiza simultáneamente la silueta (**`0,3260`**) y Davies-Bouldin (**`1,1363`**).
- **Visualización rigurosa con PCA:** K-Means entrena sobre el **100 % de las 7 variables estandarizadas**; PCA (`svd_solver="full"`) se utiliza exclusivamente para proyectar los segmentos en 2D (**`62,29 %`** de varianza explicada: `PC1 = 36,62 %`, `PC2 = 25,67 %`).
- **Perfilado robusto en unidades originales:** Interpretación de los 8 segmentos (`G1`–`G8`) usando **medianas** (resistentes a colas extremas) y porcentajes de uso por modalidad.

![Arquitectura del pipeline K-Means y PCA](docs/figures/fig01_flujo_proceso.png)

---

## Decisiones de Preprocesamiento y Análisis Exploratorio

| Hallazgo EDA | Evidencia cuantitativa | Decisión tomada |
|---|---|---|
| Asimetría severa y valores extremos reales | Mediana de compras `361,28` vs. media `1 003,20` (máx. `49 039,57`); `51,71 %` con adelantos en `0,00` | Conservar los 8 950 clientes y aplicar **`log1p`** + **`StandardScaler`** |
| Doble conteo de compras | `PURCHASES ≈ ONEOFF + INSTALLMENTS` en **`99,79 %`** | Entrenar con ambas modalidades por separado y reservar `PURCHASES` para interpretación |
| Redundancia frecuencia vs. conteo | Correlación de Spearman = **`0,92`** entre `PURCHASES_FREQUENCY` y `PURCHASES_TRX` | Usar `PURCHASES_FREQUENCY` en entrenamiento y `PURCHASES_TRX` para perfilado |
| Frecuencias fuera de `[0, 1]` | **`8`** clientes con `CASH_ADVANCE_FREQUENCY > 1` | Excluir dicha columna del modelo y conservar los registros usando el importe `CASH_ADVANCE` |

<p align="center">
  <img src="docs/figures/fig02c_correlacion_spearman.png" alt="Correlación de Spearman" width="48%">
  <img src="docs/figures/fig03_transformacion_saldo.png" alt="Transformación log1p y StandardScaler" width="48%">
</p>

---

## Evaluación de `K` (`1` a `10`) y Selección del Modelo

| `K` | Inercia | Silueta media (↑) | Davies-Bouldin (↓) | Iteraciones |
|---:|---:|---:|---:|---:|
| 2 | 45 233,13 | 0,2799 | 1,4771 | 9 |
| 3 | 36 280,85 | 0,2873 | 1,4208 | 9 |
| 4 | 30 332,96 | 0,3073 | 1,3074 | 13 |
| 5 | 26 882,80 | 0,2964 | 1,2758 | 15 |
| 6 | 23 604,23 | 0,3202 | 1,1498 | 31 |
| 7 | 21 092,42 | 0,3208 | 1,1460 | 10 |
| **8** | **19 449,29** | **0,3260** | **1,1363** | **8** |
| 9 | 17 894,57 | 0,3141 | 1,1443 | 16 |
| 10 | 16 530,59 | 0,3164 | 1,1632 | 59 |

![Evaluación de K: Codo, Silueta y Davies-Bouldin](docs/figures/fig04b_evaluacion_k.png)

---

## Proyección PCA y Perfiles de Clientes (`G1`–`G8`)

Los dos primeros componentes explican el **`62,29 %`** de la varianza (`PC1` contrapone frecuencia/cuotas frente a adelantos en efectivo; `PC2` concentra saldo y pagos).

![Proyección PCA 2D de los 8 segmentos](docs/figures/fig05_pca_grupos.png)

### Resumen cuantitativo por segmento (medianas en unidades originales)

| Grupo | Perfil identificado | Clientes | % Total | Compras | Pago único | Cuotas | Adelantos | Saldo | Pagos | N.º compras | Pago completo |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **G1** | Adelantos y pocas compras | 2 519 | 28,15 % | 0,00 | 0,00 | 0,00 | 1 359,18 | 1 631,39 | 866,87 | 0,0 | 0,00 |
| **G2** | Actividad limitada y pagos nulos | 278 | 3,11 % | 77,42 | 0,00 | 0,00 | 0,00 | 39,72 | **0,00** | 1,0 | 0,00 |
| **G3** | Compras en cuotas | 1 274 | 14,23 % | 309,45 | 0,00 | 295,58 | 0,00 | 95,07 | 400,78 | 10,0 | 0,00 |
| **G4** | Compras de pago único | 1 101 | 12,30 % | 370,00 | 363,71 | 0,00 | 0,00 | 372,71 | 534,74 | 3,0 | 0,00 |
| **G5** | Cuotas y pago completo frecuente | 681 | 7,61 % | 386,00 | 0,00 | 367,44 | 0,00 | 33,73 | 475,35 | 10,0 | **0,82** |
| **G6** | Compras y adelantos | 1 336 | 14,93 % | 967,94 | 387,39 | 416,45 | 1 361,73 | **2 250,26** | 1 657,09 | 16,0 | 0,00 |
| **G7** | Compras frecuentes y saldo elevado | 1 157 | 12,93 % | 1 684,29 | 890,90 | 546,51 | 0,00 | 1 179,16 | 1 453,12 | 25,0 | 0,00 |
| **G8** | Compras altas y pago completo frecuente | 604 | 6,75 % | **2 013,32** | 1 134,12 | 588,95 | 0,00 | 182,78 | 2 031,90 | 26,0 | **0,90** |

### Hallazgos clave
- **Mismo volumen, hábitos opuestos (`G3` vs. `G5`):** Ambos segmentos registran exactamente una mediana de **10 compras** en cuotas, pero `G3` acumula casi el triple de saldo (`95,07` vs. `33,73 u. m.`) con pago completo mediano `0,00`, mientras `G5` liquida su saldo completo en `0,82` de los periodos.
- **Coexistencia de modalidades (`G6`):** El `100 %` de sus integrantes utiliza adelantos en efectivo (`1 361,73 u. m.`) y el `92,07 %` compra también en cuotas, generando el saldo mediano más elevado de toda la cartera (`2 250,26 u. m.`).
- **Aislamiento de `G2`:** Aunque representa solo el `3,11 %` (`278` clientes), K-Means lo separa claramente debido a una mediana de pagos de `0,00 u. m.` (`-3,91` desviaciones estándar respecto al promedio).

<p align="center">
  <img src="docs/figures/fig05c_heatmap_perfiles.png" alt="Heatmap de perfiles estandarizados" width="49%">
  <img src="docs/figures/fig06_comparacion_g3_g5.png" alt="Comparación G3 vs G5" width="49%">
</p>

---

## Estructura del Repositorio

```text
CreditCard-Segmentation-KMeans-PCA/
├── run_segmentation.py                  # Script CLI reproducible (ejecuta pipeline y exporta resultados)
├── src/
│   ├── __init__.py
│   └── pipeline.py                      # Módulo completo de limpieza, escalamiento, K-Means, PCA y perfilado
├── tests/
│   └── test_pipeline.py                 # Pruebas unitarias de integridad, métricas K=8, PCA y perfiles
├── notebooks/
│   └── Segmentacion_KMeans_PCA.ipynb    # Cuaderno exploratorio completo con salidas y gráficos guardados
├── data/
│   ├── CC_GENERAL.csv                   # Dataset original (8 950 clientes, 18 columnas)
│   └── README_dataset.md                # Diccionario de variables y criterio de selección
├── results/
│   ├── metrics_k_evaluation.csv         # Barrido verificado K = 1..10
│   ├── cluster_profiles_summary.csv     # Medianas y tamaños de G1–G8
│   ├── pca_loadings.csv                 # Cargas de las 7 variables en PC1 y PC2
│   └── summary_metrics.json             # Resumen estructurado de todas las métricas
├── docs/
│   └── figures/                         # 13 gráficos científicos a 300 DPI
├── requirements.txt
└── .gitignore
```

---

## Cómo Ejecutar

### 1. Instalar dependencias
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Ejecutar el pipeline completo y regenerar métricas (`results/`)
```bash
python run_segmentation.py
```

### 3. Ejecutar pruebas unitarias automatizadas
```bash
python -m unittest discover -s tests -v
```

### 4. Explorar el cuaderno interactivo
Abrir [`notebooks/Segmentacion_KMeans_PCA.ipynb`](notebooks/Segmentacion_KMeans_PCA.ipynb) en Jupyter / VS Code o Google Colab (las 18 celdas de código incluyen sus salidas y gráficos renderizados).

---

## Limitaciones y Trabajo Futuro

- La silueta media (`0,3260`) no es un porcentaje de precisión: refleja una estructura interpretable con solapamiento natural entre segmentos vecinos en hábitos financieros continuos.
- Al tratarse de un corte estático sin fechas de vencimiento ni historial mensual, `PRC_FULL_PAYMENT = 0` admite pagos parciales puntuales y **no permite inferir morosidad ni causalidad**.
- Como extensión natural, conviene contrastar la estabilidad temporal de `K = 7` frente a `K = 8` en periodos posteriores e incorporar variables de vencimiento para análisis de riesgo crediticio.

---

## Stack Tecnológico

- **Lenguaje y manipulación de datos:** Python 3, NumPy, Pandas
- **Machine Learning:** scikit-learn (`KMeans`, `PCA`, `StandardScaler`, `silhouette_score`, `davies_bouldin_score`)
- **Visualización:** Matplotlib, Seaborn
- **Calidad y reproducibilidad:** `unittest`, `threadpoolctl`, Jupyter Notebook

---

## Autor

**Carlos Javier Rosales Arocutipa**  
Ingeniería de Sistemas — Universidad Nacional del Altiplano (UNA-Puno)  
[LinkedIn](https://www.linkedin.com/in/carlos-rosales-dev) · [GitHub](https://github.com/Cjs-black)
