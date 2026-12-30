# Dataset — Credit Card Dataset for Clustering (`CC_GENERAL.csv`)

- **Fuente:** Kaggle — [`arjunbhasin2013/ccdata`](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata) (*Credit Card Dataset for Clustering*)
- **Dimensiones:** `8 950` registros (titulares de tarjeta de crédito) × `18` columnas (`17` numéricas + `1` identificador `CUST_ID`)
- **Unidad monetaria:** El archivo original no especifica divisa; los montos se reportan en unidades monetarias (`u. m.`).

## Diccionario de columnas y rol en el pipeline

| Columna | Descripción | Faltantes | Uso en el modelo |
|---|---|---:|---|
| `CUST_ID` | Identificador codificado del titular | 0 | Excluido (identificador) |
| `BALANCE` | Saldo registrado | 0 | **Entrada (`log1p` + `StandardScaler`)** |
| `ONEOFF_PURCHASES` | Compras de pago único | 0 | **Entrada (`log1p` + `StandardScaler`)** |
| `INSTALLMENTS_PURCHASES` | Compras en cuotas | 0 | **Entrada (`log1p` + `StandardScaler`)** |
| `CASH_ADVANCE` | Adelantos en efectivo | 0 | **Entrada (`log1p` + `StandardScaler`)** |
| `PAYMENTS` | Importe pagado | 0 | **Entrada (`log1p` + `StandardScaler`)** |
| `PURCHASES_FREQUENCY` | Frecuencia de compras | 0 | **Entrada (`StandardScaler`)** |
| `PRC_FULL_PAYMENT` | Proporción de periodos con pago completo | 0 | **Entrada (`StandardScaler`)** |
| `PURCHASES` | Importe total de compras (`≈ ONEOFF + INSTALLMENTS` en 99,79 %) | 0 | Solo interpretación (evita doble conteo) |
| `PURCHASES_TRX` | Número de compras (`Spearman = 0,92` con `PURCHASES_FREQUENCY`) | 0 | Solo interpretación (evita redundancia) |
| `BALANCE_FREQUENCY` | Frecuencia de actualización del saldo | 0 | Solo referencia |
| `ONEOFF_PURCHASES_FREQUENCY` | Frecuencia de pago único | 0 | Solo referencia |
| `PURCHASES_INSTALLMENTS_FREQUENCY` | Frecuencia de cuotas | 0 | Solo referencia |
| `CASH_ADVANCE_FREQUENCY` | Frecuencia de adelantos (`8` casos `> 1`) | 0 | Excluida del modelo por anomalía de rango |
| `CASH_ADVANCE_TRX` | Número de adelantos | 0 | Solo referencia |
| `CREDIT_LIMIT` | Límite de crédito asignado por el banco | 1 | Imputado por mediana; solo referencia |
| `MINIMUM_PAYMENTS` | Pago mínimo registrado | 313 | Imputado por mediana; solo referencia |
| `TENURE` | Antigüedad en meses (`> 75 %` tiene 12 meses) | 0 | Excluida por baja varianza |
