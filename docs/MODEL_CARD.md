# Model Card — Home Credit Default Risk (`lightgbm`)

## 1. Resumen del modelo

| Campo | Valor |
| :--- | :--- |
| **Nombre / familia** | `lightgbm` (Gradient Boosted Decision Trees — `LGBMClassifier`) |
| **Versión** | `v20261221_233310` |
| **MLflow Run ID** | `676df2aa82b44d2ab86ab4c97950946e` (experimento: `home-credit-risk`) |
| **Tarea** | Clasificación binaria — probabilidad de impago de crédito al consumo (`target ∈ {0, 1}`) |
| **Número de features** | `64` (solicitud actual + buró + solicitudes previas + historial de cuotas) |
| **Umbral de decisión** | `0.66` (optimizado por F1-Score sobre validación; default `0.50`) |
| **Bandas de riesgo API** | `LOW`: `< 0.33` · `MEDIUM`: `[0.33, 0.66)` · `HIGH`: `≥ 0.66` |
| **Autor / fecha** | Ricardo Alejandro Lastra Dueñas · Diciembre 2026 |

---

## 2. Uso previsto y fuera de alcance

- **Uso previsto:** apoyar el análisis de riesgo crediticio como insumo de scoring (priorización de revisión manual, segmentación por banda de riesgo o calibración de políticas de aprobación) en entornos educativos, de portafolio MLOps y pruebas controladas.
- **Fuera de alcance:** no debe utilizarse como decisión automatizada única de aprobación o rechazo de crédito en producción real sin validación regulatoria, auditoría de equidad (*fairness*), calibración sobre cartera vigente y supervisión humana (*human-in-the-loop*).

---

## 3. Datos y esquema de validación

- **Fuente:** dataset público **Home Credit Default Risk** (tablas `application_train`, `bureau`, `previous_application` e `installments_payments`).
- **Muestreo reproducible:** muestra estratificada de **50,000 clientes** (`random_state=42`) preservando la tasa real de impago (~**8.07%**). Las tablas hijas se filtraron por `SK_ID_CURR` y se agregaron en SQL (`sql/extract_features.sql`).
- **Partición y CV:** split estratificado **80/20** (`10,000` registros en *Test* reservado, `8.07%` positivos) + `StratifiedKFold(n_splits=5)` sobre *Train*.
- **Preprocesamiento sin *data leakage*:** encapsulado en un `Pipeline` de Scikit-learn (`DomainFeatureTransformer` → imputación mediana/moda → escalado opcional → `OneHotEncoder(handle_unknown="ignore")`). Incluye detección de la anomalía `DAYS_EMPLOYED == 365243` (`days_employed_anom` + `NaN`) y ratios protegidos contra ceros e infinitos.

---

## 4. Desempeño cuantitativo

### Comparativa de modelos candidatos (CV vs. Test)

| Modelo | CV ROC-AUC | CV PR-AUC | Gap PR-AUC | Test ROC-AUC | Test PR-AUC | Umbral óptimo | Test F1 (`0.50`) | Test F1 (óptimo) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LogisticRegression | 0.7538 ± 0.0111 | 0.2370 ± 0.0146 | 0.0055 | 0.7506 | 0.2259 | 0.675 | 0.2573 | 0.2833 |
| HistGradientBoosting | 0.7498 ± 0.0105 | 0.2339 ± 0.0167 | 0.1760 | 0.7452 | 0.2131 | 0.645 | 0.2735 | 0.2819 |
| XGBoost | 0.7577 ± 0.0108 | 0.2450 ± 0.0156 | 0.1813 | 0.7518 | 0.2292 | 0.625 | 0.2703 | 0.2917 |
| **LightGBM (seleccionado)** | **0.7581 ± 0.0105** | **0.2465 ± 0.0151** | **0.0932** | **0.7520** | **0.2301** | **0.660** | **0.2651** | **0.2963** |

### Efecto del ajuste de umbral en Test (`n = 10,000`)

| Umbral | TN | FP | FN | TP | Precision | Recall | F1-Score |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` (default) | 6,544 | 2,649 | 279 | 528 | 0.1662 | 0.6543 | 0.2651 |
| **`0.66` (óptimo)** | **8,183** | **1,010** | **491** | **316** | **0.2383** | **0.3916** | **0.2963** |

> **Lectura de negocio:** subir el umbral de `0.50` a `0.66` reduce los falsos positivos en **62%** (`2,649` → `1,010`), a cambio de perder recall (`0.654` → `0.392`). En un banco real el umbral óptimo debe calibrarse según el **costo asimétrico** entre un impago no detectado (FN) y una solicitud rechazada innecesariamente (FP).

---

## 5. Limitaciones, sesgos y riesgos

- **Muestra histórica y tamaño local:** entrenado con 50K clientes del dataset histórico de Home Credit; puede no reflejar cambios macroeconómicos recientes ni comportamientos de otras geografías/monedas.
- **Brecha de generalización (*gap*):** `LightGBM` presenta `gap_pr_auc = 0.0932` (inferior a `XGBoost` `0.1813` y `HistGradientBoosting` `0.1760`, aunque mayor que `LogisticRegression` `0.0055`), señal de leve sobreajuste esperable en árboles.
- **Variables sensibles:** el dataset original incluye `code_gender` y `age_years`. Antes de un uso regulado se debe evaluar *fairness* entre subgrupos y considerar excluir o mitigar atributos protegidos según normativa local.
- **Calibración y explicabilidad:** no se incluye calibración post-hoc (Platt/isotónica) ni explicaciones locales por cliente (SHAP) en el payload de respuesta de la API.

---

## 6. Monitoreo y mantenimiento recomendados

1. **Trazabilidad:** registrar `X-Request-ID`, versión del modelo, latencia, tasa de nulos en `ext_source_*` y distribución de probabilidades por banda de riesgo (`LOW`/`MEDIUM`/`HIGH`).
2. **Detección de *data drift*:** evaluar PSI / test KS de forma semanal sobre variables clave (`ext_source_2`, `ext_source_3`, `credit_income_ratio`, `amt_credit`, `age_years`).
3. **Reentrenamiento:** ejecutar periódicamente `src.models.train` y `src.models.evaluate` con etiquetas maduras de mora real, comparando el candidato en *shadow mode* antes de reemplazar `artifacts/`.
