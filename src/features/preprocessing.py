"""Pipeline de preprocesamiento y feature engineering de dominio (Fase 3).

Todo el preprocesamiento vive dentro de un ``Pipeline`` / ``ColumnTransformer``
de Scikit-learn para garantizar:
- Cero *data leakage*: ``fit`` solo se ejecuta sobre los datos de entrenamiento.
- Reproducibilidad en inferencia (Fase 4 FastAPI): las mismas transformaciones
  se aplican sobre nuevos registros, incluyendo categorías no vistas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID_COL: str = "sk_id_curr"
TARGET_COL: str = "target"
DAYS_EMPLOYED_ANOMALY: int = 365243


class DomainFeatureTransformer(BaseEstimator, TransformerMixin):
    """Transformador de features de dominio compatible con Scikit-learn.

    Operaciones:
    1. Si existe ``days_employed`` (en minúsculas o mayúsculas), marca la
       anomalía ``365243`` en ``days_employed_anom`` y la reemplaza por ``NaN``.
    2. Calcula (o recalcula de forma segura) ratios de negocio:
       - ``credit_income_ratio``: ``amt_credit / amt_income_total``
       - ``annuity_income_ratio``: ``amt_annuity / amt_income_total``
       - ``credit_goods_ratio``: ``amt_credit / amt_goods_price``
    3. Calcula ``ext_source_mean`` y ``ext_source_count`` a partir de
       ``ext_source_1``, ``ext_source_2`` y ``ext_source_3``.
    4. Reemplaza infinitos (``±inf``) por ``NaN`` en columnas numéricas.
    """

    def __init__(self, create_anom_flag: bool = True) -> None:
        self.create_anom_flag = create_anom_flag

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "DomainFeatureTransformer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X_df = pd.DataFrame(X).copy()
        else:
            X_df = X.copy()

        # Permitir columnas tanto en minúsculas (parquet) como en mayúsculas (raw/API)
        col_map = {c.lower(): c for c in X_df.columns}

        # 1. Anomalía DAYS_EMPLOYED == 365243
        days_emp_col = col_map.get("days_employed")
        if days_emp_col is not None:
            days_emp = pd.to_numeric(X_df[days_emp_col], errors="coerce")
            anom_mask = days_emp == DAYS_EMPLOYED_ANOMALY
            if self.create_anom_flag:
                X_df["days_employed_anom"] = anom_mask.astype(np.float64)
            X_df[days_emp_col] = days_emp.mask(anom_mask, np.nan)

        # 2. Ratios de negocio seguros
        def _safe_ratio(num_key: str, den_key: str, out_col: str) -> None:
            num_col = col_map.get(num_key)
            den_col = col_map.get(den_key)
            if num_col is not None and den_col is not None:
                num = pd.to_numeric(X_df[num_col], errors="coerce")
                den = pd.to_numeric(X_df[den_col], errors="coerce").replace(0, np.nan)
                X_df[out_col] = (num / den).replace([np.inf, -np.inf], np.nan)

        _safe_ratio("amt_credit", "amt_income_total", "credit_income_ratio")
        _safe_ratio("amt_annuity", "amt_income_total", "annuity_income_ratio")
        _safe_ratio("amt_credit", "amt_goods_price", "credit_goods_ratio")

        # 3. Promedio y conteo de fuentes externas (EXT_SOURCE_1/2/3)
        ext_cols = [col_map[k] for k in ("ext_source_1", "ext_source_2", "ext_source_3") if k in col_map]
        if ext_cols:
            ext_frame = X_df[ext_cols].apply(pd.to_numeric, errors="coerce")
            X_df["ext_source_count"] = ext_frame.notna().sum(axis=1).astype(np.float64)
            X_df["ext_source_mean"] = ext_frame.mean(axis=1, skipna=True)

        # 4. Asegurar que no queden infinitos en columnas numéricas
        num_cols = X_df.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 0:
            X_df[num_cols] = X_df[num_cols].replace([np.inf, -np.inf], np.nan)

        return X_df


def build_preprocessor(
    scale_numeric: bool = True,
    sparse_output: bool = False,
    create_anom_flag: bool = True,
) -> Pipeline:
    """Construye el Pipeline completo de features y preprocesamiento."""
    num_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=num_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_output)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipeline, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("domain_features", DomainFeatureTransformer(create_anom_flag=create_anom_flag)),
            ("column_transformer", column_transformer),
        ]
    )


def build_model_pipeline(
    estimator: BaseEstimator,
    scale_numeric: bool = True,
    sparse_output: bool = False,
    create_anom_flag: bool = True,
) -> Pipeline:
    """Encapsula el preprocesamiento y un estimador en un único ``Pipeline``."""
    preprocessor = build_preprocessor(
        scale_numeric=scale_numeric,
        sparse_output=sparse_output,
        create_anom_flag=create_anom_flag,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )
