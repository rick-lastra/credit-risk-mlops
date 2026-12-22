"""Pruebas unitarias para el transformador de features y preprocesamiento."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.preprocessing import (
    DAYS_EMPLOYED_ANOMALY,
    DomainFeatureTransformer,
    build_preprocessor,
)


def _sample_lowercase_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "days_employed": [DAYS_EMPLOYED_ANOMALY, -1200, -365, np.nan],
            "amt_credit": [300000.0, 500000.0, 200000.0, np.nan],
            "amt_income_total": [100000.0, 0.0, np.nan, 80000.0],
            "amt_annuity": [15000.0, 25000.0, 10000.0, np.nan],
            "amt_goods_price": [250000.0, 0.0, 200000.0, np.nan],
            "ext_source_1": [0.8, np.nan, 0.4, np.nan],
            "ext_source_2": [0.6, 0.5, np.nan, np.nan],
            "ext_source_3": [0.7, np.nan, np.nan, np.nan],
            "name_contract_type": ["Cash loans", "Revolving loans", "Cash loans", "Cash loans"],
            "code_gender": ["M", "F", "F", "M"],
        }
    )


def test_days_employed_anomaly_lowercase() -> None:
    df = _sample_lowercase_df()
    transformed = DomainFeatureTransformer(create_anom_flag=True).fit_transform(df)

    assert "days_employed_anom" in transformed.columns
    assert transformed.loc[0, "days_employed_anom"] == 1.0
    assert np.isnan(transformed.loc[0, "days_employed"])

    assert transformed.loc[1, "days_employed_anom"] == 0.0
    assert transformed.loc[1, "days_employed"] == -1200.0
    assert transformed.loc[3, "days_employed_anom"] == 0.0
    assert np.isnan(transformed.loc[3, "days_employed"])


def test_days_employed_anomaly_uppercase_and_no_flag() -> None:
    df = pd.DataFrame({"DAYS_EMPLOYED": [DAYS_EMPLOYED_ANOMALY, -500]})
    transformed = DomainFeatureTransformer(create_anom_flag=False).fit_transform(df)

    assert "days_employed_anom" not in transformed.columns
    assert np.isnan(transformed.loc[0, "DAYS_EMPLOYED"])
    assert transformed.loc[1, "DAYS_EMPLOYED"] == -500.0


def test_ratios_safe_against_zeros_nulls_and_infinities() -> None:
    df = _sample_lowercase_df()
    df.loc[2, "amt_credit"] = np.inf
    df.loc[3, "amt_annuity"] = -np.inf

    transformed = DomainFeatureTransformer().fit_transform(df)

    # Fila 0: valores válidos
    assert np.isclose(transformed.loc[0, "credit_income_ratio"], 3.0)
    assert np.isclose(transformed.loc[0, "annuity_income_ratio"], 0.15)
    assert np.isclose(transformed.loc[0, "credit_goods_ratio"], 1.2)

    # Fila 1: denominadores cero -> NaN (no inf)
    assert np.isnan(transformed.loc[1, "credit_income_ratio"])
    assert np.isnan(transformed.loc[1, "annuity_income_ratio"])
    assert np.isnan(transformed.loc[1, "credit_goods_ratio"])

    # Ninguna columna numérica debe contener ±inf
    num_values = transformed.select_dtypes(include=[np.number]).to_numpy()
    assert not np.isinf(num_values).any()


def test_ext_source_aggregations() -> None:
    df = _sample_lowercase_df()
    transformed = DomainFeatureTransformer().fit_transform(df)

    assert transformed.loc[0, "ext_source_count"] == 3.0
    assert np.isclose(transformed.loc[0, "ext_source_mean"], 0.7)

    assert transformed.loc[1, "ext_source_count"] == 1.0
    assert np.isclose(transformed.loc[1, "ext_source_mean"], 0.5)

    assert transformed.loc[3, "ext_source_count"] == 0.0
    assert np.isnan(transformed.loc[3, "ext_source_mean"])


def test_preprocessor_handles_unseen_categories() -> None:
    train_df = _sample_lowercase_df()
    test_df = pd.DataFrame(
        {
            "days_employed": [-900, DAYS_EMPLOYED_ANOMALY],
            "amt_credit": [180000.0, 240000.0],
            "amt_income_total": [90000.0, 120000.0],
            "amt_annuity": [9000.0, 12000.0],
            "amt_goods_price": [180000.0, 200000.0],
            "ext_source_1": [0.55, np.nan],
            "ext_source_2": [0.65, 0.40],
            "ext_source_3": [0.75, np.nan],
            "name_contract_type": ["Auto loans UNSEEN", "Mortgage UNSEEN"],
            "code_gender": ["XNA_UNSEEN", "F"],
        }
    )

    preprocessor = build_preprocessor(scale_numeric=True, sparse_output=False)
    X_train = preprocessor.fit_transform(train_df)
    X_test = preprocessor.transform(test_df)

    assert X_test.shape == (len(test_df), X_train.shape[1])
    assert not np.isnan(X_test).any()
    assert not np.isinf(X_test).any()
