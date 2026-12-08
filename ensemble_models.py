"""Эксперимент с ансамблем или полносвязной нейронной сетью."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from grader_contracts.ensembles import EnsembleInput, EnsembleResult


FEATURE_NAMES = [
    "Account_Balance",
    "Duration_of_Credit_monthly",
    "Payment_Status_of_Previous_Credit",
    "Purpose",
    "Credit_Amount",
    "Value_Savings_Stocks",
    "Length_of_current_employment",
    "Instalment_per_cent",
    "Sex_Marital_Status",
    "Guarantors",
    "Duration_in_Current_address",
    "Most_valuable_available_asset",
    "Age_years",
    "Concurrent_Credits",
    "Type_of_apartment",
    "No_of_Credits_at_this_Bank",
    "Occupation",
    "No_of_dependents",
    "Telephone",
    "Foreign_Worker",
]

CATEGORICAL_COLS = [
    "Account_Balance",
    "Payment_Status_of_Previous_Credit",
    "Purpose",
    "Value_Savings_Stocks",
    "Length_of_current_employment",
    "Sex_Marital_Status",
    "Guarantors",
    "Most_valuable_available_asset",
    "Concurrent_Credits",
    "Type_of_apartment",
    "Occupation",
]


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> CreditFeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        duration = df["Duration_of_Credit_monthly"].replace(0, 1)
        age = df["Age_years"].replace(0, 1)
        amount = df["Credit_Amount"].clip(lower=0)

        df["Monthly_Payment_Est"] = amount / duration
        df["Log_Credit_Amount"] = np.log1p(amount)
        df["Amount_per_Age"] = amount / age
        df["Duration_to_Age"] = duration / (age * 12.0)
        df["High_Instalment_Flag"] = (df["Instalment_per_cent"] >= 4).astype(float)
        df["No_Checking_Account"] = (df["Account_Balance"] == 4).astype(float)
        df["Risky_Checking_Account"] = (df["Account_Balance"] == 1).astype(float)
        return df


def _to_dataframe(features: object) -> pd.DataFrame:
    if isinstance(features, pd.DataFrame):
        return features.copy()
    arr = np.asarray(features)
    cols = FEATURE_NAMES[: arr.shape[1]] if arr.shape[1] <= len(FEATURE_NAMES) else None
    return pd.DataFrame(arr, columns=cols)


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    seed = int(data.random_seed)
    X_train = _to_dataframe(data.train_features)
    X_test = _to_dataframe(data.test_features)
    y_train = np.asarray(data.train_target).ravel()
    y_test = np.asarray(data.test_target).ravel()

    engineered_sample = CreditFeatureEngineer().transform(X_train.iloc[:1])
    cat_cols = [c for c in CATEGORICAL_COLS if c in engineered_sample.columns]
    num_cols = [c for c in engineered_sample.columns if c not in cat_cols]

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )

    estimators = [
        (
            "et",
            ExtraTreesClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=3,
                max_features="sqrt",
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
            ),
        ),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_leaf=4,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=seed + 1,
                n_jobs=1,
            ),
        ),
        (
            "gb",
            GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.04,
                max_depth=3,
                subsample=0.8,
                min_samples_leaf=5,
                random_state=seed + 2,
            ),
        ),
        (
            "mlp",
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=1.5,
                learning_rate_init=0.001,
                max_iter=400,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=15,
                random_state=seed + 3,
            ),
        ),
    ]

    stacking = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=0.5, random_state=seed),
        cv=5,
        stack_method="predict_proba",
        n_jobs=1,
    )

    model = Pipeline(
        steps=[
            ("fe", CreditFeatureEngineer()),
            ("prep", preprocessor),
            ("clf", stacking),
        ]
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return EnsembleResult(
        model_name="StackingClassifier (ExtraTrees + RandomForest + GradientBoosting + MLP)",
        probabilities=probabilities,
        predictions=predictions,
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        f1=float(f1_score(y_test, predictions, zero_division=0)),
    )
