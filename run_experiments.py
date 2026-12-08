import json
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from ensemble_models import (
    CATEGORICAL_COLS,
    CreditFeatureEngineer,
    run_ensemble_experiment,
)
from grader_contracts.ensembles import EnsembleInput
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler


def make_preprocessor(sample_df: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in CATEGORICAL_COLS if c in sample_df.columns]
    num_cols = [c for c in sample_df.columns if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )


def main() -> None:
    seed = 42
    df = pd.read_csv("german.csv", sep=";")
    X = df.drop(columns=["Creditability"])
    y = df["Creditability"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )

    sample = CreditFeatureEngineer().transform(X_train.iloc[:1])

    candidates = {
        "RandomForest (baseline)": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1),
        "ExtraTrees (tuned)": ExtraTreesClassifier(n_estimators=300, max_depth=12, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=1),
        "AdaBoost": AdaBoostClassifier(n_estimators=150, learning_rate=0.1, random_state=seed),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.04, max_depth=3, subsample=0.8, random_state=seed),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.04, max_leaf_nodes=15, random_state=seed),
        "MLPClassifier (64, 32)": MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.5, max_iter=400, early_stopping=True, random_state=seed),
        "VotingClassifier (soft)": VotingClassifier(
            estimators=[
                ("et", ExtraTreesClassifier(n_estimators=300, max_depth=12, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=1)),
                ("gb", GradientBoostingClassifier(n_estimators=150, learning_rate=0.04, max_depth=3, subsample=0.8, random_state=seed)),
                ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.5, max_iter=400, early_stopping=True, random_state=seed)),
            ],
            voting="soft",
        ),
    }

    print("| Модель | ROC-AUC | Accuracy | Precision | Recall | F1 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")

    all_runs = []
    for name, clf in candidates.items():
        pipe = Pipeline([("fe", CreditFeatureEngineer()), ("prep", make_preprocessor(sample)), ("clf", clf)])
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        metrics = {
            "model_name": name,
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        }
        all_runs.append(metrics)
        print(f"| {name} | {metrics['roc_auc']:.4f} | {metrics['accuracy']:.4f} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} |")

    # Запуск целевой контрактной функции
    contract_input = EnsembleInput(
        train_features=X_train,
        train_target=y_train,
        test_features=X_test,
        test_target=y_test,
        random_seed=seed,
    )
    final_res = run_ensemble_experiment(contract_input)
    final_metrics = {
        "model_name": final_res.model_name,
        "roc_auc": round(final_res.roc_auc, 4),
        "accuracy": round(final_res.accuracy, 4),
        "precision": round(final_res.precision, 4),
        "recall": round(final_res.recall, 4),
        "f1": round(final_res.f1, 4),
    }
    print(f"| **{final_metrics['model_name']}** | **{final_metrics['roc_auc']:.4f}** | **{final_metrics['accuracy']:.4f}** | **{final_metrics['precision']:.4f}** | **{final_metrics['recall']:.4f}** | **{final_metrics['f1']:.4f}** |")

    output = {
        "random_seed": seed,
        "split": {"test_size": 0.25, "stratify": True, "n_train": len(X_train), "n_test": len(X_test)},
        "selected_model": final_metrics,
        "experiments": all_runs + [final_metrics],
    }

    with open("experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("\nФайл experiment_results.json успешно сохранён.")


if __name__ == "__main__":
    main()
