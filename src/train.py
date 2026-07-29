from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.features import FeatureBuilder


class ModelTrainer:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models_dir = Path("models")
        self.models_dir.mkdir(exist_ok=True)

    def split_data(self, df: pd.DataFrame):
        X = df.drop(columns=["is_delayed"])
        y = df["is_delayed"]

        return train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=self.random_state,
            stratify=y,
        )

    def build_preprocessor(self, X: pd.DataFrame):
        categorical = X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        numerical = X.select_dtypes(
            include=["number", "bool"]
        ).columns.tolist()

        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                    ),
                ),
            ]
        )

        return ColumnTransformer(
            [
                (
                    "num",
                    numeric_pipeline,
                    numerical,
                ),
                (
                    "cat",
                    categorical_pipeline,
                    categorical,
                ),
            ]
        )

    def build_models(self):
        return {
            "logistic_regression": LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                class_weight="balanced",
            ),
            "random_forest": RandomForestClassifier(
                random_state=self.random_state,
                n_estimators=300,
                class_weight="balanced",
                n_jobs=-1,
            ),
        }

    def evaluate(self, model, X_test, y_test):
        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        return {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test,
                predictions,
                zero_division=0,
            ),
            "recall": recall_score(
                y_test,
                predictions,
                zero_division=0,
            ),
            "f1": f1_score(
                y_test,
                predictions,
                zero_division=0,
            ),
            "roc_auc": roc_auc_score(
                y_test,
                probabilities,
            ),
            "classification_report": classification_report(
                y_test,
                predictions,
                zero_division=0,
            ),
        }

    def save_model(self, model, filename):
        joblib.dump(
            model,
            self.models_dir / filename,
        )

    def train(self, df: pd.DataFrame):
        X_train, X_test, y_train, y_test = self.split_data(df)

        preprocessor = self.build_preprocessor(X_train)

        results = {}

        for name, estimator in self.build_models().items():
            pipeline = Pipeline(
                [
                    ("preprocessor", preprocessor),
                    ("classifier", estimator),
                ]
            )

            pipeline.fit(
                X_train,
                y_train,
            )

            metrics = self.evaluate(
                pipeline,
                X_test,
                y_test,
            )

            self.save_model(
                pipeline,
                f"{name}.joblib",
            )

            results[name] = {
                "model": pipeline,
                "metrics": metrics,
            }

        return results


def main():
    loader = DataLoader()

    datasets = loader.load_all()

    datasets = DataPreprocessor(
        datasets,
    ).run()

    df = FeatureBuilder(
        datasets,
    ).build()

    trainer = ModelTrainer()

    results = trainer.train(df)

    for model_name, result in results.items():
        print("=" * 60)
        print(model_name.upper())

        for metric, value in result["metrics"].items():
            if metric == "classification_report":
                print()
                print(value)
            else:
                print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()