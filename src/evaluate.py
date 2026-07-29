from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.features import FeatureBuilder
from src.train import ModelTrainer


class ModelEvaluator:
    def __init__(self):
        self.models_dir = Path("models")
        self.reports_dir = Path("reports")
        self.figures_dir = self.reports_dir / "figures"

        self.reports_dir.mkdir(exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    def load_data(self):
        loader = DataLoader()

        datasets = loader.load_all()

        datasets = DataPreprocessor(datasets).run()

        df = FeatureBuilder(datasets).build()

        trainer = ModelTrainer()

        return trainer.split_data(df)

    def load_model(self, model_name: str):
        return joblib.load(
            self.models_dir / f"{model_name}.joblib"
        )

    def evaluate_model(
        self,
        model,
        X_test,
        y_test,
    ):
        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": round(
                accuracy_score(y_test, predictions), 4
            ),
            "precision": round(
                precision_score(
                    y_test,
                    predictions,
                    zero_division=0,
                ),
                4,
            ),
            "recall": round(
                recall_score(
                    y_test,
                    predictions,
                    zero_division=0,
                ),
                4,
            ),
            "f1_score": round(
                f1_score(
                    y_test,
                    predictions,
                    zero_division=0,
                ),
                4,
            ),
            "roc_auc": round(
                roc_auc_score(
                    y_test,
                    probabilities,
                ),
                4,
            ),
        }

        return predictions, probabilities, metrics

    def save_metrics(self, metrics):
        with open(
            self.reports_dir / "metrics.json",
            "w",
        ) as file:
            json.dump(
                metrics,
                file,
                indent=4,
            )

    def save_classification_report(
        self,
        reports,
    ):
        with open(
            self.reports_dir / "classification_report.txt",
            "w",
        ) as file:
            for model_name, report in reports.items():
                file.write(
                    f"{model_name.upper()}\n"
                )
                file.write("=" * 60)
                file.write("\n")
                file.write(report)
                file.write("\n\n")

    def plot_confusion_matrix(
        self,
        y_test,
        predictions,
        model_name,
    ):
        fig, ax = plt.subplots(figsize=(5, 5))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            ax=ax,
        )

        plt.tight_layout()

        plt.savefig(
            self.figures_dir
            / f"confusion_matrix_{model_name}.png"
        )

        plt.close()

    def plot_roc_curve(
        self,
        y_test,
        probabilities,
        model_name,
    ):
        fig, ax = plt.subplots(figsize=(6, 5))

        RocCurveDisplay.from_predictions(
            y_test,
            probabilities,
            ax=ax,
        )

        plt.tight_layout()

        plt.savefig(
            self.figures_dir
            / f"roc_curve_{model_name}.png"
        )

        plt.close()

    def plot_precision_recall_curve(
        self,
        y_test,
        probabilities,
        model_name,
    ):
        fig, ax = plt.subplots(figsize=(6, 5))

        PrecisionRecallDisplay.from_predictions(
            y_test,
            probabilities,
            ax=ax,
        )

        plt.tight_layout()

        plt.savefig(
            self.figures_dir
            / f"precision_recall_curve_{model_name}.png"
        )

        plt.close()

    def plot_feature_importance(
        self,
        model,
        X_train,
    ):
        classifier = model.named_steps["classifier"]

        if not hasattr(
            classifier,
            "feature_importances_",
        ):
            return

        preprocessor = model.named_steps[
            "preprocessor"
        ]

        feature_names = preprocessor.get_feature_names_out()

        importance = classifier.feature_importances_

        importance = (
            pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": importance,
                }
            )
            .sort_values(
                "importance",
                ascending=False,
            )
            .head(15)
        )

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.barh(
            importance["feature"][::-1],
            importance["importance"][::-1],
        )

        plt.tight_layout()

        plt.savefig(
            self.figures_dir
            / "feature_importance.png"
        )

        plt.close()

    def run(self):
        trainer = ModelTrainer()

        (
            X_train,
            X_test,
            y_train,
            y_test,
        ) = self.load_data()

        metrics = {}

        reports = {}

        for model_name in [
            "logistic_regression",
            "random_forest",
        ]:
            model = self.load_model(
                model_name,
            )

            (
                predictions,
                probabilities,
                model_metrics,
            ) = self.evaluate_model(
                model,
                X_test,
                y_test,
            )

            metrics[model_name] = model_metrics

            reports[
                model_name
            ] = classification_report(
                y_test,
                predictions,
                zero_division=0,
            )

            self.plot_confusion_matrix(
                y_test,
                predictions,
                model_name,
            )

            self.plot_roc_curve(
                y_test,
                probabilities,
                model_name,
            )

            self.plot_precision_recall_curve(
                y_test,
                probabilities,
                model_name,
            )

            if (
                model_name
                == "random_forest"
            ):
                self.plot_feature_importance(
                    model,
                    X_train,
                )

        self.save_metrics(metrics)

        self.save_classification_report(
            reports,
        )

        print(
            "Evaluation completed successfully."
        )


def main():
    evaluator = ModelEvaluator()

    evaluator.run()


if __name__ == "__main__":
    main()