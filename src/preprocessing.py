from __future__ import annotations

import logging
from typing import Dict

import pandas as pd

logger = logging.getLogger(__name__)


class DataPreprocessor:
    DATE_COLUMNS = {
        "orders": [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ]
    }

    PRIMARY_KEYS = {
        "orders": "order_id",
        "customers": "customer_id",
        "products": "product_id",
        "order_items": None,
        "payments": None,
        "sellers": "seller_id",
        "geolocation": None,
    }

    def __init__(self, datasets: Dict[str, pd.DataFrame]):
        self.datasets = datasets

    def convert_datetime_columns(self) -> None:
        for dataset, columns in self.DATE_COLUMNS.items():
            if dataset not in self.datasets:
                continue

            df = self.datasets[dataset]

            for column in columns:
                if column in df.columns:
                    df[column] = pd.to_datetime(
                        df[column],
                        errors="coerce",
                    )

    def remove_duplicates(self) -> None:
        for name, df in self.datasets.items():
            before = len(df)
            self.datasets[name] = df.drop_duplicates()
            removed = before - len(self.datasets[name])

            if removed:
                logger.info(
                    "Removed %s duplicated rows from %s",
                    removed,
                    name,
                )

    def validate_primary_keys(self) -> None:
        for dataset, pk in self.PRIMARY_KEYS.items():
            if pk is None or dataset not in self.datasets:
                continue

            duplicated = self.datasets[dataset][pk].duplicated()

            if duplicated.any():
                raise ValueError(
                    f"Dataset '{dataset}' contains duplicated primary key '{pk}'."
                )

    def missing_values_report(self) -> pd.DataFrame:
        rows = []

        for dataset, df in self.datasets.items():
            for column in df.columns:
                missing = df[column].isna().sum()

                if missing == 0:
                    continue

                rows.append(
                    {
                        "dataset": dataset,
                        "column": column,
                        "missing": missing,
                        "missing_pct": round(
                            missing / len(df) * 100,
                            2,
                        ),
                    }
                )

        return pd.DataFrame(rows)

    def run(self) -> Dict[str, pd.DataFrame]:
        self.convert_datetime_columns()
        self.remove_duplicates()
        self.validate_primary_keys()

        return self.datasets