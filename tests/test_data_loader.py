from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import DataLoader
from src.config import REQUIRED_FILES


@pytest.fixture
def loader():
    return DataLoader()


def test_load_all_returns_dictionary(loader):
    datasets = loader.load_all()

    assert isinstance(datasets, dict)


def test_all_required_datasets_are_loaded(loader):
    datasets = loader.load_all()

    for dataset in REQUIRED_FILES:
        assert dataset in datasets


def test_loaded_objects_are_dataframes(loader):
    datasets = loader.load_all()

    for df in datasets.values():
        assert isinstance(df, pd.DataFrame)


def test_orders_dataset_contains_required_columns(loader):
    orders = loader.load_dataset("orders")

    assert "order_id" in orders.columns
    assert "customer_id" in orders.columns
    assert "order_purchase_timestamp" in orders.columns


def test_customers_dataset_contains_required_columns(loader):
    customers = loader.load_dataset("customers")

    assert "customer_id" in customers.columns
    assert "customer_unique_id" in customers.columns


def test_products_dataset_contains_required_columns(loader):
    products = loader.load_dataset("products")

    assert "product_id" in products.columns


def test_orders_dataset_is_not_empty(loader):
    orders = loader.load_dataset("orders")

    assert len(orders) > 0


def test_invalid_dataset_name_raises_exception(loader):
    with pytest.raises(ValueError):
        loader.load_dataset("invalid_dataset")


def test_missing_directory_raises_file_not_found():
    loader = DataLoader(
        data_dir=Path("directory_that_does_not_exist")
    )

    with pytest.raises(FileNotFoundError):
        loader.load_all()
def get_dataset_info(self) -> pd.DataFrame:
    datasets = self.load_all()
    summary = []
    for name, df in datasets.items():
        summary.append(
            {
                "dataset": name,
                "rows": len(df),
                "columns": len(df.columns),
                "memory_mb": round(
                    df.memory_usage(deep=True).sum() / (1024**2),
                    2,
                ),
            }
        )

    return pd.DataFrame(summary)