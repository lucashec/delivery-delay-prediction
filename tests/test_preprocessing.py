import pandas as pd
import pytest

from src.preprocessing import DataPreprocessor


@pytest.fixture
def datasets():
    return {
        "orders": pd.DataFrame(
            {
                "order_id": ["1", "2"],
                "customer_id": ["c1", "c2"],
                "order_purchase_timestamp": [
                    "2018-01-01",
                    "2018-01-02",
                ],
                "order_approved_at": [
                    "2018-01-01",
                    None,
                ],
                "order_delivered_carrier_date": [
                    None,
                    None,
                ],
                "order_delivered_customer_date": [
                    "2018-01-05",
                    "2018-01-06",
                ],
                "order_estimated_delivery_date": [
                    "2018-01-04",
                    "2018-01-07",
                ],
            }
        ),
        "customers": pd.DataFrame(
            {
                "customer_id": ["c1", "c2"],
                "customer_unique_id": ["u1", "u2"],
            }
        ),
        "products": pd.DataFrame(
            {
                "product_id": ["p1", "p2"],
            }
        ),
        "order_items": pd.DataFrame(),
        "payments": pd.DataFrame(),
        "sellers": pd.DataFrame(
            {
                "seller_id": ["s1", "s2"],
            }
        ),
        "geolocation": pd.DataFrame(),
    }


def test_convert_datetime_columns(datasets):
    preprocessor = DataPreprocessor(datasets)

    preprocessor.convert_datetime_columns()

    assert pd.api.types.is_datetime64_any_dtype(
        datasets["orders"]["order_purchase_timestamp"]
    )


def test_remove_duplicates():
    df = pd.DataFrame({"id": [1, 1, 2]})

    datasets = {
        "orders": df,
        "customers": pd.DataFrame(),
        "products": pd.DataFrame(),
        "order_items": pd.DataFrame(),
        "payments": pd.DataFrame(),
        "sellers": pd.DataFrame(),
        "geolocation": pd.DataFrame(),
    }

    preprocessor = DataPreprocessor(datasets)

    preprocessor.remove_duplicates()

    assert len(preprocessor.datasets["orders"]) == 2


def test_validate_primary_keys_success(datasets):
    preprocessor = DataPreprocessor(datasets)

    preprocessor.validate_primary_keys()


def test_validate_primary_keys_failure(datasets):
    datasets["customers"] = pd.DataFrame(
        {
            "customer_id": ["1", "1"],
            "customer_unique_id": ["a", "b"],
        }
    )

    preprocessor = DataPreprocessor(datasets)

    with pytest.raises(ValueError):
        preprocessor.validate_primary_keys()


def test_missing_values_report(datasets):
    preprocessor = DataPreprocessor(datasets)

    report = preprocessor.missing_values_report()

    assert not report.empty
    assert "missing" in report.columns


def test_run_returns_datasets(datasets):
    preprocessor = DataPreprocessor(datasets)

    result = preprocessor.run()

    assert isinstance(result, dict)
    assert "orders" in result