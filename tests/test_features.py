import pandas as pd

from src.features import FeatureBuilder


def build_datasets():
    return {
        "orders": pd.DataFrame(
            {
                "order_id": ["1"],
                "customer_id": ["c1"],
                "order_purchase_timestamp": [pd.Timestamp("2018-01-01 10:00:00")],
                "order_delivered_customer_date": [pd.Timestamp("2018-01-05")],
                "order_estimated_delivery_date": [pd.Timestamp("2018-01-04")],
                "order_approved_at": [pd.Timestamp("2018-01-01 11:00:00")],
                "order_delivered_carrier_date": [pd.Timestamp("2018-01-02")],
            }
        ),
        "customers": pd.DataFrame(
            {
                "customer_id": ["c1"],
                "customer_unique_id": ["u1"],
                "customer_state": ["SP"],
            }
        ),
        "order_items": pd.DataFrame(
            {
                "order_id": ["1"],
                "order_item_id": [1],
                "product_id": ["p1"],
                "seller_id": ["s1"],
                "price": [120.0],
                "freight_value": [15.0],
            }
        ),
        "products": pd.DataFrame(
            {
                "product_id": ["p1"],
                "product_weight_g": [1000],
                "product_length_cm": [20],
                "product_height_cm": [10],
                "product_width_cm": [5],
            }
        ),
        "payments": pd.DataFrame(
            {
                "order_id": ["1"],
                "payment_type": ["credit_card"],
                "payment_installments": [3],
                "payment_value": [135.0],
            }
        ),
        "sellers": pd.DataFrame(
            {
                "seller_id": ["s1"],
                "seller_state": ["SP"],
            }
        ),
        "geolocation": pd.DataFrame(),
    }


def test_create_target():
    builder = FeatureBuilder(build_datasets())

    builder.create_target()

    orders = builder.datasets["orders"]

    assert orders["is_delayed"].iloc[0] == 1


def test_merge_datasets():
    builder = FeatureBuilder(build_datasets())

    builder.create_target()

    df = builder.merge_datasets()

    assert len(df) == 1
    assert "payment_value" in df.columns
    assert "customer_state" in df.columns
    assert "seller_state" in df.columns


def test_create_features():
    builder = FeatureBuilder(build_datasets())

    builder.create_target()

    df = builder.merge_datasets()

    df = builder.create_features(df)

    assert "purchase_year" in df.columns
    assert "purchase_month" in df.columns
    assert "purchase_hour" in df.columns
    assert "estimated_delivery_days" in df.columns
    assert "product_volume_cm3" in df.columns
    assert "is_same_state" in df.columns

    assert df["product_volume_cm3"].iloc[0] == 1000
    assert df["is_same_state"].iloc[0] == 1


def test_remove_leakage():
    builder = FeatureBuilder(build_datasets())

    builder.create_target()

    df = builder.merge_datasets()

    df = builder.create_features(df)

    df = builder.remove_leakage(df)

    assert "order_delivered_customer_date" not in df.columns
    assert "order_estimated_delivery_date" not in df.columns
    assert "order_approved_at" not in df.columns
    assert "order_delivered_carrier_date" not in df.columns


def test_build():
    builder = FeatureBuilder(build_datasets())

    df = builder.build()

    assert "is_delayed" in df.columns
    assert "purchase_year" in df.columns
    assert "payment_value" in df.columns
    assert "is_same_state" in df.columns

    assert len(df) == 1