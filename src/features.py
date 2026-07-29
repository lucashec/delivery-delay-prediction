from __future__ import annotations

from typing import Dict

import pandas as pd


class FeatureBuilder:
    def __init__(self, datasets: Dict[str, pd.DataFrame]):
        self.datasets = datasets

    def create_target(self) -> None:
        orders = self.datasets["orders"].copy()

        delivered = orders["order_delivered_customer_date"]
        estimated = orders["order_estimated_delivery_date"]

        orders = orders.dropna(
            subset=[
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ]
        )

        orders["is_delayed"] = (
            orders["order_delivered_customer_date"]
            > orders["order_estimated_delivery_date"]
        ).astype(int)

        self.datasets["orders"] = orders

    def merge_datasets(self) -> pd.DataFrame:
        orders = self.datasets["orders"]

        customers = self.datasets["customers"]

        order_items = self.datasets["order_items"]

        products = self.datasets["products"]

        payments = self.datasets["payments"]

        sellers = self.datasets["sellers"]

        payments = (
            payments.groupby("order_id", as_index=False)
            .agg(
                payment_value=("payment_value", "sum"),
                payment_installments=("payment_installments", "max"),
                payment_type=("payment_type", "first"),
            )
        )

        order_items = (
            order_items.groupby("order_id", as_index=False)
            .agg(
                price=("price", "sum"),
                freight_value=("freight_value", "sum"),
                number_of_items=("order_item_id", "count"),
                product_id=("product_id", "first"),
                seller_id=("seller_id", "first"),
            )
        )

        df = (
            orders.merge(
                customers,
                on="customer_id",
                how="left",
            )
            .merge(
                order_items,
                on="order_id",
                how="left",
            )
            .merge(
                products,
                on="product_id",
                how="left",
            )
            .merge(
                payments,
                on="order_id",
                how="left",
            )
            .merge(
                sellers,
                on="seller_id",
                how="left",
            )
        )

        return df
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        purchase = df["order_purchase_timestamp"]

        df["purchase_year"] = purchase.dt.year
        df["purchase_month"] = purchase.dt.month
        df["purchase_day"] = purchase.dt.day
        df["purchase_hour"] = purchase.dt.hour
        df["purchase_day_of_week"] = purchase.dt.dayofweek
        df["is_weekend"] = (
            df["purchase_day_of_week"] >= 5
        ).astype(int)

        df["estimated_delivery_days"] = (
            df["order_estimated_delivery_date"]
            - df["order_purchase_timestamp"]
        ).dt.days

        if "product_weight_g" in df.columns:
            df["product_weight_kg"] = (
                df["product_weight_g"] / 1000
            )

        if {
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        }.issubset(df.columns):
            df["product_volume_cm3"] = (
                df["product_length_cm"]
                * df["product_height_cm"]
                * df["product_width_cm"]
            )

        if {
            "customer_state",
            "seller_state",
        }.issubset(df.columns):
            df["is_same_state"] = (
                df["customer_state"]
                == df["seller_state"]
            ).astype(int)

        numeric_columns = [
            "price",
            "freight_value",
            "payment_value",
            "payment_installments",
            "number_of_items",
            "product_weight_g",
            "product_weight_kg",
            "product_volume_cm3",
            "estimated_delivery_days",
        ]

        for column in numeric_columns:
            if column in df.columns:
                df[column] = df[column].fillna(0)

        categorical_columns = [
            "payment_type",
            "customer_state",
            "seller_state",
        ]

        for column in categorical_columns:
            if column in df.columns:
                df[column] = df[column].fillna("unknown")

        return df
    
    def remove_leakage(self, df: pd.DataFrame) -> pd.DataFrame:
        leakage_columns = [
            "order_delivered_customer_date",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_estimated_delivery_date",
        ]

        existing_columns = [
            column
            for column in leakage_columns
            if column in df.columns
        ]

        return df.drop(columns=existing_columns)

    def select_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        selected_columns = [
            "purchase_year",
            "purchase_month",
            "purchase_day",
            "purchase_hour",
            "purchase_day_of_week",
            "is_weekend",
            "estimated_delivery_days",
            "payment_type",
            "payment_installments",
            "payment_value",
            "price",
            "freight_value",
            "number_of_items",
            "product_weight_g",
            "product_weight_kg",
            "product_volume_cm3",
            "customer_state",
            "seller_state",
            "is_same_state",
            "is_delayed",
        ]

        existing_columns = [
            column
            for column in selected_columns
            if column in df.columns
        ]

        return df[existing_columns]

    def build(self) -> pd.DataFrame:
        self.create_target()

        df = self.merge_datasets()

        df = self.create_features(df)

        df = self.remove_leakage(df)

        df = self.select_columns(df)

        return df
    
    