from pathlib import Path
from typing import Dict, Optional
import logging

import pandas as pd

from src.config import REQUIRED_FILES

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"


class DataLoader:
    REQUIRED_COLUMNS = {
        "orders": {
            "order_id",
            "customer_id",
            "order_purchase_timestamp",
        },
        "customers": {
            "customer_id",
            "customer_unique_id",
        },
        "products": {
            "product_id",
        },
        "order_items": {
            "order_id",
            "product_id",
            "seller_id",
        },
        "payments": {
            "order_id",
            "payment_type",
        },
        "sellers": {
            "seller_id",
        },
        "geolocation": {
            "geolocation_zip_code_prefix",
        },
    }

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR

    def _get_file_path(self, filename: str) -> Path:
        return self.data_dir / filename

    def _load_csv(self, filename: str) -> pd.DataFrame:
        file_path = self._get_file_path(filename)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        logger.info("Loading %s", file_path)

        df = pd.read_csv(file_path)

        logger.info(
            "Loaded %s (%s rows, %s columns)",
            filename,
            f"{len(df):,}",
            len(df.columns),
        )

        return df

    def _validate_columns(
        self,
        dataset_name: str,
        df: pd.DataFrame,
    ) -> None:
        required = self.REQUIRED_COLUMNS.get(dataset_name, set())

        missing = required.difference(df.columns)

        if missing:
            raise ValueError(
                f"Dataset '{dataset_name}' is missing required columns: {sorted(missing)}"
            )

    def load_dataset(self, dataset_name: str) -> pd.DataFrame:
        if dataset_name not in REQUIRED_FILES:
            raise ValueError(
                f"Unknown dataset: '{dataset_name}'. "
                f"Available datasets: {list(REQUIRED_FILES.keys())}"
            )

        filename = REQUIRED_FILES[dataset_name]

        df = self._load_csv(filename)

        self._validate_columns(dataset_name, df)

        return df

    def load_all(self) -> Dict[str, pd.DataFrame]:
        datasets = {}

        for dataset_name in REQUIRED_FILES:
            datasets[dataset_name] = self.load_dataset(dataset_name)

        logger.info(
            "Successfully loaded %d datasets.",
            len(datasets),
        )

        return datasets