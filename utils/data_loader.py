"""Data ingestion utilities for loading and validating raw business CSV datasets."""

from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd


DEFAULT_RAW_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

DATASET_SCHEMAS: dict[str, tuple[str, ...]] = {
    "customers": (
        "customer_id",
        "customer_name",
        "gender",
        "city",
        "signup_date",
    ),
    "products": (
        "product_id",
        "product_name",
        "category",
        "unit_price",
    ),
    "sales": (
        "transaction_id",
        "customer_id",
        "product_id",
        "quantity",
        "transaction_date",
        "region",
        "payment_method",
    ),
}

DATASET_FILENAMES: dict[str, str] = {
    "customers": "customers.csv",
    "products": "products.csv",
    "sales": "sales.csv",
}


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: Sequence[str],
    dataset_name: str,
) -> None:
    """Ensure all required columns exist in a loaded DataFrame."""
    existing_columns = set(df.columns)
    missing_columns = [col for col in required_columns if col not in existing_columns]
    if missing_columns:
        missing_list = ", ".join(missing_columns)
        raise ValueError(
            f"Dataset '{dataset_name}' is missing required column(s): {missing_list}."
        )


def load_csv_dataset(
    file_path: Path,
    required_columns: Sequence[str],
    dataset_name: str,
) -> pd.DataFrame:
    """Load a CSV dataset and validate its existence and required schema."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required dataset file for '{dataset_name}' was not found: {file_path}"
        )
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Expected a CSV file for '{dataset_name}', but found a non-file path: {file_path}"
        )

    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            f"Dataset file for '{dataset_name}' is empty: {file_path}"
        ) from exc
    except pd.errors.ParserError as exc:
        raise ValueError(
            f"Failed to parse CSV file for '{dataset_name}': {file_path}"
        ) from exc
    except OSError as exc:
        raise OSError(
            f"Unable to read dataset file for '{dataset_name}': {file_path}"
        ) from exc

    validate_required_columns(df, required_columns, dataset_name)
    return df


def display_dataset_info(
    dataset_name: str,
    df: pd.DataFrame,
    sample_rows: int = 5,
) -> None:
    """Print dataset shape, column names, and sample records."""
    print(f"\n=== {dataset_name.upper()} DATASET ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns: {', '.join(df.columns)}")
    print(f"Sample records (first {min(sample_rows, len(df))}):")
    print(df.head(sample_rows).to_string(index=False))


def load_all_datasets(
    raw_data_dir: Path | str | None = None,
    schemas: Mapping[str, Sequence[str]] = DATASET_SCHEMAS,
    filenames: Mapping[str, str] = DATASET_FILENAMES,
    verbose: bool = True,
    sample_rows: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate customers, products, and sales CSV datasets.

    Args:
        raw_data_dir: Directory containing the raw CSV files. Defaults to ``data/raw``.
        schemas: Mapping of dataset key to required column names.
        filenames: Mapping of dataset key to CSV filename.
        verbose: Whether to display dataset summaries after loading.
        sample_rows: Number of sample rows to print when ``verbose`` is True.

    Returns:
        Tuple of ``(customers_df, products_df, sales_df)``.
    """
    data_dir = Path(raw_data_dir) if raw_data_dir is not None else DEFAULT_RAW_DATA_DIR
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(
            f"Raw data directory does not exist or is not a directory: {data_dir}"
        )

    loaded: dict[str, pd.DataFrame] = {}
    for dataset_key in ("customers", "products", "sales"):
        file_path = data_dir / filenames[dataset_key]
        df = load_csv_dataset(
            file_path=file_path,
            required_columns=schemas[dataset_key],
            dataset_name=dataset_key,
        )
        loaded[dataset_key] = df
        if verbose:
            display_dataset_info(dataset_key, df, sample_rows=sample_rows)

    return loaded["customers"], loaded["products"], loaded["sales"]
