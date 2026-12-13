"""Data profiling, quality validation, cleaning, and feature engineering utilities."""

from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd


DEFAULT_PROCESSED_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

PROCESSED_FILENAMES: dict[str, str] = {
    "customers": "customers_cleaned.csv",
    "products": "products_cleaned.csv",
    "sales": "sales_cleaned.csv",
}

TEXT_STANDARDIZATION_RULES: dict[str, dict[str, str]] = {
    "customers": {
        "customer_id": "strip",
        "customer_name": "strip_spaces",
        "gender": "title",
        "city": "title",
    },
    "products": {
        "product_id": "strip",
        "product_name": "strip_spaces",
        "category": "title",
    },
    "sales": {
        "transaction_id": "strip",
        "customer_id": "strip",
        "product_id": "strip",
        "region": "title",
        "payment_method": "title",
    },
}

DEFAULT_FILL_VALUES: dict[str, dict[str, str]] = {
    "customers": {
        "customer_name": "Unknown Customer",
        "gender": "Unknown",
        "city": "Unknown",
    },
    "products": {
        "product_name": "Unknown Product",
        "category": "Uncategorized",
    },
    "sales": {
        "region": "Unknown",
        "payment_method": "Unknown",
    },
}

BUSINESS_KEYS: dict[str, str] = {
    "customers": "customer_id",
    "products": "product_id",
    "sales": "transaction_id",
}


def _validate_dataframe(df: pd.DataFrame, dataset_name: str) -> None:
    """Validate that the input is a pandas DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame for '{dataset_name}'.")


def _standardize_series_text(series: pd.Series, mode: str) -> tuple[pd.Series, int]:
    """Normalize whitespace and optionally title-case non-null string values."""
    non_null_mask = series.notna()
    original_values = series.loc[non_null_mask].astype(str)
    cleaned_values = original_values.str.strip().str.replace(r"\s+", " ", regex=True)

    if mode == "title":
        cleaned_values = cleaned_values.str.title()

    modified_count = int((original_values != cleaned_values).sum())
    result = series.copy()
    result.loc[non_null_mask] = cleaned_values
    # Convert empty/whitespace-only strings to NA so missing-value handling catches them.
    empty_mask = result.notna() & (result.astype(str).str.strip() == "")
    if empty_mask.any():
        result.loc[empty_mask] = pd.NA
        modified_count += int(empty_mask.sum())
    return result, modified_count


def profile_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generate and optionally print a comprehensive profile for one dataset."""
    _validate_dataframe(df, dataset_name)

    row_count, col_count = df.shape
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    missing_counts = df.isna().sum()
    missing_summary: dict[str, dict[str, float | int]] = {}
    for col in df.columns:
        count = int(missing_counts[col])
        pct = round((count / row_count) * 100, 2) if row_count > 0 else 0.0
        missing_summary[col] = {"count": count, "percentage": pct}

    exact_duplicates = int(df.duplicated().sum())
    business_key = BUSINESS_KEYS.get(dataset_name)
    key_duplicates = (
        int(df.duplicated(subset=[business_key]).sum())
        if business_key and business_key in df.columns
        else 0
    )

    numeric_df = df.select_dtypes(include="number")
    numeric_stats = (
        numeric_df.describe().round(2).to_dict() if not numeric_df.empty else {}
    )

    categorical_cols = df.select_dtypes(include=["object", "string", "category"]).columns
    categorical_unique_counts = {
        col: int(df[col].nunique(dropna=True)) for col in categorical_cols
    }

    profile: dict[str, Any] = {
        "dataset": dataset_name,
        "rows": row_count,
        "columns": col_count,
        "column_names": list(df.columns),
        "dtypes": dtypes,
        "missing_values": missing_summary,
        "exact_duplicates": exact_duplicates,
        "business_key": business_key,
        "business_key_duplicates": key_duplicates,
        "numeric_stats": numeric_stats,
        "categorical_unique_counts": categorical_unique_counts,
    }

    if verbose:
        print(f"\n--- PROFILE: {dataset_name.upper()} ---")
        print(f"Shape: {row_count} rows x {col_count} columns")
        print("Columns & Data Types:")
        for col, dtype in dtypes.items():
            miss = missing_summary[col]
            print(
                f"  - {col}: {dtype} | missing: {miss['count']} ({miss['percentage']:.2f}%)"
            )
        print(f"Duplicate rows (exact): {exact_duplicates}")
        if business_key:
            print(f"Duplicate '{business_key}' values: {key_duplicates}")

        if not numeric_df.empty:
            print("Numerical Descriptive Statistics:")
            print(numeric_df.describe().round(2).to_string())

        if categorical_unique_counts:
            print("Categorical Unique Value Counts:")
            for col, unique_count in categorical_unique_counts.items():
                print(f"  - {col}: {unique_count} unique")

    return profile


def profile_all_datasets(
    customers_df: pd.DataFrame,
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    verbose: bool = True,
) -> dict[str, dict[str, Any]]:
    """Profile customers, products, and sales DataFrames."""
    if verbose:
        print("\n==========================================")
        print("STEP 1: DATA PROFILING")
        print("==========================================")

    return {
        "customers": profile_dataset(customers_df, "customers", verbose=verbose),
        "products": profile_dataset(products_df, "products", verbose=verbose),
        "sales": profile_dataset(sales_df, "sales", verbose=verbose),
    }


def _count_invalid_dates(series: pd.Series) -> int:
    """Count values that are non-null/non-empty yet fail datetime parsing."""
    parsed = pd.to_datetime(series, errors="coerce")
    return int(parsed.isna().sum())


def run_data_quality_checks(
    customers_df: pd.DataFrame,
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run data quality validations across all three raw datasets."""
    for name, df in (
        ("customers", customers_df),
        ("products", products_df),
        ("sales", sales_df),
    ):
        _validate_dataframe(df, name)

    missing_by_dataset = {
        "customers": int(customers_df.isna().sum().sum()),
        "products": int(products_df.isna().sum().sum()),
        "sales": int(sales_df.isna().sum().sum()),
    }

    duplicate_customer_ids = int(customers_df.duplicated(subset=["customer_id"]).sum())
    duplicate_product_ids = int(products_df.duplicated(subset=["product_id"]).sum())
    duplicate_transaction_ids = int(sales_df.duplicated(subset=["transaction_id"]).sum())

    quantities = pd.to_numeric(sales_df["quantity"], errors="coerce")
    invalid_quantities = int((quantities.isna() | (quantities <= 0)).sum())

    prices = pd.to_numeric(products_df["unit_price"], errors="coerce")
    invalid_prices = int((prices.isna() | (prices <= 0)).sum())

    valid_customer_ids = set(customers_df["customer_id"].dropna().astype(str).str.strip())
    sales_customer_ids = sales_df["customer_id"].dropna().astype(str).str.strip()
    unmatched_customer_refs = int((~sales_customer_ids.isin(valid_customer_ids)).sum())

    valid_product_ids = set(products_df["product_id"].dropna().astype(str).str.strip())
    sales_product_ids = sales_df["product_id"].dropna().astype(str).str.strip()
    unmatched_product_refs = int((~sales_product_ids.isin(valid_product_ids)).sum())

    invalid_signup_dates = _count_invalid_dates(customers_df["signup_date"])
    invalid_transaction_dates = _count_invalid_dates(sales_df["transaction_date"])

    checks: list[dict[str, Any]] = [
        {
            "check": "Missing values (customers)",
            "issues": missing_by_dataset["customers"],
            "passed": missing_by_dataset["customers"] == 0,
        },
        {
            "check": "Missing values (products)",
            "issues": missing_by_dataset["products"],
            "passed": missing_by_dataset["products"] == 0,
        },
        {
            "check": "Missing values (sales)",
            "issues": missing_by_dataset["sales"],
            "passed": missing_by_dataset["sales"] == 0,
        },
        {
            "check": "Duplicate customer_id values",
            "issues": duplicate_customer_ids,
            "passed": duplicate_customer_ids == 0,
        },
        {
            "check": "Duplicate product_id values",
            "issues": duplicate_product_ids,
            "passed": duplicate_product_ids == 0,
        },
        {
            "check": "Duplicate transaction_id values",
            "issues": duplicate_transaction_ids,
            "passed": duplicate_transaction_ids == 0,
        },
        {
            "check": "Non-positive or invalid sales quantities",
            "issues": invalid_quantities,
            "passed": invalid_quantities == 0,
        },
        {
            "check": "Non-positive or invalid product unit_price",
            "issues": invalid_prices,
            "passed": invalid_prices == 0,
        },
        {
            "check": "Unmatched sales customer_id references",
            "issues": unmatched_customer_refs,
            "passed": unmatched_customer_refs == 0,
        },
        {
            "check": "Unmatched sales product_id references",
            "issues": unmatched_product_refs,
            "passed": unmatched_product_refs == 0,
        },
        {
            "check": "Invalid customer signup_date values",
            "issues": invalid_signup_dates,
            "passed": invalid_signup_dates == 0,
        },
        {
            "check": "Invalid sales transaction_date values",
            "issues": invalid_transaction_dates,
            "passed": invalid_transaction_dates == 0,
        },
    ]

    total_issues = sum(item["issues"] for item in checks)
    report: dict[str, Any] = {
        "checks": checks,
        "total_issues": total_issues,
        "all_passed": total_issues == 0,
    }

    if verbose:
        print("\n==========================================")
        print("STEP 2: DATA QUALITY REPORT")
        print("==========================================")
        for item in checks:
            status = "PASS" if item["passed"] else "FAIL"
            print(f"[{status}] {item['check']}: {item['issues']} issue(s)")
        overall = "ALL CHECKS PASSED" if report["all_passed"] else f"{total_issues} TOTAL ISSUE(S) FOUND"
        print(f"Overall Quality Status: {overall}")

    return report


def _drop_rows_with_log(
    df: pd.DataFrame,
    drop_mask: pd.Series,
    reason: str,
    audit_log: list[str],
) -> pd.DataFrame:
    """Drop rows matching ``drop_mask`` and append an audit entry if any were removed."""
    removed_count = int(drop_mask.sum())
    if removed_count > 0:
        audit_log.append(f"Removed {removed_count} row(s): {reason}.")
        return df.loc[~drop_mask].copy()
    return df


def _clean_single_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    audit_log: list[str],
) -> pd.DataFrame:
    """Apply text standardization, deduplication, and missing-value rules to a dataset."""
    cleaned = df.copy()

    # 1. Standardize text formatting and trim extra spaces.
    for col, mode in TEXT_STANDARDIZATION_RULES.get(dataset_name, {}).items():
        if col in cleaned.columns:
            cleaned[col], modified = _standardize_series_text(cleaned[col], mode)
            if modified > 0:
                audit_log.append(
                    f"[{dataset_name}] Standardized {modified} value(s) in '{col}'."
                )

    # 2. Remove rows missing primary business key, then deduplicate on it.
    business_key = BUSINESS_KEYS[dataset_name]
    cleaned = _drop_rows_with_log(
        cleaned,
        cleaned[business_key].isna(),
        f"[{dataset_name}] missing primary key '{business_key}'",
        audit_log,
    )

    dup_mask = cleaned.duplicated(subset=[business_key], keep="first")
    cleaned = _drop_rows_with_log(
        cleaned,
        dup_mask,
        f"[{dataset_name}] duplicate '{business_key}' (kept first occurrence)",
        audit_log,
    )

    # 3. Fill missing values in non-critical descriptive/categorical columns.
    for col, fill_val in DEFAULT_FILL_VALUES.get(dataset_name, {}).items():
        if col in cleaned.columns:
            missing_count = int(cleaned[col].isna().sum())
            if missing_count > 0:
                cleaned[col] = cleaned[col].fillna(fill_val)
                audit_log.append(
                    f"[{dataset_name}] Imputed {missing_count} missing value(s) "
                    f"in '{col}' with '{fill_val}'."
                )

    return cleaned


def clean_all_datasets(
    customers_df: pd.DataFrame,
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Clean customers, products, and sales DataFrames with full change logging."""
    audit_log: list[str] = []

    customers = _clean_single_dataset(customers_df, "customers", audit_log)
    products = _clean_single_dataset(products_df, "products", audit_log)
    sales = _clean_single_dataset(sales_df, "sales", audit_log)

    # Parse and validate date columns.
    customers["signup_date"] = pd.to_datetime(customers["signup_date"], errors="coerce")
    customers = _drop_rows_with_log(
        customers,
        customers["signup_date"].isna(),
        "[customers] invalid or missing 'signup_date'",
        audit_log,
    )

    sales["transaction_date"] = pd.to_datetime(sales["transaction_date"], errors="coerce")
    sales = _drop_rows_with_log(
        sales,
        sales["transaction_date"].isna(),
        "[sales] invalid or missing 'transaction_date'",
        audit_log,
    )

    # Enforce numeric types and drop invalid prices/quantities.
    products["unit_price"] = pd.to_numeric(products["unit_price"], errors="coerce")
    products = _drop_rows_with_log(
        products,
        products["unit_price"].isna() | (products["unit_price"] <= 0),
        "[products] missing or non-positive 'unit_price'",
        audit_log,
    )
    products["unit_price"] = products["unit_price"].round(2).astype("float64")

    sales["quantity"] = pd.to_numeric(sales["quantity"], errors="coerce")
    sales = _drop_rows_with_log(
        sales,
        sales["quantity"].isna() | (sales["quantity"] <= 0) | (sales["quantity"] % 1 != 0),
        "[sales] missing, non-integer, or non-positive 'quantity'",
        audit_log,
    )
    sales["quantity"] = sales["quantity"].astype("int64")

    # Drop sales rows missing foreign keys or referencing non-existent customers/products.
    sales = _drop_rows_with_log(
        sales,
        sales["customer_id"].isna() | ~sales["customer_id"].isin(customers["customer_id"]),
        "[sales] missing or unreferenced 'customer_id'",
        audit_log,
    )
    sales = _drop_rows_with_log(
        sales,
        sales["product_id"].isna() | ~sales["product_id"].isin(products["product_id"]),
        "[sales] missing or unreferenced 'product_id'",
        audit_log,
    )

    customers = customers.reset_index(drop=True)
    products = products.reset_index(drop=True)
    sales = sales.reset_index(drop=True)

    if verbose:
        print("\n==========================================")
        print("STEP 3: DATA CLEANING SUMMARY")
        print("==========================================")
        if audit_log:
            for entry in audit_log:
                print(f"  - {entry}")
        else:
            print("  - No records required modification or removal.")

    return customers, products, sales, audit_log


def engineer_features(
    customers_df: pd.DataFrame,
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create analytical business features on cleaned datasets."""
    customers = customers_df.copy()
    products = products_df.copy()
    sales = sales_df.copy()

    # Ensure datetime types in case engineer_features is called standalone.
    if not pd.api.types.is_datetime64_any_dtype(sales["transaction_date"]):
        sales["transaction_date"] = pd.to_datetime(sales["transaction_date"], errors="raise")
    if not pd.api.types.is_datetime64_any_dtype(customers["signup_date"]):
        customers["signup_date"] = pd.to_datetime(customers["signup_date"], errors="raise")

    # Map product unit_price onto sales and compute total_revenue.
    price_lookup = products.set_index("product_id")["unit_price"]
    unit_prices = sales["product_id"].map(price_lookup)
    if unit_prices.isna().any():
        raise ValueError(
            "Cannot compute 'total_revenue': one or more sales rows reference an unknown 'product_id'."
        )

    sales["unit_price"] = unit_prices.astype("float64")
    sales["total_revenue"] = (sales["quantity"] * sales["unit_price"]).round(2)

    # Extract calendar attributes from transaction_date.
    sales["year"] = sales["transaction_date"].dt.year.astype("int64")
    sales["month"] = sales["transaction_date"].dt.month.astype("int64")
    sales["quarter"] = sales["transaction_date"].dt.quarter.astype("int64")
    sales["year_month"] = sales["transaction_date"].dt.strftime("%Y-%m")
    sales["day_of_week"] = sales["transaction_date"].dt.day_name()
    sales["is_weekend"] = sales["transaction_date"].dt.dayofweek >= 5

    # Add signup_year to customers for cohort slicing.
    customers["signup_year"] = customers["signup_date"].dt.year.astype("int64")

    if verbose:
        print("\n==========================================")
        print("STEP 4: FEATURE ENGINEERING")
        print("==========================================")
        print(
            "Added sales features: unit_price, total_revenue, year, month, "
            "quarter, year_month, day_of_week, is_weekend"
        )
        print("Added customer feature: signup_year")
        print(f"Total engineered sales revenue: ${sales['total_revenue'].sum():,.2f}")

    return customers, products, sales


def save_processed_datasets(
    customers_df: pd.DataFrame,
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    processed_dir: Path | str | None = None,
    filenames: Mapping[str, str] = PROCESSED_FILENAMES,
    verbose: bool = True,
) -> dict[str, Path]:
    """Save cleaned and feature-engineered datasets to ``data/processed/``."""
    output_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "customers": customers_df,
        "products": products_df,
        "sales": sales_df,
    }
    saved_paths: dict[str, Path] = {}

    for key, df in datasets.items():
        output_path = output_dir / filenames[key]
        try:
            df.to_csv(output_path, index=False, encoding="utf-8")
        except OSError as exc:
            raise OSError(f"Failed to save processed dataset '{key}' to {output_path}") from exc
        saved_paths[key] = output_path

    if verbose:
        print("\n==========================================")
        print("STEP 5: SAVED PROCESSED DATASETS")
        print("==========================================")
        for key, path in saved_paths.items():
            print(f"  - {key}: {path} ({len(datasets[key])} rows)")

    return saved_paths
