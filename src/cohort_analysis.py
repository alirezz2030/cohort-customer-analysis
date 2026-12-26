"""
Cohort and Retention Analysis Module for Online Retail II.

This module provides reusable functions for:
- Loading and cleaning retail transaction data
- Building cohort tables (month of first purchase)
- Calculating cohort periods (months since first purchase)
- Building monthly cohort activity matrices and heatmaps
- Calculating fixed-window LTV (Lifetime Value) by cohort
- Identifying month-over-month changes in cohort activity

Usage:
    from src.cohort_analysis import load_data, clean_data, build_cohort_table
    df = load_data("data/raw/online_retail_ii.csv")
    df_clean = clean_data(df)
    cohort_df = build_cohort_table(df_clean)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd


def _ensure_parent(filepath: str | Path) -> Path:
    """Create the parent directory of a file path if it does not exist."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_data(filepath: str | Path) -> pd.DataFrame:
    """
    Load the raw Online Retail II CSV.

    Parameters
    ----------
    filepath : str or Path
        Path to the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe exactly as stored in the file.
    """
    return pd.read_csv(filepath, parse_dates=["InvoiceDate"])


def inspect_data(df: pd.DataFrame) -> dict:
    """
    Produce a data-quality summary for the raw dataset.

    Returns a dictionary with shape, dtypes, missing values,
    duplicates, and key business metric ranges.
    """
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "negative_quantity": int((df["Quantity"] < 0).sum()),
        "non_positive_price": int((df["UnitPrice"] <= 0).sum()),
        "date_range": (str(df["InvoiceDate"].min()), str(df["InvoiceDate"].max())),
    }


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, list]:
    """
    Clean the raw Online Retail II dataset.

    Cleaning steps:
    1. Remove rows with missing CustomerID (cannot attribute revenue to a cohort).
    2. Standardize text fields (strip whitespace + Title Case) so that formatting-only
       duplicates are detected.
    3. Remove duplicate rows.
    4. Remove cancelled/returned transactions (Quantity <= 0).
    5. Remove rows with zero or negative UnitPrice.
    6. Winsorize extreme outliers in Quantity and UnitPrice at 3 x IQR.
    7. Calculate TotalPrice = Quantity * UnitPrice.

    Note: winsorization is material for this dataset and is logged with the
    transaction value before and after capping.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe from load_data().

    Returns
    -------
    tuple of (cleaned_df, cleaning_log)
        cleaned_df : cleaned dataframe ready for cohort analysis
        cleaning_log : list of human-readable change descriptions
    """
    log: List[str] = []
    df = df.copy()

    # Record initial state
    log.append(f"Loaded raw data: {len(df)} rows, {len(df.columns)} columns")
    log.append(f"Initial missing values: {int(df.isnull().sum().sum())} cells")
    log.append(f"Initial duplicate rows: {int(df.duplicated().sum())}")

    # 1. Drop rows with missing CustomerID
    before = len(df)
    missing_mask = df["CustomerID"].isna()
    missing_value = float((df.loc[missing_mask, "Quantity"] * df.loc[missing_mask, "UnitPrice"]).sum())
    df = df.dropna(subset=["CustomerID"])
    dropped = before - len(df)
    log.append(
        f"Dropped {dropped} rows with missing CustomerID "
        f"(Quantity x UnitPrice value ${missing_value:,.2f})"
    )

    # 2. Standardize text fields BEFORE de-duplication so case-only duplicates are caught
    for col in ["Description", "Country"]:
        if col in df.columns:
            stripped = df[col].astype(str).str.strip()
            df[col] = stripped.str.title()
            changed = int((df[col] != stripped).sum())
            if changed:
                log.append(f"Standardized {changed} values in '{col}' (strip whitespace, Title Case)")

    # 3. Remove duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    log.append(f"Removed {removed} duplicate rows (after text standardization)")

    # 4. Remove cancelled/returned transactions (non-positive Quantity)
    before = len(df)
    df = df[df["Quantity"] > 0]
    removed = before - len(df)
    log.append(f"Removed {removed} cancelled/returned transactions (Quantity <= 0)")

    # 5. Remove rows with zero or negative UnitPrice
    before = len(df)
    df = df[df["UnitPrice"] > 0]
    removed = before - len(df)
    log.append(f"Removed {removed} rows with zero/negative UnitPrice")

    # Value of valid positive transactions before winsorization
    uncapped_value = float((df["Quantity"] * df["UnitPrice"]).sum())

    # 6. Winsorize extreme outliers using 3 x IQR
    for col in ["Quantity", "UnitPrice"]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 3 * iqr
        upper = q3 + 3 * iqr
        n_cap = int(((df[col] < lower) | (df[col] > upper)).sum())
        df[col] = df[col].clip(lower=lower, upper=upper)
        if n_cap:
            log.append(f"Winsorized {n_cap} outliers in '{col}' to [{lower:.2f}, {upper:.2f}] (3 x IQR)")

    # 7. Calculate TotalPrice
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    winsorized_value = float(df["TotalPrice"].sum())
    log.append("Calculated 'TotalPrice' = Quantity * UnitPrice")
    log.append(f"Transaction value before winsorization: ${uncapped_value:,.2f}")
    pct_removed = (1 - winsorized_value / uncapped_value) * 100 if uncapped_value else 0.0
    log.append(
        f"Transaction value after winsorization: ${winsorized_value:,.2f} "
        f"({pct_removed:.1f}% lower than uncapped)"
    )

    # 8. Ensure CustomerID is string
    df["CustomerID"] = df["CustomerID"].astype(str)

    log.append(f"Final cleaned dataset: {len(df)} rows, {len(df.columns)} columns")
    log.append(f"Remaining missing values: {int(df.isnull().sum().sum())}")
    log.append(f"Remaining duplicate rows: {int(df.duplicated().sum())}")
    log.append(f"Unique customers: {df['CustomerID'].nunique()}")
    log.append(f"Unique invoices: {df['InvoiceNo'].nunique()}")

    return df, log


def build_cohort_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a cohort table where each customer is assigned to a cohort based on
    their first valid purchase month.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe with CustomerID, InvoiceDate, TotalPrice columns.

    Returns
    -------
    pd.DataFrame
        Dataframe with added columns:
        - FirstPurchaseDate: date of the customer's first valid purchase
        - CohortMonth: first purchase month (Period[M])
        - OrderMonth: month of each transaction (Period[M])
        - CohortPeriod: months since first purchase (0 = first month)
    """
    df = df.copy()

    # First purchase date per customer
    first_purchase = (
        df.groupby("CustomerID")["InvoiceDate"]
        .min()
        .reset_index()
        .rename(columns={"InvoiceDate": "FirstPurchaseDate"})
    )

    df = df.merge(first_purchase, on="CustomerID", how="left")

    # Cohort month (YYYY-MM)
    df["CohortMonth"] = df["FirstPurchaseDate"].dt.to_period("M")

    # Cohort period: months since first purchase
    df["OrderMonth"] = df["InvoiceDate"].dt.to_period("M")
    df["CohortPeriod"] = (
        (df["OrderMonth"].dt.year - df["CohortMonth"].dt.year) * 12
        + (df["OrderMonth"].dt.month - df["CohortMonth"].dt.month)
    )

    return df


def build_cohort_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a monthly cohort activity matrix.

    Each cell is the percentage of customers in a cohort who made at least one
    purchase in that month since their first purchase:

    - Period 0 = first purchase month (always 100% by definition).
    - A missing (cohort, period) combination inside the observed data window is
      filled with 0.0 (no purchases that month).
    - Periods after the dataset's last month are left as NaN (not observable yet).

    This is a monthly activity rate, NOT cumulative retention: a value of 30% in
    month 3 means 30% of the cohort purchased in month 3.

    Parameters
    ----------
    df : pd.DataFrame
        Output from build_cohort_table().

    Returns
    -------
    pd.DataFrame
        Matrix where rows are cohort months, columns are cohort periods, and
        values are activity percentages.
    """
    data_end = df["InvoiceDate"].max().to_period("M")
    cohort_sizes = df.groupby("CohortMonth")["CustomerID"].nunique()
    cohorts = sorted(cohort_sizes.index)

    cohort_data = (
        df.groupby(["CohortMonth", "CohortPeriod"])["CustomerID"]
        .nunique()
        .reset_index(name="CustomerCount")
    )
    cohort_data["RetentionPct"] = (
        cohort_data["CustomerCount"]
        / cohort_data["CohortMonth"].map(cohort_sizes)
        * 100
    ).round(2)

    max_period = int((data_end - cohorts[0]).n)
    periods = list(range(0, max_period + 1))

    matrix = pd.DataFrame(
        np.nan, index=[str(c) for c in cohorts], columns=periods, dtype=float
    )
    for cohort in cohorts:
        max_observed = int((data_end - cohort).n)
        row = cohort_data.loc[
            cohort_data["CohortMonth"] == cohort, ["CohortPeriod", "RetentionPct"]
        ].set_index("CohortPeriod")["RetentionPct"]
        for period in periods:
            if period <= max_observed:
                matrix.loc[str(cohort), period] = float(row.get(period, 0.0))

    matrix.index.name = "CohortMonth"
    matrix.columns.name = "CohortPeriod"
    return matrix


def calculate_ltv_by_cohort(
    df: pd.DataFrame, window_days: Optional[int] = 90
) -> pd.DataFrame:
    """
    Calculate revenue and LTV per customer by cohort over a fixed window.

    For each customer, only transactions in the first ``window_days`` days after
    their first purchase are counted (``days_since_first < window_days``). A
    fixed window keeps cohorts with different amounts of available history
    comparable.

    If ``window_days`` is None, every observed transaction is counted instead
    ("to date"); those values are NOT comparable across cohorts because early
    cohorts have had much longer to accumulate revenue.

    Parameters
    ----------
    df : pd.DataFrame
        Output from build_cohort_table().
    window_days : int or None, default 90
        Length of the fixed observation window in days, or None for all data.

    Returns
    -------
    pd.DataFrame
        Columns: CohortMonth, CustomerCount, Orders, Revenue, LTV_per_Customer,
        AvgOrderValue, WindowDays.
    """
    all_cohorts = sorted(df["CohortMonth"].unique())
    cohort_sizes = df.groupby("CohortMonth")["CustomerID"].nunique()

    work = df
    if window_days is not None:
        days_since_first = (df["InvoiceDate"] - df["FirstPurchaseDate"]).dt.days
        work = df[(days_since_first >= 0) & (days_since_first < window_days)]

    agg = (
        work.groupby("CohortMonth")
        .agg(Orders=("InvoiceNo", "nunique"), Revenue=("TotalPrice", "sum"))
        .reindex(all_cohorts, fill_value=0)
    )

    out = pd.DataFrame(
        {
            "CohortMonth": [str(c) for c in all_cohorts],
            "CustomerCount": [int(cohort_sizes[c]) for c in all_cohorts],
            "Orders": agg["Orders"].astype(int).to_numpy(),
            "Revenue": agg["Revenue"].round(2).to_numpy(),
        }
    )
    out["LTV_per_Customer"] = (out["Revenue"] / out["CustomerCount"]).round(2)
    out["AvgOrderValue"] = np.where(
        out["Orders"] > 0, (out["Revenue"] / out["Orders"]).round(2), np.nan
    )
    out["WindowDays"] = window_days if window_days is not None else np.nan
    return out


def retention_drop_off(cohort_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Month-over-month change in cohort activity rate.

    drop_off[:, k] = activity(k-1) - activity(k).
    Positive values mean activity declined; negative values mean it increased.
    Period 0 is omitted (no prior period). NaN beyond the observed window are
    preserved.
    """
    drop_off = cohort_matrix.diff(axis=1).multiply(-1).round(2)
    # Avoid negative zeros such as -0.0 in printed tables and CSV output
    drop_off = drop_off.mask(drop_off == 0, 0.0)
    return drop_off.drop(columns=[0], errors="ignore")


def save_cohort_matrix(matrix: pd.DataFrame, filepath: str | Path) -> None:
    """Save cohort matrix to CSV."""
    _ensure_parent(filepath)
    matrix.to_csv(filepath)


def save_ltv(ltv: pd.DataFrame, filepath: str | Path) -> None:
    """Save LTV table to CSV."""
    _ensure_parent(filepath)
    ltv.to_csv(filepath, index=False)


def save_drop_off(drop_off: pd.DataFrame, filepath: str | Path) -> None:
    """Save drop-off table to CSV."""
    _ensure_parent(filepath)
    drop_off.to_csv(filepath)


def save_clean_data(df: pd.DataFrame, filepath: str | Path) -> None:
    """Save cleaned dataframe to CSV."""
    _ensure_parent(filepath)
    df.to_csv(filepath, index=False)


def save_cleaning_log(log: list, filepath: str | Path) -> None:
    """Save cleaning log as text file."""
    path = _ensure_parent(filepath)
    with open(path, "w", encoding="utf-8") as f:
        f.write("Data Cleaning Log\n")
        f.write("=" * 60 + "\n\n")
        for i, entry in enumerate(log, 1):
            f.write(f"{i}. {entry}\n")
