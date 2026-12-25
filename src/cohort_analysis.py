"""
Cohort and Retention Analysis Module for Online Retail II.

This module provides reusable functions for:
- Loading and cleaning retail transaction data
- Building cohort tables (month of first purchase)
- Calculating cohort periods (months since first purchase)
- Building retention matrices and heatmaps
- Calculating LTV (Lifetime Value) by cohort
- Identifying retention drop-off points

Usage:
    from src.cohort_analysis import load_data, clean_data, build_cohort_table
    df = load_data("data/raw/online_retail_ii.csv")
    df_clean = clean_data(df)
    cohort_df = build_cohort_table(df_clean)
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd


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
    1. Remove rows with missing CustomerID (cannot attribute revenue).
    2. Remove duplicate rows.
    3. Remove cancelled/returned transactions (negative Quantity).
    4. Remove rows with zero or negative UnitPrice (data errors).
    5. Remove extreme outliers in Quantity and UnitPrice (3*IQR rule).
    6. Calculate TotalPrice = Quantity * UnitPrice.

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
    df = df.dropna(subset=["CustomerID"])
    dropped = before - len(df)
    log.append(f"Dropped {dropped} rows with missing CustomerID")

    # 2. Remove duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    log.append(f"Removed {removed} duplicate rows")

    # 3. Remove cancelled transactions (negative Quantity)
    before = len(df)
    df = df[df["Quantity"] > 0]
    removed = before - len(df)
    log.append(f"Removed {removed} cancelled/returned transactions (negative Quantity)")

    # 4. Remove rows with zero or negative UnitPrice
    before = len(df)
    df = df[df["UnitPrice"] > 0]
    removed = before - len(df)
    log.append(f"Removed {removed} rows with zero/negative UnitPrice")

    # 5. Cap extreme outliers using IQR method
    for col in ["Quantity", "UnitPrice"]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 3 * iqr
        upper = q3 + 3 * iqr
        n_cap = int(((df[col] < lower) | (df[col] > upper)).sum())
        df[col] = np.where(df[col] > upper, upper, df[col])
        df[col] = np.where(df[col] < lower, lower, df[col])
        if n_cap:
            log.append(f"Capped {n_cap} outliers in '{col}' to [{lower:.2f}, {upper:.2f}]")

    # 6. Calculate TotalPrice
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    log.append("Calculated 'TotalPrice' = Quantity * UnitPrice")

    # 7. Standardize text fields
    text_cols = ["Description", "Country"]
    for col in text_cols:
        if col in df.columns:
            before_vals = df[col].astype(str).copy()
            df[col] = df[col].astype(str).str.strip().str.title()
            changed = int((before_vals != df[col]).sum())
            if changed:
                log.append(f"Standardized {changed} values in '{col}'")

    # 8. Ensure CustomerID is string
    df["CustomerID"] = df["CustomerID"].astype(str)

    log.append(f"Final cleaned dataset: {len(df)} rows, {len(df.columns)} columns")
    log.append(f"Remaining missing values: {int(df.isnull().sum().sum())}")
    log.append(f"Unique customers: {df['CustomerID'].nunique()}")

    return df, log


def build_cohort_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a cohort table where each customer is assigned to a cohort based on
    their first purchase month.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe with CustomerID, InvoiceDate, TotalPrice columns.

    Returns
    -------
    pd.DataFrame
        Dataframe with added columns:
        - CohortMonth: first purchase month (YYYY-MM)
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
    Build a cohort retention matrix showing the percentage of customers
    from each cohort who made purchases in each subsequent month.

    Parameters
    ----------
    df : pd.DataFrame
        Output from build_cohort_table().

    Returns
    -------
    pd.DataFrame
        Pivot table where rows are cohort months and columns are cohort periods,
        values are retention percentages.
    """
    # Count unique customers per cohort per period
    cohort_data = (
        df.groupby(["CohortMonth", "CohortPeriod"])["CustomerID"]
        .nunique()
        .reset_index(name="CustomerCount")
    )

    # Total customers in each cohort (period 0)
    cohort_sizes = cohort_data[cohort_data["CohortPeriod"] == 0][
        ["CohortMonth", "CustomerCount"]
    ].rename(columns={"CustomerCount": "CohortSize"})

    # Merge and calculate retention %
    cohort_data = cohort_data.merge(cohort_sizes, on="CohortMonth", how="left")
    cohort_data["RetentionPct"] = (
        cohort_data["CustomerCount"] / cohort_data["CohortSize"] * 100
    ).round(2)

    # Pivot to matrix - convert CohortMonth to string for clean column headers
    cohort_matrix = cohort_data.pivot(
        index="CohortMonth", columns="CohortPeriod", values="RetentionPct"
    )
    cohort_matrix.index = cohort_matrix.index.astype(str)

    return cohort_matrix


def calculate_ltv_by_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Lifetime Value (LTV) by cohort.

    Parameters
    ----------
    df : pd.DataFrame
        Output from build_cohort_table().

    Returns
    -------
    pd.DataFrame
        LTV by cohort month with total revenue, customer count, and LTV per customer.
    """
    cohort_ltv = (
        df.groupby("CohortMonth")
        .agg(
            CustomerCount=("CustomerID", "nunique"),
            TotalRevenue=("TotalPrice", "sum"),
            TotalOrders=("InvoiceNo", "nunique"),
        )
        .reset_index()
    )

    cohort_ltv["CohortMonth"] = cohort_ltv["CohortMonth"].astype(str)
    cohort_ltv["LTV_per_Customer"] = (
        cohort_ltv["TotalRevenue"] / cohort_ltv["CustomerCount"]
    ).round(2)
    cohort_ltv["AvgOrderValue"] = (
        cohort_ltv["TotalRevenue"] / cohort_ltv["TotalOrders"]
    ).round(2)

    cohort_ltv = cohort_ltv.sort_values("CohortMonth").reset_index(drop=True)

    return cohort_ltv


def retention_drop_off(cohort_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Identify where retention drops off most sharply for each cohort.

    Parameters
    ----------
    cohort_matrix : pd.DataFrame
        Output from build_cohort_matrix().

    Returns
    -------
    pd.DataFrame
        Drop-off analysis showing the month-over-month decline in retention
        for each cohort.
    """
    drop_off = cohort_matrix.diff(axis=1).multiply(-1)  # Negative of diff = drop
    drop_off = drop_off.round(2)
    return drop_off


def save_cohort_matrix(matrix: pd.DataFrame, filepath: str | Path) -> None:
    """Save cohort matrix to CSV."""
    matrix.to_csv(filepath)


def save_ltv(ltv: pd.DataFrame, filepath: str | Path) -> None:
    """Save LTV table to CSV."""
    ltv.to_csv(filepath, index=False)


def save_drop_off(drop_off: pd.DataFrame, filepath: str | Path) -> None:
    """Save drop-off table to CSV."""
    drop_off.to_csv(filepath)


def save_clean_data(df: pd.DataFrame, filepath: str | Path) -> None:
    """Save cleaned dataframe to CSV."""
    df.to_csv(filepath, index=False)


def save_cleaning_log(log: list, filepath: str | Path) -> None:
    """Save cleaning log as text file."""
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("Data Cleaning Log\n")
        f.write("=" * 60 + "\n\n")
        for i, entry in enumerate(log, 1):
            f.write(f"{i}. {entry}\n")
