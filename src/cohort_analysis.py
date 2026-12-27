"""
Cohort and Retention Analysis Module for Online Retail II.

This module provides reusable functions for:
- Loading and cleaning retail transaction data
- Auditing outliers and reporting cleaning sensitivity
- Building cohort tables (month of first positive purchase)
- Calculating cohort periods (months since first purchase)
- Building monthly cohort activity matrices and heatmaps
- Calculating fixed-window net LTV (Lifetime Value) by cohort
- Identifying month-over-month changes in cohort activity
- Summarising repeat-purchase timing

The same cleaning protocol is used for the synthetic method-demo dataset
(``src/generate_data.py``, seed 2025) and the real UCI Online Retail II data:

1. Drop rows with missing CustomerID.
2. Drop exact duplicate rows.
3. Preserve original product descriptions; build a case-insensitive ``Product``
   key for grouping only (never title-case product names).
4. Audit extreme rows with 3 x IQR upper fences on positive sales.
   For the synthetic demo the primary analysis excludes flagged rows
   (``outlier_policy="drop"``); ``"keep"`` and ``"cap"`` are reported as
   sensitivity checks. Capping fabricates revenue at the fence. For the real
   UCI data the same rule flags a large share of ordinary priced/wholesale
   orders, so the real primary uses ``"keep"`` and reports drop/cap instead.
5. Drop rows with non-positive UnitPrice.
6. Keep negative-quantity return lines and net them in revenue and LTV.
   Cohort assignment, activity and order counts use positive invoices only.
7. Add TotalPrice = Quantity * UnitPrice and validate the result.

Usage:
    from cohort_analysis import load_data, clean_data, build_cohort_table
    df = load_data("data/raw/online_retail_ii.csv")
    df_clean, log = clean_data(df)
    cohort_df = build_cohort_table(df_clean)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal, Optional, Tuple

import numpy as np
import pandas as pd


def _ensure_parent(filepath: str | Path) -> Path:
    """Create the parent directory of a file path if it does not exist."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _clean_customer_id(value: object) -> str:
    """Return a compact string CustomerID (e.g. 17850.0 -> '17850')."""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if pd.isna(value):
            return ""
        if float(value).is_integer():
            return str(int(value))
        return str(float(value))
    return str(value).strip()


def load_data(filepath: str | Path) -> pd.DataFrame:
    """
    Load a raw Online Retail II CSV (synthetic or real, optionally gzipped).

    Parameters
    ----------
    filepath : str or Path
        Path to the raw CSV / CSV.GZ file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with InvoiceDate parsed as datetime.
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


# ---------------------------------------------------------------------------
# Outlier audit and cleaning
# ---------------------------------------------------------------------------
def outlier_audit(df: pd.DataFrame) -> dict:
    """
    Flag extreme rows using 3 x IQR fences on positive sales rows only.

    The lower fences are negative on both columns (the data are strictly
    positive after the price filter), so only upper fences are meaningful.
    ``df`` is expected to have valid CustomerID and duplicates removed.
    """
    pos = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    q1, q3 = pos["Quantity"].quantile([0.25, 0.75])
    p1, p3 = pos["UnitPrice"].quantile([0.25, 0.75])
    q_iqr, p_iqr = q3 - q1, p3 - p1
    q_hi = q3 + 3 * q_iqr
    p_hi = p3 + 3 * p_iqr

    q_mask = df["Quantity"] > q_hi
    p_mask = df["UnitPrice"] > p_hi
    # Only positive sales rows can be outliers; return lines are never flagged.
    mask = (q_mask | p_mask) & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)
    flagged = df.loc[mask]
    value = (flagged["Quantity"] * flagged["UnitPrice"]).sum() if len(flagged) else 0.0
    gross = (pos["Quantity"] * pos["UnitPrice"]).sum()
    normal = pos.loc[~mask.loc[pos.index]]

    return {
        "mask": mask,
        "q1": float(q1), "q3": float(q3),
        "q_upper": float(q_hi), "p1": float(p1), "p3": float(p3),
        "p_upper": float(p_hi),
        "n": int(mask.sum()),
        "n_qty_only": int((q_mask & ~p_mask).sum()),
        "n_price_only": int((p_mask & ~q_mask).sum()),
        "n_both": int((q_mask & p_mask).sum()),
        "qty_min": float(flagged["Quantity"].min()) if len(flagged) else np.nan,
        "qty_max": float(flagged["Quantity"].max()) if len(flagged) else np.nan,
        "price_min": float(flagged["UnitPrice"].min()) if len(flagged) else np.nan,
        "price_max": float(flagged["UnitPrice"].max()) if len(flagged) else np.nan,
        "revenue": float(value),
        "gross_revenue": float(gross),
        "share_pct": float(value / gross * 100) if gross else 0.0,
        "normal_qty_min": float(normal["Quantity"].min()) if len(normal) else np.nan,
        "normal_qty_max": float(normal["Quantity"].max()) if len(normal) else np.nan,
        "normal_price_min": float(normal["UnitPrice"].min()) if len(normal) else np.nan,
        "normal_price_max": float(normal["UnitPrice"].max()) if len(normal) else np.nan,
    }


def validate_clean_data(df: pd.DataFrame, allow_duplicates: bool = False) -> None:
    """Raise AssertionError if a cleaned dataframe violates any contract.

    ``allow_duplicates`` is used only by the ``cap`` sensitivity scenario:
    capping many rows at the same fence can make distinct original lines
    identical, so exact-duplicate checks do not apply there.
    """
    required = {"InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice",
                "CustomerID", "Product", "TotalPrice"}
    missing_cols = required.difference(df.columns)
    assert not missing_cols, f"Missing required columns: {sorted(missing_cols)}"
    assert len(df) > 0, "Cleaned dataframe is empty"
    assert df["CustomerID"].notna().all(), "CustomerID contains missing values"
    assert df["CustomerID"].astype(str).str.strip().ne("").all(), "CustomerID contains blanks"
    if not allow_duplicates:
        assert not df.duplicated().any(), "Cleaned dataframe still contains duplicate rows"
    assert df["UnitPrice"].gt(0).all(), "UnitPrice must be > 0"
    assert df["Quantity"].ne(0).all(), "Quantity must be non-zero"
    assert pd.api.types.is_integer_dtype(df["Quantity"]), "Quantity must be integer"
    assert df["InvoiceDate"].notna().all(), "InvoiceDate contains missing values"
    assert df["Product"].notna().all() and df["Product"].str.len().gt(0).all(), "Product is missing"
    assert (df["Quantity"] > 0).any(), "No positive sales rows remain"
    assert np.allclose(
        df["TotalPrice"].to_numpy(dtype=float),
        (df["Quantity"] * df["UnitPrice"]).to_numpy(dtype=float),
    ), "TotalPrice does not equal Quantity * UnitPrice"


def clean_data(
    df: pd.DataFrame,
    outlier_policy: Literal["drop", "keep", "cap"] = "drop",
    currency: str = "$",
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Clean a raw Online Retail II-style dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe from load_data().
    outlier_policy : {"drop", "keep", "cap"}, default "drop"
        "drop" excludes extreme rows (primary analysis), "keep" treats them as
        valid wholesale orders, and "cap" replaces them at the 3 x IQR fence
        (sensitivity only -- capping fabricates revenue).
    currency : str, default "$"
        Currency symbol used in log messages (e.g. "£" for the real UCI data).

    Returns
    -------
    tuple of (cleaned_df, cleaning_log)
        cleaned_df : cleaned dataframe ready for cohort analysis
        cleaning_log : list of human-readable change descriptions
    """
    if outlier_policy not in {"drop", "keep", "cap"}:
        raise ValueError("outlier_policy must be 'drop', 'keep' or 'cap'")

    log: List[str] = []
    df = df.copy()

    log.append(f"Loaded raw data: {len(df):,} rows, {len(df.columns)} columns")
    log.append(f"Initial missing values: {int(df.isnull().sum().sum())} cells")
    log.append(f"Initial duplicate rows: {int(df.duplicated().sum()):,}")

    # 1. Drop rows with missing CustomerID
    before = len(df)
    missing_mask = df["CustomerID"].isna()
    missing_value = float(
        (df.loc[missing_mask, "Quantity"] * df.loc[missing_mask, "UnitPrice"]).sum()
    )
    df = df.dropna(subset=["CustomerID"]).copy()
    df["CustomerID"] = df["CustomerID"].map(_clean_customer_id)
    log.append(
        f"Dropped {before - len(df):,} rows with missing CustomerID "
        f"(Quantity x UnitPrice value {currency}{missing_value:,.2f})"
    )

    # 2. Exact duplicate rows
    before = len(df)
    df = df.drop_duplicates().copy()
    log.append(f"Removed {before - len(df):,} exact duplicate rows")

    # 3. Product key (keep original Description untouched; no title-casing)
    missing_desc = df["Description"].isna() | (df["Description"].astype(str).str.strip() == "")
    n_missing_desc = int(missing_desc.sum())
    if n_missing_desc:
        df.loc[missing_desc, "Description"] = "UNKNOWN"
    desc = df["Description"].astype(str).str.strip()
    non_canonical = int((desc != desc.str.upper()).sum())
    df["Product"] = desc.str.upper()
    if "Country" in df.columns:
        df["Country"] = df["Country"].astype(str).str.strip()
    log.append(
        f"Created case-insensitive 'Product' key from Description "
        f"({non_canonical:,} rows had lowercase/mixed-case names; "
        "original Description preserved, no title-casing)"
        + (
            f"; {n_missing_desc:,} blank/missing Description values set to 'UNKNOWN'"
            if n_missing_desc
            else ""
        )
    )

    # 4. Outlier audit / policy
    audit = outlier_audit(df)
    log.append(
        f"Outlier audit (3xIQR upper fences on positive sales): "
        f"Quantity > {audit['q_upper']:.0f}, UnitPrice > {currency}{audit['p_upper']:,.2f}; "
        f"flagged {audit['n']:,} rows ({audit['n_both']:,} exceed both fences): "
        f"Quantity {audit['qty_min']:.0f}-{audit['qty_max']:.0f} and "
        f"UnitPrice {currency}{audit['price_min']:,.2f}-{currency}{audit['price_max']:,.2f}, versus "
        f"normal ranges {audit['normal_qty_min']:.0f}-{audit['normal_qty_max']:.0f} units and "
        f"{currency}{audit['normal_price_min']:.2f}-{currency}{audit['normal_price_max']:.2f}. "
        f"These {audit['n']:,} rows carry {currency}{audit['revenue']:,.2f} "
        f"({audit['share_pct']:.1f}% of gross sales value)."
    )
    if outlier_policy == "drop":
        df = df.loc[~audit["mask"]].copy()
        log.append(
            f"Excluded {audit['n']:,} extreme outlier rows as suspected data-entry "
            "anomalies from the primary analysis (see sensitivity checks)"
        )
    elif outlier_policy == "cap":
        q_cap = float(np.floor(audit["q_upper"]))
        p_cap = float(audit["p_upper"])
        flagged = audit["mask"]
        df.loc[flagged & (df["Quantity"] > q_cap), "Quantity"] = q_cap
        df.loc[flagged & (df["UnitPrice"] > p_cap), "UnitPrice"] = p_cap
        log.append(
            f"Capped {audit['n']:,} flagged positive-sales rows at the upper fences "
            f"(Quantity {q_cap:.0f}, UnitPrice {currency}{p_cap:,.2f}); "
            "returns were not capped; sensitivity only -- capping fabricates revenue"
        )
    else:
        log.append(
            f"Kept {audit['n']:,} rows flagged by the 3xIQR audit "
            "(treated as valid orders)"
        )

    # 5. Non-positive UnitPrice
    nonpos = df["UnitPrice"] <= 0
    n_zero = int((df["UnitPrice"] == 0).sum())
    n_neg = int((df["UnitPrice"] < 0).sum())
    df = df.loc[~nonpos].copy()
    log.append(
        f"Removed {n_zero + n_neg:,} rows with non-positive UnitPrice "
        f"({n_zero:,} zero, {n_neg:,} negative)"
    )

    # 6. Returns: keep negative quantities and net them later
    returns = df["Quantity"] < 0
    n_returns = int(returns.sum())
    return_value = float((df.loc[returns, "Quantity"] * df.loc[returns, "UnitPrice"]).sum())
    log.append(
        f"Kept {n_returns:,} negative-quantity return lines with positive UnitPrice "
        f"(total -{currency}{abs(return_value):,.2f}); returns are netted against revenue and "
        "LTV, while cohort assignment and activity use positive invoices only"
    )

    # 7. Total price and contract checks
    df["Quantity"] = df["Quantity"].astype(int)
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    log.append("Calculated 'TotalPrice' = Quantity * UnitPrice (Quantity kept as integer)")
    validate_clean_data(df, allow_duplicates=(outlier_policy == "cap"))
    if outlier_policy == "cap" and df.duplicated().any():
        log.append(
            f"Note: capping made {int(df.duplicated().sum()):,} distinct rows identical; "
            "they remain separate lines (sensitivity only)"
        )

    pos = df[df["Quantity"] > 0]
    log.append(
        f"Final cleaned dataset: {len(df):,} rows ({len(pos):,} sales lines, "
        f"{len(df) - len(pos):,} return lines), {df['CustomerID'].nunique():,} customers, "
        f"{df['Product'].nunique():,} products, net revenue {currency}{df['TotalPrice'].sum():,.2f}"
    )
    log.append(
        "Validation passed: no missing IDs, no duplicates, UnitPrice > 0, "
        "Quantity != 0 integer, TotalPrice exact"
    )

    return df, log


# ---------------------------------------------------------------------------
# Cohort construction
# ---------------------------------------------------------------------------
def build_cohort_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign each customer to the cohort of their first positive purchase month.

    Return lines are kept for revenue/LTV netting, but they do not define a
    cohort. Customers with no positive purchase row are excluded from the
    cohort table.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe with CustomerID, Quantity, InvoiceDate, TotalPrice.

    Returns
    -------
    pd.DataFrame
        Dataframe with added columns:
        - FirstPurchaseDate: date of the customer's first positive purchase
        - CohortMonth: first purchase month (Period[M])
        - OrderMonth: month of each transaction (Period[M])
        - CohortPeriod: months since first purchase (0 = first month)
    """
    pos = df.loc[df["Quantity"] > 0]
    first_purchase = (
        pos.groupby("CustomerID")["InvoiceDate"]
        .min()
        .reset_index()
        .rename(columns={"InvoiceDate": "FirstPurchaseDate"})
    )

    out = df.merge(first_purchase, on="CustomerID", how="inner")
    out["CohortMonth"] = out["FirstPurchaseDate"].dt.to_period("M")
    out["OrderMonth"] = out["InvoiceDate"].dt.to_period("M")
    out["CohortPeriod"] = (
        (out["OrderMonth"].dt.year - out["CohortMonth"].dt.year) * 12
        + (out["OrderMonth"].dt.month - out["CohortMonth"].dt.month)
    )
    return out


def build_cohort_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a monthly cohort activity matrix from positive purchases.

    Each cell is the percentage of customers in a cohort who made at least one
    positive purchase in that month since their first purchase:

    - Period 0 = first purchase month (always 100% by definition).
    - A missing (cohort, period) combination inside the observed data window is
      filled with 0.0 (no purchases that month).
    - Periods after the dataset's last month are left as NaN (not observable yet).

    This is a monthly activity rate, NOT cumulative retention: a value of 30%
    in month 3 means 30% of the cohort purchased in month 3.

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
    pos = df.loc[df["Quantity"] > 0]
    if pos.empty:
        raise ValueError("Cannot build cohort matrix without positive sales rows")

    data_end = pos["InvoiceDate"].max().to_period("M")
    cohort_sizes = pos.groupby("CohortMonth")["CustomerID"].nunique()
    cohorts = sorted(cohort_sizes.index)

    cohort_data = (
        pos.groupby(["CohortMonth", "CohortPeriod"])["CustomerID"]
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
    Calculate net revenue and LTV per customer by cohort over a fixed window.

    For each customer, only transactions in the first ``window_days`` days after
    their first positive purchase are counted (``0 <= days_since_first <
    window_days``). Negative return lines inside that window are netted against
    revenue. ``Orders`` counts positive invoices only. A fixed window keeps
    cohorts with different amounts of available history comparable.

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
    cols = ["CohortMonth", "CustomerCount", "Orders", "Revenue",
            "LTV_per_Customer", "AvgOrderValue", "WindowDays"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    all_cohorts = sorted(df["CohortMonth"].dropna().unique())
    cohort_sizes = df.groupby("CohortMonth")["CustomerID"].nunique()

    work = df
    if window_days is not None:
        days_since_first = (df["InvoiceDate"] - df["FirstPurchaseDate"]).dt.days
        work = df[(days_since_first >= 0) & (days_since_first < window_days)]

    revenue = (
        work.groupby("CohortMonth")["TotalPrice"].sum()
        .reindex(all_cohorts, fill_value=0.0)
    )
    orders = (
        work.loc[work["Quantity"] > 0]
        .groupby("CohortMonth")["InvoiceNo"]
        .nunique()
        .reindex(all_cohorts, fill_value=0)
    )

    out = pd.DataFrame({
        "CohortMonth": [str(c) for c in all_cohorts],
        "CustomerCount": [int(cohort_sizes[c]) for c in all_cohorts],
        "Orders": orders.astype(int).to_numpy(),
        "Revenue": revenue.round(2).to_numpy(),
    })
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
    drop_off = drop_off.mask(drop_off == 0, 0.0)
    return drop_off.drop(columns=[0], errors="ignore")


# ---------------------------------------------------------------------------
# Timing, summaries and sensitivity
# ---------------------------------------------------------------------------
def monthly_revenue(df: pd.DataFrame) -> pd.Series:
    """Monthly net revenue (positive sales + negative returns)."""
    month = df["InvoiceDate"].dt.to_period("M")
    return df.groupby(month)["TotalPrice"].sum()


def repeat_purchase_table(df: pd.DataFrame) -> pd.DataFrame:
    """Days from each customer's first positive purchase to their next one."""
    pos = df.loc[df["Quantity"] > 0]
    purchase_days = pos.groupby("CustomerID")["InvoiceDate"].apply(
        lambda s: np.sort(s.unique())
    )
    rows = []
    for customer_id, dates in purchase_days.items():
        first_day = pd.Timestamp(dates[0])
        later = [d for d in dates if pd.Timestamp(d) > first_day]
        rows.append({
            "CustomerID": customer_id,
            "FirstPurchaseDay": first_day,
            "DaysToSecondPurchase": (
                (pd.Timestamp(later[0]) - first_day).days if later else np.nan
            ),
        })
    return pd.DataFrame(rows)


def repeat_purchase_summary(df: pd.DataFrame) -> dict:
    """Summarise repeat-purchase timing on positive purchase days."""
    table = repeat_purchase_table(df)
    n = len(table)
    days = table["DaysToSecondPurchase"]
    out = {
        "Customers": n,
        "RepeatCustomers": int(days.notna().sum()),
        "RepeatSharePct": float(days.notna().mean() * 100) if n else np.nan,
        "MedianDaysToSecond": float(days.median()) if days.notna().any() else np.nan,
        "MeanDaysToSecond": float(days.mean()) if days.notna().any() else np.nan,
    }
    for window in (30, 60, 90, 180):
        within = int((days <= window).sum())
        out[f"Within{window}Days"] = within
        out[f"Within{window}DaysPct"] = float(within / n * 100) if n else np.nan
    no_second_60 = table[
        days.isna() | (days > 60)
    ]
    returned_later = int(no_second_60["DaysToSecondPurchase"].notna().sum())
    out["NoSecondWithin60"] = int(len(no_second_60))
    out["NoSecondWithin60EventuallyReturned"] = returned_later
    out["NoSecondWithin60EventuallyReturnedPct"] = (
        float(returned_later / len(no_second_60) * 100) if len(no_second_60) else np.nan
    )
    return out


def _pooled_activity(matrix: pd.DataFrame, cohort_sizes: pd.Series,
                     period: int) -> float:
    """Cohort-size-weighted pooled activity rate at a given period."""
    if period not in matrix.columns:
        return float("nan")
    col = matrix[period].dropna()
    if col.empty:
        return float("nan")
    keys = [pd.Period(c) for c in col.index]
    weights = cohort_sizes.reindex(keys).to_numpy(dtype=float)
    if weights.sum() == 0:
        return float("nan")
    return float((col.to_numpy(dtype=float) * weights).sum() / weights.sum())


def pooled_activity_curve(matrix: pd.DataFrame,
                          cohort_sizes: pd.Series) -> pd.Series:
    """Cohort-size-weighted pooled activity rate for every observed period."""
    periods = sorted(matrix.columns)
    return pd.Series(
        {p: _pooled_activity(matrix, cohort_sizes, p) for p in periods},
        name="PooledActivityPct",
    )


def cohort_summary(df_clean: pd.DataFrame, ltv_window: int = 90,
                   large_cohort_min: int = 20) -> dict:
    """Compute headline cohort metrics from a cleaned dataset."""
    cohort_df = build_cohort_table(df_clean)
    matrix = build_cohort_matrix(cohort_df)
    sizes = cohort_df.groupby("CohortMonth")["CustomerID"].nunique()
    ltv = calculate_ltv_by_cohort(cohort_df, window_days=ltv_window)
    repeat = repeat_purchase_summary(df_clean)

    large = ltv.loc[ltv["CustomerCount"] >= large_cohort_min]
    total_customers = int(ltv["CustomerCount"].sum())
    ltv_overall = (
        float(ltv["Revenue"].sum() / total_customers) if total_customers else float("nan")
    )

    pos = df_clean.loc[df_clean["Quantity"] > 0]
    neg = df_clean.loc[df_clean["Quantity"] < 0]
    return {
        "Rows": int(len(df_clean)),
        "SalesLines": int(len(pos)),
        "ReturnLines": int(len(neg)),
        "Customers": int(cohort_df["CustomerID"].nunique()),
        "AllCleanedCustomers": int(df_clean["CustomerID"].nunique()),
        "SalesInvoices": int(pos["InvoiceNo"].nunique()),
        "Products": int(df_clean["Product"].nunique()),
        "Cohorts": int(len(sizes)),
        "LargeCohorts": int(len(large)),
        "StartDate": str(df_clean["InvoiceDate"].min().date()),
        "EndDate": str(df_clean["InvoiceDate"].max().date()),
        "GrossSales": float(pos["TotalPrice"].sum()),
        "ReturnsValue": float(neg["TotalPrice"].sum()),
        "NetRevenue": float(df_clean["TotalPrice"].sum()),
        "Month1RepeatPct": _pooled_activity(matrix, sizes, 1),
        "Month12ActivityPct": _pooled_activity(matrix, sizes, 12),
        "LTV90PerCustomer": ltv_overall,
        "LTV90MedianLarge": float(large["LTV_per_Customer"].median()) if len(large) else float("nan"),
        "LTV90MinLarge": float(large["LTV_per_Customer"].min()) if len(large) else float("nan"),
        "LTV90MaxLarge": float(large["LTV_per_Customer"].max()) if len(large) else float("nan"),
        "RepeatCustomers": repeat["RepeatCustomers"],
        "RepeatSharePct": repeat["RepeatSharePct"],
        "MedianDaysToSecond": repeat["MedianDaysToSecond"],
        "Within60DaysPct": repeat["Within60DaysPct"],
        "Within90DaysPct": repeat["Within90DaysPct"],
        "NoSecondWithin60": repeat["NoSecondWithin60"],
        "NoSecondWithin60EventuallyReturnedPct": repeat[
            "NoSecondWithin60EventuallyReturnedPct"
        ],
    }


def _sensitivity_row(name: str, clean_df: pd.DataFrame,
                     primary_net: float, note: str) -> dict:
    summary = cohort_summary(clean_df)
    return {
        "Scenario": name,
        "Rows": summary["Rows"],
        "Customers": summary["Customers"],
        "Cohorts": summary["Cohorts"],
        "GrossSales": round(summary["GrossSales"], 2),
        "ReturnsValue": round(summary["ReturnsValue"], 2),
        "NetRevenue": round(summary["NetRevenue"], 2),
        "NetRevenueChangePct": round(
            (summary["NetRevenue"] / primary_net - 1) * 100, 2
        ) if primary_net else np.nan,
        "Month1RepeatPct": round(summary["Month1RepeatPct"], 2),
        "LTV90PerCustomer": round(summary["LTV90PerCustomer"], 2),
        "Note": note,
    }


def sensitivity_analysis(
    raw: pd.DataFrame,
    primary_policy: Literal["drop", "keep", "cap"] = "drop",
    currency: str = "$",
) -> pd.DataFrame:
    """
    Re-run the cohort pipeline under alternative outlier / returns treatments.

    Default primary (synthetic method demo): exclude extreme rows above
    3 x IQR fences and net returns. ``primary_policy="keep"`` is used for the
    real UCI data, where the 3 x IQR rule flags a large share of ordinary
    priced/wholesale orders; the drop and cap alternatives are still reported.
    In every scenario, returns are netted except in the "Ignore returns" row.
    """
    if primary_policy not in {"drop", "keep", "cap"}:
        raise ValueError("primary_policy must be 'drop', 'keep' or 'cap'")

    primary_clean, _ = clean_data(raw, outlier_policy=primary_policy, currency=currency)
    primary_net = float(primary_clean["TotalPrice"].sum())

    primary_labels = {
        "drop": ("Primary: exclude extreme rows, net returns",
                 "Reported headline"),
        "keep": ("Primary: keep all rows, net returns",
                 "All 3xIQR-flagged rows retained as valid orders; reported headline"),
        "cap": ("Primary: cap extreme rows at upper fences, net returns",
                "Capping invents revenue at the fence; reported headline"),
    }
    rows = [_sensitivity_row(
        primary_labels[primary_policy][0],
        primary_clean,
        primary_net,
        primary_labels[primary_policy][1],
    )]

    alt_labels = {
        "drop": ("Exclude 3xIQR extreme rows",
                 "Flagged rows removed as suspected extremes"),
        "keep": ("Keep extreme rows as valid wholesale orders",
                 "Same flagged rows treated as real orders; they dominate revenue"),
        "cap": ("Cap extreme rows at upper fences (winsorized)",
                "Capping invents revenue at the fence; shown only to size the old bias"),
    }
    for policy in ("keep", "drop", "cap"):
        if policy == primary_policy:
            continue
        alt_clean, _ = clean_data(raw, outlier_policy=policy, currency=currency)
        label, note = alt_labels[policy]
        rows.append(_sensitivity_row(label, alt_clean, primary_net, note))

    gross_clean = primary_clean.loc[primary_clean["Quantity"] > 0].copy()
    rows.append(_sensitivity_row(
        "Ignore returns (gross sales)",
        gross_clean, primary_net,
        "Same clean rows as primary; return lines removed instead of netted",
    ))

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Saving helpers
# ---------------------------------------------------------------------------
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
