"""Unit and regression tests for the cohort analysis pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cohort_analysis as ca
import generate_data

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "online_retail_ii.csv"


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return ca.load_data(RAW_PATH)


@pytest.fixture(scope="module")
def cleaned(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    return ca.clean_data(raw, outlier_policy="drop")


def test_generator_reproduces_checked_in_raw_file() -> None:
    generated = generate_data.generate(seed=2025)
    generated["InvoiceDate"] = pd.to_datetime(generated["InvoiceDate"])
    checked_in = ca.load_data(RAW_PATH)
    pd.testing.assert_frame_equal(generated, checked_in)


def test_clean_data_keeps_returns_nets_revenue_and_preserves_descriptions(
    cleaned: tuple[pd.DataFrame, list[str]]
) -> None:
    df, log = cleaned
    ca.validate_clean_data(df)

    assert len(df) == 4390
    assert (df["Quantity"] > 0).sum() == 4163
    assert (df["Quantity"] < 0).sum() == 227
    assert df["CustomerID"].nunique() == 500
    assert df.loc[df["Quantity"] > 0, "TotalPrice"].sum() == pytest.approx(4_195_598.90, abs=0.01)
    assert df.loc[df["Quantity"] < 0, "TotalPrice"].sum() == pytest.approx(-207_036.12, abs=0.01)
    assert df["TotalPrice"].sum() == pytest.approx(3_988_562.78, abs=0.01)

    # Original Description casing is preserved; Product is an uppercase key only.
    assert df["Description"].str.contains(r"[a-z]").sum() > 0
    assert df["Product"].str.isupper().all()

    # The log only reports real lowercase/mixed-case rows, never "all rows".
    product_log = next(e for e in log if "'Product'" in e)
    assert "rows had lowercase/mixed-case names" in product_log
    assert "74 rows had lowercase/mixed-case names" in product_log
    assert "no title-casing" in product_log
    assert not any("Title Case" in entry for entry in log)
    assert any("netted" in entry for entry in log)


def test_outlier_policies_match_rfm_protocol(raw: pd.DataFrame) -> None:
    primary, _ = ca.clean_data(raw, outlier_policy="drop")
    kept, _ = ca.clean_data(raw, outlier_policy="keep")
    capped, _ = ca.clean_data(raw, outlier_policy="cap")

    audit = ca.outlier_audit(kept)
    assert audit["n"] == audit["n_both"] == 46
    assert audit["n_qty_only"] == audit["n_price_only"] == 0
    assert audit["q_upper"] == pytest.approx(45.0)
    assert audit["p_upper"] == pytest.approx(443.61)
    # Only rows above BOTH fences are flagged by the shared rule.
    assert not (audit["mask"] & ~(
        (kept["Quantity"] > audit["q_upper"]) & (kept["UnitPrice"] > audit["p_upper"])
    )).any()
    assert len(kept) == len(capped) == len(primary) + 46 == 4436
    assert kept["TotalPrice"].sum() == pytest.approx(19_869_035.94, abs=0.01)
    assert capped["TotalPrice"].sum() == pytest.approx(4_906_835.48, abs=0.01)
    assert capped["Quantity"].max() <= 45
    assert capped["UnitPrice"].max() == pytest.approx(443.61, abs=1e-9)


def test_cohort_matrix_activity_is_positive_purchase_share() -> None:
    df = pd.DataFrame({
        "InvoiceNo": ["1", "2", "3", "4"],
        "InvoiceDate": pd.to_datetime([
            "2024-01-10", "2024-02-12", "2024-01-20", "2024-02-21",
        ]),
        "Quantity": [1, -1, 1, 1],
        "UnitPrice": [10.0, 10.0, 20.0, 20.0],
        "CustomerID": ["A", "A", "B", "B"],
        "TotalPrice": [10.0, -10.0, 20.0, 20.0],
        "Product": ["X", "X", "Y", "Y"],
    })
    cohort = ca.build_cohort_table(df)
    matrix = ca.build_cohort_matrix(cohort)
    assert matrix.loc["2024-01", 0] == 100.0
    # Month 1: A's return line is not activity; only B has a positive purchase.
    assert matrix.loc["2024-01", 1] == 50.0

    ltv = ca.calculate_ltv_by_cohort(cohort, window_days=90)
    row = ltv.loc[ltv["CohortMonth"] == "2024-01"].iloc[0]
    assert row["CustomerCount"] == 2
    assert row["Orders"] == 3  # positive invoices only, return invoice excluded
    assert row["Revenue"] == pytest.approx(40.0)  # net of the return


def test_sensitivity_reports_outlier_and_return_scenarios(raw: pd.DataFrame) -> None:
    sens = ca.sensitivity_analysis(raw).set_index("Scenario")
    assert len(sens) == 5
    primary = sens.iloc[0]
    assert primary["NetRevenue"] == pytest.approx(3_988_562.78, abs=0.01)
    old_base = sens.loc[sens.index.str.startswith("Include non-product")]
    cap = sens.loc[sens.index.str.startswith("Cap extreme")]
    keep = sens.loc[sens.index.str.startswith("Keep extreme")]
    gross = sens.loc[sens.index.str.startswith("Ignore returns")]
    # The synthetic generator has no non-product lines, so this row equals primary.
    assert old_base["NetRevenue"].iloc[0] == pytest.approx(primary["NetRevenue"], abs=0.01)
    assert cap["NetRevenue"].iloc[0] > primary["NetRevenue"] * 1.2
    assert keep["NetRevenue"].iloc[0] > primary["NetRevenue"] * 4
    assert gross["NetRevenue"].iloc[0] == pytest.approx(4_195_598.90, abs=0.01)


def test_non_product_lines_excluded_before_outlier_audit_and_revenue() -> None:
    base = pd.Timestamp("2024-01-15 10:00:00")
    rows = []
    for i in range(1, 11):
        rows.append({
            "InvoiceNo": "100", "StockCode": f"S{i}", "Description": f"item {i}",
            "Quantity": 1, "InvoiceDate": base, "UnitPrice": float(i),
            "CustomerID": "A", "Country": "UK",
        })
    rows.extend([
        {"InvoiceNo": "101", "StockCode": "POST", "Description": "POSTAGE",
         "Quantity": 100, "InvoiceDate": base, "UnitPrice": 1000.0,
         "CustomerID": "A", "Country": "UK"},
        {"InvoiceNo": "C102", "StockCode": "M", "Description": "Manual",
         "Quantity": -2, "InvoiceDate": base, "UnitPrice": 10.0,
         "CustomerID": "A", "Country": "UK"},
    ])
    raw = pd.DataFrame(rows)

    clean, log = ca.clean_data(raw, outlier_policy="drop")
    ca.validate_clean_data(clean)
    assert len(clean) == 10
    assert clean["TotalPrice"].sum() == pytest.approx(55.0)
    assert not clean["StockCode"].isin(["POST", "M"]).any()
    assert any("Excluded 2 non-product adjustment rows" in entry for entry in log)
    assert any("gross $100,000.00, returns -$20.00 and net $99,980.00" in entry for entry in log)

    audit = ca.non_product_audit(raw).set_index("StockCode")
    assert audit.loc["POST", "Rows"] == 1
    assert audit.loc["POST", "NetValue"] == pytest.approx(100_000.0)
    assert audit.loc["M", "Rows"] == 1
    assert audit.loc["M", "NetValue"] == pytest.approx(-20.0)

    # Keeping non-product lines is a sensitivity-only frame and is not valid
    # under the primary products-only contract.
    with_np, _ = ca.clean_data(raw, outlier_policy="keep", exclude_non_product=False)
    assert len(with_np) == 12
    ca.validate_clean_data(with_np, require_products_only=False)
    with pytest.raises(AssertionError, match="Non-product adjustment lines"):
        ca.validate_clean_data(with_np)


def test_cap_policy_only_changes_flagged_rows_and_leaves_returns_alone() -> None:
    """Capping must not touch price-only rows or return lines."""
    base = pd.Timestamp("2024-01-15 10:00:00")
    rows = []
    for i in range(1, 11):
        rows.append({
            "InvoiceNo": "1", "StockCode": f"S{i}", "Description": f"item {i}",
            "Quantity": 1, "InvoiceDate": base, "UnitPrice": float(i),
            "CustomerID": "A", "Country": "UK",
        })
    rows.extend([
        {"InvoiceNo": "2", "StockCode": "SX", "Description": "bulk item",
         "Quantity": 100, "InvoiceDate": base, "UnitPrice": 1000.0,
         "CustomerID": "A", "Country": "UK"},
        {"InvoiceNo": "3", "StockCode": "SY", "Description": "premium item",
         "Quantity": 1, "InvoiceDate": base, "UnitPrice": 5000.0,
         "CustomerID": "A", "Country": "UK"},
        {"InvoiceNo": "C1", "StockCode": "SR", "Description": "returned item",
         "Quantity": -1, "InvoiceDate": base, "UnitPrice": 5000.0,
         "CustomerID": "A", "Country": "UK"},
    ])
    raw = pd.DataFrame(rows)

    kept, _ = ca.clean_data(raw, outlier_policy="keep")
    audit = ca.outlier_audit(kept)
    assert audit["n"] == 1
    capped, _ = ca.clean_data(raw, outlier_policy="cap")
    assert len(capped) == len(raw)

    flagged = capped.loc[capped["InvoiceNo"] == "2"].iloc[0]
    assert flagged["Quantity"] == int(audit["q_upper"])
    assert flagged["UnitPrice"] == pytest.approx(audit["p_upper"])

    price_only = capped.loc[capped["InvoiceNo"] == "3"].iloc[0]
    assert price_only["Quantity"] == 1
    assert price_only["UnitPrice"] == 5000.0

    returned = capped.loc[capped["InvoiceNo"] == "C1"].iloc[0]
    assert returned["Quantity"] == -1
    assert returned["UnitPrice"] == 5000.0


def test_committed_real_reports_match_real_run() -> None:
    real_dir = ROOT / "reports" / "real"
    summary = json.loads((real_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["Rows"] == 794_044
    assert summary["SalesLines"] == 776_461
    assert summary["ReturnLines"] == 17_583
    assert summary["Customers"] == 5_852
    assert summary["AllCleanedCustomers"] == 5_875
    assert summary["Products"] == 5_240
    assert summary["Cohorts"] == 25
    assert summary["LargeCohorts"] == 25
    assert summary["StartDate"] == "2009-12-01"
    assert summary["EndDate"] == "2011-12-09"
    assert summary["GrossSales"] == pytest.approx(16_988_839.81, abs=0.01)
    assert summary["ReturnsValue"] == pytest.approx(-709_923.43, abs=0.01)
    assert summary["NetRevenue"] == pytest.approx(16_278_916.38, abs=0.01)
    assert summary["Month1RepeatPct"] == pytest.approx(23.0426, abs=1e-3)
    assert summary["Month12ActivityPct"] == pytest.approx(22.3870, abs=1e-3)
    assert summary["LTV90PerCustomer"] == pytest.approx(789.1200, abs=1e-3)
    assert summary["RepeatCustomers"] == 4_235
    assert summary["MedianDaysToSecond"] == pytest.approx(56.0)

    log = (real_dir / "cleaning_log.txt").read_text(encoding="utf-8")
    assert "1,067,371 rows" in log
    assert "Excluded 3,746 non-product adjustment rows" in log
    assert "flagged 25 rows" in log
    assert "£78,437.91 (0.46% of gross product sales value)" in log
    assert "Final cleaned dataset: 794,044 rows" in log

    non_product = pd.read_csv(real_dir / "non_product_exclusions.csv")
    assert len(non_product) == 14
    assert non_product["Rows"].sum() == 3_746
    assert non_product["NetValue"].sum() == pytest.approx(-67_363.00, abs=0.01)
    by_code = non_product.set_index("StockCode")
    assert by_code.loc["POST", "Rows"] == 1_983
    assert by_code.loc["POST", "NetValue"] == pytest.approx(110_338.51, abs=0.01)
    assert by_code.loc["DOT", "Rows"] == 16
    assert by_code.loc["DOT", "NetValue"] == pytest.approx(11_906.36, abs=0.01)

    sens = pd.read_csv(real_dir / "sensitivity_analysis.csv")
    assert len(sens) == 5
    assert sens["Scenario"].iloc[0].startswith("Primary: product lines")
    assert sens["NetRevenue"].iloc[0] == pytest.approx(summary["NetRevenue"], abs=0.02)
    # Return lines are never re-priced by the outlier policy. Row 1 is the old
    # base (with non-product returns), rows 2-3 keep the primary product base,
    # and the final row is "ignore returns" (no returns by construction).
    assert sens["ReturnsValue"].iloc[[0, 2, 3]].nunique() == 1
    assert sens["ReturnsValue"].iloc[0] == pytest.approx(-709_923.43, abs=0.02)
    assert sens["ReturnsValue"].iloc[1] == pytest.approx(-1_084_812.98, abs=0.02)
    assert sens["ReturnsValue"].iloc[4] == pytest.approx(0.0)
    # Row 1 is the old base including the 3,746 non-product lines.
    assert sens["NetRevenue"].iloc[1] == pytest.approx(16_211_553.38, abs=0.02)
    assert sens["NetRevenue"].iloc[2] == pytest.approx(16_357_354.29, abs=0.02)
    assert sens["NetRevenue"].iloc[3] == pytest.approx(16_290_728.88, abs=0.02)
    assert sens["NetRevenue"].iloc[4] == pytest.approx(16_988_839.81, abs=0.02)

    ltv = pd.read_csv(real_dir / "ltv_by_cohort.csv")
    assert len(ltv) == 25
    assert (ltv["CustomerCount"] >= 20).all()
    assert ltv["LTV_per_Customer"].min() == pytest.approx(471.39, abs=0.01)
    assert ltv["LTV_per_Customer"].max() == pytest.approx(1_446.83, abs=0.01)
    assert pd.read_csv(real_dir / "repeat_timing_summary.csv").iloc[0]["RepeatCustomers"] == 4_235


def test_comparison_csv_matches_synthetic_and_real_summaries() -> None:
    synthetic = json.loads((ROOT / "reports" / "synthetic_summary.json").read_text(encoding="utf-8"))
    real = json.loads((ROOT / "reports" / "real" / "summary.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(ROOT / "reports" / "comparison_summary.csv")
    by_metric = comparison.set_index("Metric")
    assert len(comparison) == 16
    assert by_metric.loc["Cleaned rows (primary)", "Synthetic method demo (seed 2025)"] == f"{synthetic['Rows']:,}"
    assert by_metric.loc["Cleaned rows (primary)", "Real UCI Online Retail II"] == f"{real['Rows']:,}"
    assert by_metric.loc["Net revenue", "Real UCI Online Retail II"] == f"£{real['NetRevenue']:,.2f}"
    assert by_metric.loc["Pooled 90-day net LTV / customer", "Synthetic method demo (seed 2025)"] == (
        f"${synthetic['LTV90PerCustomer']:,.2f}"
    )
    assert by_metric.loc["Pooled 90-day net LTV / customer", "Real UCI Online Retail II"] == (
        f"£{real['LTV90PerCustomer']:,.2f}"
    )


def test_readme_documents_real_run_colab_and_renamed_synthetic_finding() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "colab.research.google.com/github/alirezz2030/cohort-customer-analysis/blob/main/notebooks/01_cohort_retention_analysis.ipynb" in readme
    assert "Repeat purchase on synthetic data" in readme
    assert "A pause is not a loss" not in readme
    assert "mybinder.org" not in readme
    assert "real-data analysis lives in the [RFM repository]" not in readme
    assert "794,044" in readme
    assert "£16,278,916.38" in readme
    assert "non-product" in readme
    assert "3,746" in readme
    assert "reports/real/" in readme or "reports/real" in readme
    for figure in (
        "reports/figures/05_real_monthly_revenue.png",
        "reports/figures/06_real_cohort_retention_heatmap.png",
        "reports/figures/07_real_ltv_by_cohort.png",
    ):
        assert (ROOT / figure).exists()
        assert figure in readme
        assert (ROOT / "README.md").exists()
