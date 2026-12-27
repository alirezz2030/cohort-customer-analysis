"""Unit and regression tests for the cohort analysis pipeline."""

from __future__ import annotations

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
    assert len(sens) == 4
    primary = sens.iloc[0]
    assert primary["NetRevenue"] == pytest.approx(3_988_562.78, abs=0.01)
    cap = sens.loc[sens.index.str.startswith("Cap extreme")]
    keep = sens.loc[sens.index.str.startswith("Keep extreme")]
    gross = sens.loc[sens.index.str.startswith("Ignore returns")]
    assert cap["NetRevenue"].iloc[0] > primary["NetRevenue"] * 1.2
    assert keep["NetRevenue"].iloc[0] > primary["NetRevenue"] * 4
    assert gross["NetRevenue"].iloc[0] == pytest.approx(4_195_598.90, abs=0.01)
