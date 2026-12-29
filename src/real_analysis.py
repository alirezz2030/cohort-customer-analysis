"""
Real-data cohort analysis on UCI Online Retail II using cohort_analysis.py.

Run from the project root after downloading the real dataset:
    python src/download_real_data.py
    python src/real_analysis.py

Primary policy: the *same* shared rules as the synthetic demo and the
companion RFM repository -- exclude explicit non-product adjustment/service
lines (POST, DOT, M, D, C2, carriage/charges, etc.) before the outlier audit,
then exclude rows that exceed BOTH 3 x IQR upper fences on positive product
sales lines, net returns. Non-product lines are quantified separately; the
both-fences rule is audited on the product base. ``keep`` and ``cap``
outliers, including non-product lines and ignoring returns are reported as
sensitivity checks only.

Outputs:
    reports/real/non_product_exclusions.csv
    reports/real/cleaning_log.txt
    reports/real/cohort_matrix.csv
    reports/real/ltv_by_cohort.csv
    reports/real/retention_drop_off.csv
    reports/real/pooled_activity.csv
    reports/real/monthly_revenue.csv
    reports/real/sensitivity_analysis.csv
    reports/real/repeat_timing_summary.csv
    reports/real/summary.json
    reports/figures/05_real_monthly_revenue.png
    reports/figures/06_real_cohort_retention_heatmap.png
    reports/figures/07_real_ltv_by_cohort.png
    reports/figures/08_real_retention_drop_off.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import cohort_analysis as ca

DEFAULT_RAW = Path("data/real/online_retail_ii_real.csv.gz")
DEFAULT_REPORTS = Path("reports/real")
DEFAULT_FIGURES = Path("reports/figures")
DEFAULT_PROCESSED = Path("data/processed")


def _style() -> None:
    sns.set_style("whitegrid")
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["font.size"] = 11


def plot_real_monthly_revenue(monthly: pd.Series, fig_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.2))
    x = monthly.index.to_timestamp()
    ax.plot(x, monthly.values, marker="o", color="#2ecc71",
            linewidth=2, markersize=5)
    ax.set_title("Real UCI Online Retail II — Monthly Net Revenue (GBP)",
                 fontweight="bold")
    ax.set_ylabel("Net revenue (£, sales minus returns)")
    ax.set_xlabel("Month")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"£{v:,.0f}"))
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(fig_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_real_heatmap(matrix: pd.DataFrame, cohort_sizes: pd.Series,
                      fig_path: Path) -> None:
    row_labels = [
        f"{c} (n={int(cohort_sizes[pd.Period(c)])})" for c in matrix.index
    ]
    height = max(8.0, 0.42 * len(matrix) + 2.5)
    fig, ax = plt.subplots(figsize=(18, height))
    sns.heatmap(
        matrix.astype(float),
        annot=True,
        fmt=".0f",
        cmap="YlGnBu_r",
        vmin=0,
        vmax=100,
        annot_kws={"size": 6},
        cbar_kws={"label": "Active in month (%)"},
        yticklabels=row_labels,
        ax=ax,
    )
    ax.set_title(
        "Real UCI Online Retail II — Monthly Cohort Activity Rate "
        "(not cumulative retention)",
        fontweight="bold",
    )
    ax.set_xlabel("Months Since First Purchase (Cohort Period)")
    ax.set_ylabel("Cohort Month (First Purchase)")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_real_ltv(ltv: pd.DataFrame, fig_path: Path,
                  min_customers: int = 50) -> None:
    cohorts = ltv["CohortMonth"].astype(str)
    values = ltv["LTV_per_Customer"]
    labels = [f"{c}\n(n={n})" for c, n in zip(cohorts, ltv["CustomerCount"])]
    colors = ["#3498db" if n >= min_customers else "#bdc3c7"
              for n in ltv["CustomerCount"]]

    fig, ax = plt.subplots(figsize=(14, 5.6))
    bars = ax.bar(range(len(cohorts)), values, color=colors)
    ax.set_xticks(range(len(cohorts)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_title(
        "Real UCI Online Retail II — 90-Day Net LTV per Customer by Cohort",
        fontweight="bold",
    )
    ax.set_ylabel("90-day net LTV per customer (£)")
    ax.set_xlabel("Cohort Month")
    ax.set_ylim(0, max(values) * 1.25 if len(values) else 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"£{v:,.0f}"))
    ax.grid(True, alpha=0.3, axis="y")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"£{value:,.0f}", ha="center", va="bottom", fontsize=7)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="#3498db", label=f"n ≥ {min_customers} customers"),
        Patch(facecolor="#bdc3c7",
              label=f"n < {min_customers} customers (small cohort)"),
    ], loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_real_dropoff(drop_off: pd.DataFrame, cohort_sizes: pd.Series,
                      fig_path: Path) -> None:
    row_labels = [
        f"{c} (n={int(cohort_sizes[pd.Period(c)])})" for c in drop_off.index
    ]
    height = max(8.0, 0.42 * len(drop_off) + 2.5)
    fig, ax = plt.subplots(figsize=(18, height))
    sns.heatmap(
        drop_off.astype(float),
        annot=True,
        fmt=".0f",
        cmap="RdYlGn_r",
        center=0,
        annot_kws={"size": 6},
        cbar_kws={"label": "Change in activity (pp); positive = decline"},
        yticklabels=row_labels,
        ax=ax,
    )
    ax.set_title(
        "Real UCI Online Retail II — Month-over-Month Change in Cohort Activity",
        fontweight="bold",
    )
    ax.set_xlabel("Months Since First Purchase (Cohort Period)")
    ax.set_ylabel("Cohort Month (First Purchase)")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def run(raw_path: str | Path = DEFAULT_RAW,
        reports_dir: str | Path = DEFAULT_REPORTS,
        figures_dir: str | Path = DEFAULT_FIGURES,
        processed_dir: str | Path = DEFAULT_PROCESSED) -> dict:
    """Run the full real-data cohort analysis and save reports/figures."""
    raw_path = Path(raw_path)
    reports_dir = Path(reports_dir)
    figures_dir = Path(figures_dir)
    processed_dir = Path(processed_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    _style()
    raw = ca.load_data(raw_path)
    clean, log = ca.clean_data(raw, outlier_policy="drop", currency="£")
    # Both audits use the same cleaned base before the outlier exclusion:
    # non-product lines are summarised separately, then outliers on product lines.
    non_product = ca.non_product_audit(raw)
    keep_clean, _ = ca.clean_data(raw, outlier_policy="keep", currency="£")
    audit = ca.outlier_audit(keep_clean)
    non_product.to_csv(reports_dir / "non_product_exclusions.csv", index=False)
    ca.save_cleaning_log(log, reports_dir / "cleaning_log.txt")
    ca.save_clean_data(clean, processed_dir / "online_retail_ii_real_cleaned.csv")

    cohort_df = ca.build_cohort_table(clean)
    matrix = ca.build_cohort_matrix(cohort_df)
    cohort_sizes = cohort_df.groupby("CohortMonth")["CustomerID"].nunique()
    ltv = ca.calculate_ltv_by_cohort(cohort_df, window_days=90)
    drop_off = ca.retention_drop_off(matrix)
    monthly = ca.monthly_revenue(clean)
    repeat = ca.repeat_purchase_summary(clean)
    sensitivity = ca.sensitivity_analysis(raw, currency="£")
    summary = ca.cohort_summary(clean)

    ca.save_cohort_matrix(matrix, reports_dir / "cohort_matrix.csv")
    ca.save_ltv(ltv, reports_dir / "ltv_by_cohort.csv")
    ca.save_drop_off(drop_off, reports_dir / "retention_drop_off.csv")
    pooled_curve = ca.pooled_activity_curve(matrix, cohort_sizes)
    pd.DataFrame({
        "CohortPeriod": pooled_curve.index.astype(int),
        "PooledActivityPct": pooled_curve.values.round(2),
    }).to_csv(reports_dir / "pooled_activity.csv", index=False)
    monthly_out = pd.DataFrame({
        "Month": monthly.index.astype(str),
        "NetRevenueGBP": monthly.values.round(2),
    })
    monthly_out.to_csv(reports_dir / "monthly_revenue.csv", index=False)
    sensitivity.to_csv(reports_dir / "sensitivity_analysis.csv", index=False)
    pd.DataFrame([repeat]).to_csv(
        reports_dir / "repeat_timing_summary.csv", index=False
    )
    with open(reports_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_real_monthly_revenue(monthly, figures_dir / "05_real_monthly_revenue.png")
    plot_real_heatmap(matrix, cohort_sizes,
                      figures_dir / "06_real_cohort_retention_heatmap.png")
    plot_real_ltv(ltv, figures_dir / "07_real_ltv_by_cohort.png")
    plot_real_dropoff(drop_off, cohort_sizes,
                      figures_dir / "08_real_retention_drop_off.png")

    return {
        "raw": raw,
        "clean": clean,
        "log": log,
        "cohort_df": cohort_df,
        "matrix": matrix,
        "cohort_sizes": cohort_sizes,
        "ltv": ltv,
        "drop_off": drop_off,
        "monthly": monthly,
        "repeat_timing": repeat,
        "sensitivity": sensitivity,
        "summary": summary,
        "pooled_activity": pooled_curve,
        "audit": audit,
        "non_product": non_product,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    args = parser.parse_args()
    result = run(args.raw, args.reports, args.figures, args.processed)
    s = result["summary"]
    print(f"Real dataset: {s['Rows']:,} cleaned rows, {s['Customers']:,} cohort "
          f"customers, {s['Cohorts']} cohorts")
    print(f"Net revenue: £{s['NetRevenue']:,.2f} | Month-1 repeat: "
          f"{s['Month1RepeatPct']:.1f}% | Month-12 activity: "
          f"{s['Month12ActivityPct']:.1f}%")
    print(f"90-day net LTV per customer: £{s['LTV90PerCustomer']:,.2f}")


if __name__ == "__main__":
    main()
