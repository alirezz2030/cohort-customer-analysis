"""
Download and prepare the real UCI Online Retail II dataset.

Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii
The archive contains one Excel workbook with two annual sheets. Both sheets
are combined into a single gzipped CSV with the same 8 columns as the
synthetic method-demo file:

    data/real/online_retail_ii_real.csv.gz

Run from the project root:
    python src/download_real_data.py
"""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"


def download_and_prepare(output_path: str | Path,
                         url: str = UCI_URL) -> Path:
    """Download the UCI archive, combine both sheets and save as CSV.GZ."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = output_path.parent / "_uci_download"
    work_dir.mkdir(parents=True, exist_ok=True)
    zip_path = work_dir / "online_retail_ii.zip"

    print(f"Downloading {url} ...")
    urllib.request.urlretrieve(url, zip_path)

    print("Extracting workbook ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(work_dir)

    workbooks = sorted(work_dir.glob("*.xlsx"))
    if not workbooks:
        raise FileNotFoundError("No .xlsx workbook found in the UCI archive")
    workbook = workbooks[0]

    print(f"Reading both sheets from {workbook.name} ...")
    sheets = pd.read_excel(workbook, sheet_name=None)
    parts = []
    for sheet_name, part in sheets.items():
        print(f"  {sheet_name}: {len(part):,} rows")
        parts.append(part)
    combined = pd.concat(parts, ignore_index=True)

    # The UCI workbook uses slightly different column names; map them to the
    # schema shared with the synthetic method-demo file.
    combined = combined.rename(columns={
        "Invoice": "InvoiceNo",
        "Price": "UnitPrice",
        "Customer ID": "CustomerID",
    })

    expected = ["InvoiceNo", "StockCode", "Description", "Quantity",
                "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
    missing = [c for c in expected if c not in combined.columns]
    if missing:
        raise ValueError(f"UCI workbook is missing expected columns: {missing}")
    combined = combined[expected]
    combined["InvoiceDate"] = pd.to_datetime(combined["InvoiceDate"])

    combined.to_csv(output_path, index=False, compression="gzip")
    print(f"Wrote {len(combined):,} rows to {output_path} "
          f"({output_path.stat().st_size / 1e6:.1f} MB)")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/real/online_retail_ii_real.csv.gz"),
    )
    args = parser.parse_args()
    download_and_prepare(args.output)


if __name__ == "__main__":
    main()
