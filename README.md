# 📈 Cohort & Retention Analysis — Online Retail

## Customer Retention Portfolio Project

**Business Question:** Which customer cohorts retain best, and where are we losing them?

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-orange?style=for-the-badge&logo=jupyter" />
  <img src="https://img.shields.io/badge/Analysis-Cohort%20%26%20Retention-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" />
  <a href="https://mybinder.org/v2/gh/alirezz2030/cohort-customer-analysis/main?labpath=notebooks/01_cohort_retention_analysis.ipynb">
    <img src="https://img.shields.io/badge/Live%20Demo-%23f6e05e?style=for-the-badge" />
  </a>
</p>

---

## 🎯 Project Overview

**Goal:** Understand customer retention patterns, measure lifetime value (LTV) by cohort, and identify exactly where customers drop off.

**Dataset:** Online Retail II-style e-commerce dataset (5,100 transactions, 500+ customers, 24 months)

**Method:** Cohort analysis — group customers by first-purchase month, track retention month-over-month, calculate LTV per cohort, and identify retention drop-off points.

---

## 📁 Repository Structure

```
cohort-customer-analysis/
│
├── data/
│   ├── raw/
│   │   └── online_retail_ii.csv          # Raw, messy dataset (5,100 rows)
│   └── processed/
│       ├── online_retail_ii_cleaned.csv  # Cleaned dataset (4,235 rows)
│       └── rfm_customer_segments.csv     # RFM segments (if available)
│
├── notebooks/
│   └── 01_cohort_retention_analysis.ipynb   # Main analysis notebook
│
├── src/
│   └── cohort_analysis.py              # Reusable cohort analysis module
│
├── reports/
│   ├── cleaning_log.txt                      # Full audit trail of cleaning changes
│   ├── cohort_matrix.csv                     # Retention matrix by cohort
│   ├── ltv_by_cohort.csv                     # LTV per cohort
│   ├── retention_drop_off.csv                # Month-over-month drop-off
│   └── figures/                              # 4 polished charts (PNG)
│       ├── 01_monthly_revenue.png
│       ├── 02_cohort_retention_heatmap.png
│       ├── 03_ltv_by_cohort.png
│       └── 04_retention_drop_off.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run the analysis

Open the notebook in Jupyter:

```bash
jupyter notebook notebooks/01_cohort_retention_analysis.ipynb
```

Or run it non-interactively:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_cohort_retention_analysis.ipynb
```

### Data

The raw dataset (`data/raw/online_retail_ii.csv`) is intentionally "messy"—missing CustomerIDs, duplicate rows, returns, inconsistent text, and outliers—reflecting real-world retail conditions.

---

## 📊 Key Insights

### 1. Month 0–1 is the critical retention window
The retention heatmap shows the sharpest drop-off happens between a customer's first purchase month and the next. Customers who don't return within 60 days are unlikely to come back.

### 2. LTV varies significantly by cohort
Some cohorts generate 2–3× more lifetime value per customer than others. Early cohorts (2023-01, 2023-02) tend to have higher LTV than later cohorts.

### 3. Retention is the growth lever
Retaining existing customers is cheaper than acquiring new ones. A 5% increase in retention can significantly boost lifetime revenue.

### 4. Cohort quality varies over time
Later cohorts (late 2023, early 2024) show lower retention rates, suggesting potential product, service, or market saturation issues.

---

## 📊 Example Charts

| Chart | What it shows |
|-------|---------------|
| `01_monthly_revenue.png` | Monthly revenue trend over time |
| `02_cohort_retention_heatmap.png` | Retention % by cohort month and period |
| `03_ltv_by_cohort.png` | Lifetime value per customer by cohort |
| `04_retention_drop_off.png` | Month-over-month drop-off heatmap |

---

## 🛠️ Technologies Used

- **Python 3.11**
- **Pandas** — data manipulation
- **NumPy** — numerical operations
- **Matplotlib / Seaborn** — data visualization
- **Jupyter** — interactive notebook

---

## 👤 Author

**Alireza** — Data Analyst / SQL & Python Enthusiast

GitHub: [github.com/alirezz2030](https://github.com/alirezz2030)  
LinkedIn: [linkedin.com/in/narimannamjo](https://www.linkedin.com/in/narimannamjo)

---

## 🔗 Share

[![Share on LinkedIn](https://img.shields.io/badge/Share%20on-LinkedIn-blue?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/shareArticle?mini=true&url=https://github.com/alirezz2030/cohort-customer-analysis&title=Cohort%20%26%20Retention%20Analysis&summary=An%20end-to-end%20cohort%20and%20retention%20analysis%20project%20using%20Python%20and%20the%20Online%20Retail%20dataset.&source=https://github.com/alirezz2030)

---

## 📄 License

MIT License.
