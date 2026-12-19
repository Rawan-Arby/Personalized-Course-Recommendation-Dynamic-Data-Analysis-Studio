"""
01_eda_module.py
================
Dataset-independent Exploratory Data Analysis (EDA) & Data Quality Audit Engine.
Optimized for MOOC / Canvas Network (CNPC_cleaned.csv) datasets and any tabular CSV.

Main functions:
- detect_hidden_missing(df, extra_tokens=None)
- compute_quality_score(audit_dict)
- generate_quality_audit(df, target_col=None, id_cols=None)
- summarize_numeric_and_outliers(df, numeric_cols=None)
- summarize_categorical(df, cat_cols=None, top_n=10)
- analyze_mooc_specifics(df, user_col="userid_DI", course_col="course_id_DI", ...)
- plot_eda_figures(df, output_dir="eda_plots", max_num_plots=6, max_cat_plots=4)
- export_html_report(df, output_path="EDA_Quality_Report.html", title="EDA & Data Quality Report")
"""

from __future__ import annotations

import html
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


DEFAULT_HIDDEN_MISSING_TOKENS = {
    "", " ", "na", "n/a", "nan", "null", "none", "nil", "missing",
    "unknown", "unk", "?", "-", "--", "---", "not available", "undefined",
    "inf", "-inf"
}


def detect_hidden_missing(
    df: pd.DataFrame,
    extra_tokens: Optional[Sequence[str]] = None,
    treat_not_provided_as_label: bool = True,
) -> pd.DataFrame:
    """
    Scan object/string columns for disguised missing values (whitespace, '?', 'N/A', 'null', etc.).
    Returns a DataFrame summarizing token counts per column.
    """
    tokens = set(DEFAULT_HIDDEN_MISSING_TOKENS)
    if not treat_not_provided_as_label:
        tokens.add("not provided")
    if extra_tokens:
        tokens.update(str(t).strip().lower() for t in extra_tokens)

    rows = []
    obj_cols = df.select_dtypes(include=["object", "string", "category"]).columns
    for col in obj_cols:
        series = df[col]
        non_null = series.dropna().astype(str).str.strip().str.lower()
        mask = non_null.isin(tokens)
        count = int(mask.sum())
        if count > 0:
            found_tokens = non_null[mask].value_counts().head(5).to_dict()
            rows.append({
                "column": col,
                "hidden_missing_count": count,
                "hidden_missing_pct": round(100.0 * count / max(len(df), 1), 2),
                "top_tokens": found_tokens,
            })
    return pd.DataFrame(rows, columns=["column", "hidden_missing_count", "hidden_missing_pct", "top_tokens"])


def summarize_numeric_and_outliers(
    df: pd.DataFrame,
    numeric_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Compute descriptive statistics, skewness, kurtosis, zero-rate, negative-rate,
    and IQR outlier counts for numeric columns.
    """
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    records = []
    for col in numeric_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        valid = s.dropna()
        n_valid = len(valid)
        if n_valid == 0:
            records.append({"column": col, "count": 0, "missing_pct": 100.0})
            continue
        q1, med, q3 = valid.quantile([0.25, 0.50, 0.75]).values
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = int(((valid < lower) | (valid > upper)).sum())
        records.append({
            "column": col,
            "count": n_valid,
            "missing_pct": round(100.0 * s.isna().mean(), 2),
            "mean": round(float(valid.mean()), 4),
            "std": round(float(valid.std(ddof=1)) if n_valid > 1 else 0.0, 4),
            "min": round(float(valid.min()), 4),
            "q1": round(float(q1), 4),
            "median": round(float(med), 4),
            "q3": round(float(q3), 4),
            "max": round(float(valid.max()), 4),
            "skewness": round(float(valid.skew()), 4) if n_valid > 2 else 0.0,
            "zero_pct": round(100.0 * (valid == 0).mean(), 2),
            "neg_count": int((valid < 0).sum()),
            "iqr_outliers": outliers,
            "iqr_outlier_pct": round(100.0 * outliers / n_valid, 2),
        })
    return pd.DataFrame(records)


def summarize_categorical(
    df: pd.DataFrame,
    cat_cols: Optional[Sequence[str]] = None,
    top_n: int = 5,
) -> pd.DataFrame:
    """Summarize cardinality, missingness, mode, and top values for categorical columns."""
    if cat_cols is None:
        cat_cols = df.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()

    records = []
    for col in cat_cols:
        s = df[col]
        vc = s.dropna().astype(str).value_counts()
        top_vals = vc.head(top_n).to_dict()
        mode_val = vc.index[0] if len(vc) > 0 else None
        mode_pct = round(100.0 * vc.iloc[0] / max(len(s), 1), 2) if len(vc) > 0 else 0.0
        records.append({
            "column": col,
            "n_unique": int(s.nunique(dropna=True)),
            "missing_count": int(s.isna().sum()),
            "missing_pct": round(100.0 * s.isna().mean(), 2),
            "mode": mode_val,
            "mode_pct": mode_pct,
            "top_values": top_vals,
        })
    return pd.DataFrame(records)


def compute_quality_score(audit: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    """
    Compute an interpretable 0–100 Data Quality Score based on:
    - Completeness (35 pts): explicit + hidden missing rate
    - Uniqueness (20 pts): exact duplicate row ratio
    - Validity / Variance (20 pts): zero-variance & high-outlier penalty
    - Consistency (25 pts): mixed-type / whitespace / negative-activity checks
    """
    missing_pct = float(audit.get("overall_missing_pct", 0.0))
    hidden_pct = float(audit.get("overall_hidden_missing_pct", 0.0))
    dup_pct = float(audit.get("duplicate_row_pct", 0.0))
    zero_var_ratio = float(audit.get("zero_variance_count", 0)) / max(int(audit.get("n_cols", 1)), 1)
    high_skew_count = int(audit.get("high_skew_count", 0))
    n_num = max(int(audit.get("n_numeric_cols", 1)), 1)
    whitespace_cols = int(audit.get("leading_trailing_ws_cols", 0))
    n_cat = max(int(audit.get("n_categorical_cols", 1)), 1)

    completeness = max(0.0, 35.0 * (1.0 - min((missing_pct + 0.5 * hidden_pct) / 100.0, 1.0)))
    uniqueness = max(0.0, 20.0 * (1.0 - min(dup_pct / 20.0, 1.0)))
    validity = max(0.0, 20.0 * (1.0 - 0.6 * min(zero_var_ratio, 1.0) - 0.25 * min(high_skew_count / n_num, 1.0)))
    consistency = max(0.0, 25.0 * (1.0 - 0.5 * min(whitespace_cols / n_cat, 1.0)))

    total = round(min(100.0, completeness + uniqueness + validity + consistency), 2)
    breakdown = {
        "completeness_35": round(completeness, 2),
        "uniqueness_20": round(uniqueness, 2),
        "validity_20": round(validity, 2),
        "consistency_25": round(consistency, 2),
    }
    return total, breakdown


def analyze_mooc_specifics(
    df: pd.DataFrame,
    user_col: str = "userid_DI",
    course_col: str = "course_id_DI",
    activity_col: str = "nevents",
    grade_col: str = "grade",
) -> Dict[str, Any]:
    """
    Domain-specific EDA diagnostics for Canvas Network / MOOC datasets.
    Automatically skips checks if columns are absent.
    """
    out: Dict[str, Any] = {}
    if user_col in df.columns and course_col in df.columns:
        n_users = int(df[user_col].nunique(dropna=True))
        n_courses = int(df[course_col].nunique(dropna=True))
        n_pairs = int(df[[user_col, course_col]].dropna().drop_duplicates().shape[0])
        density = n_pairs / max(n_users * n_courses, 1)
        out["n_users"] = n_users
        out["n_courses"] = n_courses
        out["unique_user_course_pairs"] = n_pairs
        out["interaction_sparsity_pct"] = round(100.0 * (1.0 - density), 4)
        out["duplicate_user_course_pairs"] = int(len(df) - n_pairs)
        courses_per_user = df.groupby(user_col)[course_col].nunique()
        out["avg_courses_per_user"] = round(float(courses_per_user.mean()), 3)
        out["users_with_2plus_courses_pct"] = round(100.0 * float((courses_per_user >= 2).mean()), 2)

    if activity_col in df.columns:
        s = pd.to_numeric(df[activity_col], errors="coerce").dropna()
        out["zero_activity_pct"] = round(100.0 * float((s == 0).mean()), 2) if len(s) else None
        out["activity_p99"] = round(float(s.quantile(0.99)), 2) if len(s) else None

    if grade_col in df.columns:
        g = pd.to_numeric(df[grade_col], errors="coerce").dropna()
        if len(g):
            out["grade_mean"] = round(float(g.mean()), 4)
            out["grade_nonzero_pct"] = round(100.0 * float((g > 0).mean()), 2)
    return out


def generate_quality_audit(
    df: pd.DataFrame,
    user_col: str = "userid_DI",
    course_col: str = "course_id_DI",
    target_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a comprehensive, dataset-independent quality & EDA audit."""
    n_rows, n_cols = df.shape
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()

    missing_series = df.isna().sum()
    overall_missing_pct = round(100.0 * missing_series.sum() / max(n_rows * n_cols, 1), 2)
    dup_count = int(df.duplicated().sum())
    dup_pct = round(100.0 * dup_count / max(n_rows, 1), 2)

    zero_var_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    hidden_df = detect_hidden_missing(df)
    total_hidden = int(hidden_df["hidden_missing_count"].sum()) if not hidden_df.empty else 0
    overall_hidden_pct = round(100.0 * total_hidden / max(n_rows * max(len(cat_cols), 1), 1), 2)

    ws_cols = []
    for c in df.select_dtypes(include=["object", "string"]).columns:
        s = df[c].dropna().astype(str)
        if (s != s.str.strip()).any():
            ws_cols.append(c)

    num_summary = summarize_numeric_and_outliers(df, num_cols)
    cat_summary = summarize_categorical(df, cat_cols)

    high_skew_cols = []
    if not num_summary.empty and "skewness" in num_summary.columns:
        high_skew_cols = num_summary.loc[num_summary["skewness"].abs() > 1.5, "column"].tolist()

    corr_matrix = df[num_cols].corr(numeric_only=True) if len(num_cols) >= 2 else pd.DataFrame()
    strong_corrs = []
    if not corr_matrix.empty:
        cols = list(corr_matrix.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                r = corr_matrix.iloc[i, j]
                if pd.notna(r) and abs(r) >= 0.7:
                    strong_corrs.append({"col_a": cols[i], "col_b": cols[j], "pearson_r": round(float(r), 4)})

    audit: Dict[str, Any] = {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 ** 2), 3),
        "n_numeric_cols": len(num_cols),
        "n_categorical_cols": len(cat_cols),
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "overall_missing_pct": overall_missing_pct,
        "overall_hidden_missing_pct": overall_hidden_pct,
        "columns_with_missing": missing_series[missing_series > 0].sort_values(ascending=False).to_dict(),
        "duplicate_row_count": dup_count,
        "duplicate_row_pct": dup_pct,
        "zero_variance_cols": zero_var_cols,
        "zero_variance_count": len(zero_var_cols),
        "leading_trailing_ws_cols": len(ws_cols),
        "whitespace_col_names": ws_cols,
        "high_skew_cols": high_skew_cols,
        "high_skew_count": len(high_skew_cols),
        "strong_correlations": strong_corrs,
        "hidden_missing_table": hidden_df,
        "numeric_summary": num_summary,
        "categorical_summary": cat_summary,
        "mooc_diagnostics": analyze_mooc_specifics(df, user_col=user_col, course_col=course_col),
    }

    if target_col and target_col in df.columns:
        vc = df[target_col].value_counts(dropna=False, normalize=True).head(10)
        audit["target_distribution"] = {str(k): round(float(v) * 100, 2) for k, v in vc.items()}

    score, breakdown = compute_quality_score(audit)
    audit["quality_score"] = score
    audit["quality_breakdown"] = breakdown
    return audit


def plot_eda_figures(
    df: pd.DataFrame,
    output_dir: str = "eda_plots",
    max_num_plots: int = 6,
    max_cat_plots: int = 4,
) -> List[str]:
    """Generate and save core EDA PNG charts (missingness, distributions, correlation heatmap, categories)."""
    if not HAS_MPL:
        return []
    os.makedirs(output_dir, exist_ok=True)
    saved: List[str] = []

    # 1. Missingness chart
    miss_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    miss_pct = miss_pct[miss_pct > 0].head(15)
    if len(miss_pct) > 0:
        fig, ax = plt.subplots(figsize=(8, max(3.5, 0.35 * len(miss_pct))))
        miss_pct.sort_values().plot(kind="barh", color="#3A6B7E", ax=ax)
        ax.set_title("Missing Values by Column (%)")
        ax.set_xlabel("Missing %")
        plt.tight_layout()
        p = os.path.join(output_dir, "missing_values.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        saved.append(p)

    # 2. Numeric distributions (with log1p note for skewed columns)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if df[c].nunique() > 1][:max_num_plots]
    if num_cols:
        n_cols_grid = min(3, len(num_cols))
        n_rows_grid = int(np.ceil(len(num_cols) / n_cols_grid))
        fig, axes = plt.subplots(n_rows_grid, n_cols_grid, figsize=(4.5 * n_cols_grid, 3.2 * n_rows_grid))
        axes_arr = np.atleast_1d(axes).ravel()
        for ax, col in zip(axes_arr, num_cols):
            vals = df[col].dropna()
            ax.hist(vals, bins=30, color="#4C7A96", alpha=0.85, edgecolor="white")
            ax.set_title(f"{col} (skew={vals.skew():.2f})" if len(vals) > 2 else col, fontsize=10)
            ax.set_ylabel("Count")
        for ax in axes_arr[len(num_cols):]:
            ax.axis("off")
        plt.tight_layout()
        p = os.path.join(output_dir, "numeric_distributions.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        saved.append(p)

    # 3. Correlation heatmap
    if len(num_cols) >= 2:
        corr = df[num_cols].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(max(5.5, 0.7 * len(num_cols)), max(4.5, 0.6 * len(num_cols))))
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(corr.columns, fontsize=8)
        for i in range(len(corr.columns)):
            for j in range(len(corr.columns)):
                val = corr.iloc[i, j]
                if pd.notna(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if abs(val) > 0.6 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("Numeric Correlation Matrix (Pearson)")
        plt.tight_layout()
        p = os.path.join(output_dir, "correlation_heatmap.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        saved.append(p)

    # 4. Top categorical bar plots
    cat_cols = [
        c for c in df.select_dtypes(include=["object", "string", "category"]).columns
        if 1 < df[c].nunique(dropna=True) <= 25
    ][:max_cat_plots]
    if cat_cols:
        n_cols_grid = min(2, len(cat_cols))
        n_rows_grid = int(np.ceil(len(cat_cols) / n_cols_grid))
        fig, axes = plt.subplots(n_rows_grid, n_cols_grid, figsize=(5.5 * n_cols_grid, 3.4 * n_rows_grid))
        axes_arr = np.atleast_1d(axes).ravel()
        for ax, col in zip(axes_arr, cat_cols):
            vc = df[col].fillna("Missing").astype(str).value_counts().head(10).sort_values()
            vc.plot(kind="barh", color="#6C8E7F", ax=ax)
            ax.set_title(f"Top Categories: {col}", fontsize=10)
            ax.set_xlabel("Count")
        for ax in axes_arr[len(cat_cols):]:
            ax.axis("off")
        plt.tight_layout()
        p = os.path.join(output_dir, "categorical_top_values.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        saved.append(p)

    return saved


def export_html_report(
    df: pd.DataFrame,
    output_path: str = "EDA_Quality_Report.html",
    title: str = "EDA & Data Quality Audit Report",
    user_col: str = "userid_DI",
    course_col: str = "course_id_DI",
) -> str:
    """Export a clean, standalone HTML report containing KPI cards, audit score, and summary tables."""
    audit = generate_quality_audit(df, user_col=user_col, course_col=course_col)
    num_html = audit["numeric_summary"].to_html(index=False, classes="tbl", border=0) if not audit["numeric_summary"].empty else "<p>No numeric columns.</p>"
    cat_html = audit["categorical_summary"].drop(columns=["top_values"], errors="ignore").to_html(index=False, classes="tbl", border=0) if not audit["categorical_summary"].empty else "<p>No categorical columns.</p>"
    hid_html = audit["hidden_missing_table"].to_html(index=False, classes="tbl", border=0) if not audit["hidden_missing_table"].empty else "<p>No hidden missing tokens detected.</p>"

    mooc_items = "".join(f"<li><strong>{html.escape(str(k))}:</strong> {html.escape(str(v))}</li>" for k, v in audit["mooc_diagnostics"].items())
    mooc_section = f"<section><h2>MOOC / Interaction Diagnostics</h2><ul>{mooc_items}</ul></section>" if mooc_items else ""

    score = audit["quality_score"]
    score_color = "#2E7D32" if score >= 80 else ("#B26A00" if score >= 60 else "#B71C1C")
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; margin: 28px; color: #1f2933; background: #f8fafc; }}
  h1 {{ color: #102a43; margin-bottom: 4px; }}
  h2 {{ color: #243b53; border-bottom: 2px solid #d9e2ec; padding-bottom: 6px; margin-top: 26px; }}
  .cards {{ display: flex; flex-wrap: wrap; gap: 14px; margin: 18px 0; }}
  .card {{ background: #fff; border: 1px solid #d9e2ec; border-radius: 8px; padding: 14px 18px; min-width: 150px; }}
  .card .label {{ font-size: 12px; color: #627d98; text-transform: uppercase; }}
  .card .value {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .tbl {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 13px; }}
  .tbl th {{ background: #243b53; color: #fff; padding: 8px; text-align: left; }}
  .tbl td {{ padding: 7px 8px; border-bottom: 1px solid #e6edf3; }}
  .tbl tr:nth-child(even) td {{ background: #f4f7fa; }}
</style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="cards">
    <div class="card"><div class="label">Quality Score</div><div class="value" style="color:{score_color};">{score} / 100</div></div>
    <div class="card"><div class="label">Rows</div><div class="value">{audit['n_rows']:,}</div></div>
    <div class="card"><div class="label">Columns</div><div class="value">{audit['n_cols']}</div></div>
    <div class="card"><div class="label">Missing %</div><div class="value">{audit['overall_missing_pct']}%</div></div>
    <div class="card"><div class="label">Duplicates</div><div class="value">{audit['duplicate_row_count']:,}</div></div>
    <div class="card"><div class="label">Zero-Var Cols</div><div class="value">{audit['zero_variance_count']}</div></div>
  </div>
  {mooc_section}
  <section><h2>Numeric Summary &amp; Outliers (IQR)</h2>{num_html}</section>
  <section><h2>Categorical Summary</h2>{cat_html}</section>
  <section><h2>Hidden Missing Tokens</h2>{hid_html}</section>
</body>
</html>"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return output_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run dataset-independent EDA & Quality Audit.")
    parser.add_argument("--data", type=str, required=False, help="Path to CSV file (e.g., CNPC_cleaned.csv)")
    parser.add_argument("--out", type=str, default="EDA_Quality_Report.html", help="Output HTML report path")
    parser.add_argument("--plots", type=str, default="eda_plots", help="Output directory for PNG charts")
    args = parser.parse_args()

    if args.data:
        df_in = pd.read_csv(args.data)
        report_file = export_html_report(df_in, output_path=args.out)
        charts = plot_eda_figures(df_in, output_dir=args.plots)
        audit_res = generate_quality_audit(df_in)
        print(f"Quality Score: {audit_res['quality_score']}/100")
        print(f"Report saved to: {report_file}")
        print(f"Charts saved: {charts}")
    else:
        print("Usage: python 01_eda_module.py --data CNPC_cleaned.csv --out EDA_Quality_Report.html")
