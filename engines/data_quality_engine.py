"""
data_quality_engine.py
Modular, dataset-independent Data Understanding, Quality Auditing, Cleaning,
and Export engine designed for Member 1 (Data Engineer & Visualization).

Zero hardcoded column names — works on any CSV or Excel (.xlsx/.xls) dataset.
"""

from __future__ import annotations

import html
import io
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import KNNImputer, SimpleImputer

DEFAULT_HIDDEN_MISSING_TOKENS: List[str] = [
    "",
    " ",
    "-",
    "--",
    "?",
    "??",
    "n/a",
    "na",
    "null",
    "none",
    "nan",
    "missing",
    "unknown",
    "{}",
    "[]",
    "*",
    "not specified",
    "unspecified",
]


def get_excel_sheets(file_obj_or_path: Any) -> List[str]:
    """Return sheet names for an Excel file path or file-like buffer."""
    xls = pd.ExcelFile(file_obj_or_path)
    return list(xls.sheet_names)


def load_dataset(
    file_obj_or_path: Any,
    file_name: str,
    sheet_name: Optional[str] = None,
) -> pd.DataFrame:
    """Load CSV or Excel file dynamically with UTF-8/latin1 fallback for CSV."""
    lower = file_name.lower()
    if lower.endswith(".csv"):
        for enc in ("utf-8", "utf-8-sig", "latin1"):
            try:
                if hasattr(file_obj_or_path, "seek"):
                    file_obj_or_path.seek(0)
                return pd.read_csv(file_obj_or_path, low_memory=False, encoding=enc)
            except UnicodeDecodeError:
                continue
        if hasattr(file_obj_or_path, "seek"):
            file_obj_or_path.seek(0)
        return pd.read_csv(file_obj_or_path, low_memory=False, errors="replace")
    if lower.endswith((".xlsx", ".xls")):
        if hasattr(file_obj_or_path, "seek"):
            file_obj_or_path.seek(0)
        return pd.read_excel(file_obj_or_path, sheet_name=sheet_name or 0)
    raise ValueError(f"Unsupported file type: {file_name}. Please upload CSV or Excel.")


def infer_column_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Classify columns dynamically into semantic groups without hardcoding names."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()
    bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()

    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    all_null_cols = [c for c in df.columns if df[c].isna().all()]
    high_cardinality_ids = []
    n_rows = max(len(df), 1)
    for c in df.columns:
        cl = c.lower()
        uniq_ratio = df[c].nunique(dropna=True) / n_rows
        if (cl.endswith("id") or "id_" in cl or cl == "id") and uniq_ratio > 0.001:
            high_cardinality_ids.append(c)

    return {
        "numeric": numeric_cols,
        "categorical": cat_cols,
        "datetime": datetime_cols,
        "boolean": bool_cols,
        "constant": constant_cols,
        "all_null": all_null_cols,
        "id_like": high_cardinality_ids,
    }


def detect_hidden_missing(
    df: pd.DataFrame,
    tokens: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Scan object/string/category columns for disguised missing tokens."""
    token_set = {t.strip().lower() for t in (tokens or DEFAULT_HIDDEN_MISSING_TOKENS)}
    token_set.add("")
    records: List[Dict[str, Any]] = []
    for col in df.select_dtypes(include=["object", "category", "string"]).columns:
        s = df[col].dropna().astype(str).str.strip()
        lower_s = s.str.lower()
        mask = lower_s.isin(token_set)
        if mask.any():
            vc = s[mask].value_counts().to_dict()
            cnt = int(mask.sum())
            records.append(
                {
                    "column": col,
                    "hidden_missing_count": cnt,
                    "pct_of_rows": round(cnt / max(len(df), 1) * 100, 2),
                    "tokens_found": ", ".join([f"'{k}' ({v:,})" for k, v in vc.items()]),
                }
            )
    if not records:
        return pd.DataFrame(columns=["column", "hidden_missing_count", "pct_of_rows", "tokens_found"])
    return pd.DataFrame(records).sort_values("hidden_missing_count", ascending=False).reset_index(drop=True)


def detect_outliers_summary(df: pd.DataFrame, cols: Optional[List[str]] = None) -> pd.DataFrame:
    """Compare IQR (1.5x) and Z-score (|z| > 3) outliers plus skewness for numeric columns."""
    target_cols = cols if cols is not None else df.select_dtypes(include=[np.number]).columns.tolist()
    rows: List[Dict[str, Any]] = []
    for col in target_cols:
        s = df[col].dropna()
        if len(s) < 10 or s.nunique() <= 2:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_cnt = int(((s < lo) | (s > hi)).sum())
        std_val = float(s.std())
        if std_val > 0:
            z_scores = np.abs(stats.zscore(s))
            z_cnt = int((z_scores > 3).sum())
        else:
            z_cnt = 0
        rows.append(
            {
                "column": col,
                "non_null": int(len(s)),
                "iqr_lower": round(lo, 3),
                "iqr_upper": round(hi, 3),
                "iqr_outliers": iqr_cnt,
                "iqr_pct": round(iqr_cnt / len(s) * 100, 2),
                "zscore_outliers": z_cnt,
                "zscore_pct": round(z_cnt / len(s) * 100, 2),
                "skewness": round(float(s.skew()), 2),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "column", "non_null", "iqr_lower", "iqr_upper",
                "iqr_outliers", "iqr_pct", "zscore_outliers", "zscore_pct", "skewness"
            ]
        )
    return pd.DataFrame(rows).sort_values("iqr_outliers", ascending=False).reset_index(drop=True)


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Extended descriptive statistics including median, mode, std, min, max, skewness."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        return pd.DataFrame()
    records = []
    for c in num_cols:
        s = df[c].dropna()
        if s.empty:
            continue
        mode_vals = s.mode()
        records.append(
            {
                "column": c,
                "count": int(s.count()),
                "missing": int(df[c].isna().sum()),
                "mean": round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "mode": round(float(mode_vals.iloc[0]), 4) if len(mode_vals) else np.nan,
                "std": round(float(s.std()), 4),
                "min": round(float(s.min()), 4),
                "q25": round(float(s.quantile(0.25)), 4),
                "q75": round(float(s.quantile(0.75)), 4),
                "max": round(float(s.max()), 4),
                "skewness": round(float(s.skew()), 3) if len(s) >= 3 else np.nan,
            }
        )
    return pd.DataFrame(records)


def generate_quality_audit(
    df: pd.DataFrame,
    tokens: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Produce a comprehensive dataset-independent Data Quality Audit + 0-100 score."""
    n_rows, n_cols = df.shape
    total_cells = max(n_rows * n_cols, 1)
    null_cells = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())
    memory_mb = round(float(df.memory_usage(deep=True).sum()) / 1e6, 2)

    col_types = infer_column_types(df)
    hidden_df = detect_hidden_missing(df, tokens=tokens)
    hidden_cells = int(hidden_df["hidden_missing_count"].sum()) if not hidden_df.empty else 0
    outliers_df = detect_outliers_summary(df)

    # Per-column summary
    col_rows = []
    for col in df.columns:
        miss = int(df[col].isna().sum())
        miss_pct = round(miss / max(n_rows, 1) * 100, 2)
        uniq = int(df[col].nunique(dropna=True))
        hid_match = hidden_df.loc[hidden_df["column"] == col, "hidden_missing_count"]
        hid_cnt = int(hid_match.iloc[0]) if len(hid_match) else 0
        flags = []
        if miss_pct == 100:
            flags.append("100% Missing")
        elif miss_pct >= 50:
            flags.append("High Missing (>=50%)")
        if hid_cnt > 0:
            flags.append("Hidden Missing")
        if uniq <= 1:
            flags.append("Constant/Empty")
        col_rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "non_null": n_rows - miss,
                "missing_count": miss,
                "missing_pct": miss_pct,
                "hidden_missing": hid_cnt,
                "unique_values": uniq,
                "flags": ", ".join(flags) if flags else "OK",
            }
        )
    col_summary_df = pd.DataFrame(col_rows).sort_values(
        ["missing_pct", "hidden_missing"], ascending=False
    ).reset_index(drop=True)

    # Data Quality Score (weighted 0-100)
    completeness_score = max(0.0, 100.0 * (1.0 - (null_cells + hidden_cells) / total_cells))
    uniqueness_score = max(0.0, 100.0 * (1.0 - dup_rows / max(n_rows, 1)))
    consistency_penalty = (
        (len(col_types["constant"]) / max(n_cols, 1)) * 40.0
        + (len(hidden_df) / max(n_cols, 1)) * 35.0
    )
    consistency_score = max(0.0, min(100.0, 100.0 - consistency_penalty))
    overall_score = round(
        0.55 * completeness_score + 0.25 * uniqueness_score + 0.20 * consistency_score, 1
    )

    if overall_score >= 85:
        grade_label = "Excellent"
    elif overall_score >= 70:
        grade_label = "Good"
    elif overall_score >= 50:
        grade_label = "Needs Cleaning"
    else:
        grade_label = "Critical Issues"

    recommendations: List[str] = []
    if dup_rows > 0:
        recommendations.append(f"Remove {dup_rows:,} exact duplicate row(s) before EDA or modeling.")
    if hidden_cells > 0:
        recommendations.append(
            f"Replace {hidden_cells:,} disguised missing cell(s) across {len(hidden_df)} column(s) with NaN."
        )
    if col_types["constant"]:
        recommendations.append(
            f"Review and consider dropping {len(col_types['constant'])} constant/empty column(s): {', '.join(col_types['constant'][:8])}."
        )
    high_miss = col_summary_df[col_summary_df["missing_pct"] >= 50]["column"].tolist()
    if high_miss:
        recommendations.append(
            f"{len(high_miss)} column(s) have >=50% missing values — verify MNAR/MAR mechanism before imputing (avoid blind Mode/Mean fill!)."
        )
    skewed_cols = outliers_df[outliers_df["skewness"].abs() > 2]["column"].tolist() if not outliers_df.empty else []
    if skewed_cols:
        recommendations.append(
            f"Highly skewed column(s) detected ({', '.join(skewed_cols[:6])}): prefer Median over Mean and Spearman over Pearson correlation."
        )
    if not recommendations:
        recommendations.append("Dataset appears clean and structurally consistent for EDA and modeling.")

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "total_cells": total_cells,
        "null_cells": null_cells,
        "null_pct": round(null_cells / total_cells * 100, 2),
        "hidden_cells": hidden_cells,
        "hidden_pct": round(hidden_cells / total_cells * 100, 2),
        "duplicate_rows": dup_rows,
        "memory_mb": memory_mb,
        "completeness_score": round(completeness_score, 1),
        "uniqueness_score": round(uniqueness_score, 1),
        "consistency_score": round(consistency_score, 1),
        "overall_score": overall_score,
        "grade_label": grade_label,
        "column_types": col_types,
        "column_summary": col_summary_df,
        "hidden_missing_df": hidden_df,
        "outliers_df": outliers_df,
        "recommendations": recommendations,
    }


def build_html_quality_report(audit: Dict[str, Any], dataset_name: str = "Dataset") -> str:
    """Render a standalone styled HTML Data Quality Report (works for any dataset)."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    score = audit["overall_score"]
    score_color = "#2F855A" if score >= 80 else ("#D69E2E" if score >= 60 else "#C53030")

    def df_to_html_table(frame: pd.DataFrame) -> str:
        if frame.empty:
            return "<p class='empty'>None detected.</p>"
        return frame.to_html(index=False, classes="tbl", border=0, escape=True)

    rec_items = "".join(f"<li>{html.escape(r)}</li>" for r in audit["recommendations"])
    col_types = audit["column_types"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Automatic Data Quality Report — {html.escape(dataset_name)}</title>
<style>
  body {{ font-family: 'Segoe UI', Tahoma, Arial, sans-serif; background: #F7FAFC; color: #1A202C; margin: 0; padding: 28px; }}
  .container {{ max-width: 1180px; margin: 0 auto; background: #fff; border-radius: 12px; box-shadow: 0 6px 24px rgba(0,0,0,.07); padding: 32px; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; color: #1A365D; }}
  .sub {{ color: #4A5568; font-size: 13.5px; margin-bottom: 24px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 14px; margin-bottom: 28px; }}
  .kpi {{ background: #EDF2F7; border-radius: 10px; padding: 14px 16px; border-left: 4px solid #3182CE; }}
  .kpi.score {{ border-left-color: {score_color}; background: #F0FFF4; }}
  .kpi .lbl {{ font-size: 12px; color: #4A5568; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #1A202C; }}
  h2 {{ font-size: 18px; color: #2B6CB0; border-bottom: 2px solid #E2E8F0; padding-bottom: 6px; margin-top: 28px; }}
  .tbl {{ width: 100%; border-collapse: collapse; font-size: 12.8px; margin-top: 10px; }}
  .tbl th {{ background: #2B6CB0; color: #fff; padding: 9px 10px; text-align: left; }}
  .tbl td {{ border-bottom: 1px solid #E2E8F0; padding: 7px 10px; }}
  .tbl tr:nth-child(even) td {{ background: #F7FAFC; }}
  ul.recs li {{ margin-bottom: 7px; line-height: 1.5; }}
  .badges span {{ display: inline-block; background: #EBF8FF; color: #2B6CB0; padding: 4px 10px; border-radius: 999px; font-size: 12px; margin: 3px 4px 3px 0; }}
  .empty {{ color: #2F855A; font-weight: 600; }}
  footer {{ margin-top: 28px; font-size: 12px; color: #718096; text-align: right; }}
</style>
</head>
<body>
<div class="container">
  <h1>Automatic Data Quality Report</h1>
  <div class="sub">Dataset: <strong>{html.escape(dataset_name)}</strong> &nbsp;|&nbsp; Generated: {ts}</div>

  <div class="kpi-grid">
    <div class="kpi score"><div class="lbl">Quality Score</div><div class="val" style="color:{score_color}">{score} / 100 ({audit['grade_label']})</div></div>
    <div class="kpi"><div class="lbl">Rows</div><div class="val">{audit['n_rows']:,}</div></div>
    <div class="kpi"><div class="lbl">Columns</div><div class="val">{audit['n_cols']}</div></div>
    <div class="kpi"><div class="lbl">Missing Cells (NaN)</div><div class="val">{audit['null_pct']}%</div></div>
    <div class="kpi"><div class="lbl">Hidden Missing</div><div class="val">{audit['hidden_cells']:,}</div></div>
    <div class="kpi"><div class="lbl">Exact Duplicates</div><div class="val">{audit['duplicate_rows']:,}</div></div>
    <div class="kpi"><div class="lbl">RAM Usage</div><div class="val">{audit['memory_mb']} MB</div></div>
  </div>

  <div class="badges">
    <span>Completeness: {audit['completeness_score']}/100</span>
    <span>Uniqueness: {audit['uniqueness_score']}/100</span>
    <span>Consistency: {audit['consistency_score']}/100</span>
    <span>Numeric cols: {len(col_types['numeric'])}</span>
    <span>Categorical cols: {len(col_types['categorical'])}</span>
    <span>Constant/Empty cols: {len(col_types['constant'])}</span>
  </div>

  <h2>1. Actionable Recommendations</h2>
  <ul class="recs">{rec_items}</ul>

  <h2>2. Hidden / Disguised Missing Values</h2>
  {df_to_html_table(audit['hidden_missing_df'])}

  <h2>3. Per-Column Quality Profile</h2>
  {df_to_html_table(audit['column_summary'])}

  <h2>4. Outliers &amp; Skewness (IQR 1.5x vs. Z-Score |z|&gt;3)</h2>
  {df_to_html_table(audit['outliers_df'])}

  <footer>Generated dynamically by data_quality_engine.py (dataset-independent module).</footer>
</div>
</body>
</html>"""


# ---------------------------------------------------------
# Interactive Cleaning Transformations (with audit log msg)
# ---------------------------------------------------------
def apply_replace_hidden_missing(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    tokens: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, str]:
    out = df.copy()
    target_cols = columns if columns else out.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    token_set = {t.strip().lower() for t in (tokens or DEFAULT_HIDDEN_MISSING_TOKENS)}
    token_set.add("")
    replaced_total = 0
    for col in target_cols:
        if col not in out.columns:
            continue
        if str(out[col].dtype) == "category":
            out[col] = out[col].astype("object")
        s = out[col]
        mask = s.notna() & s.astype(str).str.strip().str.lower().isin(token_set)
        cnt = int(mask.sum())
        if cnt > 0:
            out.loc[mask, col] = np.nan
            replaced_total += cnt
    return out, f"Replaced {replaced_total:,} disguised missing cells with NaN across {len(target_cols)} column(s)."


def apply_drop_duplicates(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
    smart_keep_most_complete: bool = False,
) -> Tuple[pd.DataFrame, str]:
    before = len(df)
    if subset and smart_keep_most_complete:
        tmp = df.copy()
        tmp["_non_null_cnt"] = tmp.notna().sum(axis=1)
        out = (
            tmp.sort_values("_non_null_cnt", ascending=False)
               .drop_duplicates(subset=subset, keep="first")
               .drop(columns=["_non_null_cnt"])
               .sort_index()
               .copy()
        )
        msg = f"Smart deduplicated on {subset}: removed {before - len(out):,} row(s), keeping most complete records."
    else:
        out = df.drop_duplicates(subset=subset if subset else None, keep="first").copy()
        target = f"subset={subset}" if subset else "all columns"
        msg = f"Removed {before - len(out):,} duplicate row(s) based on {target}."
    return out, msg


def apply_drop_columns(df: pd.DataFrame, columns: List[str]) -> Tuple[pd.DataFrame, str]:
    existing = [c for c in columns if c in df.columns]
    out = df.drop(columns=existing).copy()
    return out, f"Dropped {len(existing)} column(s): {', '.join(existing)}."


def apply_standardize_text(
    df: pd.DataFrame,
    columns: List[str],
    strip_ws: bool = True,
    case: str = "none",  # 'none', 'lower', 'upper', 'title'
) -> Tuple[pd.DataFrame, str]:
    out = df.copy()
    for c in columns:
        if c not in out.columns:
            continue
        s = out[c].astype("string")
        if strip_ws:
            s = s.str.strip().str.replace(r"\s+", " ", regex=True)
        if case == "lower":
            s = s.str.lower()
        elif case == "upper":
            s = s.str.upper()
        elif case == "title":
            s = s.str.title()
        out[c] = s.astype("object").where(out[c].notna(), np.nan)
    return out, f"Standardized text (strip={strip_ws}, case={case}) on: {', '.join(columns)}."


def apply_impute_column(
    df: pd.DataFrame,
    column: str,
    strategy: str,
    constant_value: Any = None,
    knn_neighbors: int = 5,
    add_indicator: bool = False,
) -> Tuple[pd.DataFrame, str]:
    """Impute a single column using Pandas, SimpleImputer, or KNNImputer."""
    out = df.copy()
    before_na = int(out[column].isna().sum())
    if before_na == 0:
        return out, f"Column '{column}' has no missing values to impute."

    if add_indicator:
        out[f"{column}_was_missing"] = out[column].isna().astype("int8")

    if strategy == "mean":
        imp = SimpleImputer(strategy="mean")
        out[[column]] = imp.fit_transform(out[[column]])
    elif strategy == "median":
        imp = SimpleImputer(strategy="median")
        out[[column]] = imp.fit_transform(out[[column]])
    elif strategy == "mode":
        imp = SimpleImputer(strategy="most_frequent")
        out[[column]] = imp.fit_transform(out[[column]])
    elif strategy == "constant":
        val = constant_value if constant_value is not None else "Unknown"
        if pd.api.types.is_numeric_dtype(out[column]):
            val = float(val)
        out[column] = out[column].fillna(val)
    elif strategy == "knn":
        num_cols = out.select_dtypes(include=[np.number]).columns.tolist()
        if column not in num_cols:
            raise ValueError("KNNImputer requires a numeric target column.")
        if len(out) > 25000:
            raise ValueError(
                "Dataset exceeds 25,000 rows — KNNImputer O(N^2) is too slow interactively. "
                "Use Median/Mean/Constant or sample first."
            )
        use_cols = [c for c in num_cols if out[c].notna().any()][:10]
        if column not in use_cols:
            use_cols.append(column)
        imp = KNNImputer(n_neighbors=knn_neighbors)
        imputed = imp.fit_transform(out[use_cols])
        col_idx = use_cols.index(column)
        out[column] = imputed[:, col_idx]
    elif strategy == "drop_rows":
        out = out.dropna(subset=[column]).copy()
        return out, f"Dropped {before_na:,} row(s) where '{column}' was NaN."
    else:
        raise ValueError(f"Unknown imputation strategy: {strategy}")

    return out, f"Imputed {before_na:,} missing value(s) in '{column}' using '{strategy}' (indicator={add_indicator})."


def apply_handle_outliers(
    df: pd.DataFrame,
    column: str,
    method: str = "clip_iqr",  # 'clip_iqr', 'drop_iqr', 'log1p_new_col'
) -> Tuple[pd.DataFrame, str]:
    out = df.copy()
    s = out[column].dropna()
    q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((s < lo) | (s > hi)).sum())

    if method == "clip_iqr":
        out[column] = out[column].clip(lower=lo, upper=hi)
        return out, f"Clipped {n_out:,} IQR outlier(s) in '{column}' to [{lo:.2f}, {hi:.2f}]."
    if method == "drop_iqr":
        keep = out[column].isna() | ((out[column] >= lo) & (out[column] <= hi))
        out = out[keep].copy()
        return out, f"Dropped {n_out:,} IQR outlier row(s) in '{column}' outside [{lo:.2f}, {hi:.2f}]."
    if method == "log1p_new_col":
        if (s < 0).any():
            raise ValueError(f"Column '{column}' contains negative values; log1p requires >= 0.")
        new_col = f"{column}_log1p"
        out[new_col] = np.log1p(out[column])
        return out, f"Created log-transformed column '{new_col}' (preserved raw outliers in '{column}')."
    raise ValueError(f"Unknown outlier method: {method}")


def apply_convert_dtype(df: pd.DataFrame, column: str, target_type: str) -> Tuple[pd.DataFrame, str]:
    out = df.copy()
    if target_type == "numeric":
        out[column] = pd.to_numeric(out[column], errors="coerce")
    elif target_type == "datetime":
        out[column] = pd.to_datetime(out[column], errors="coerce")
    elif target_type == "category":
        out[column] = out[column].astype("category")
    elif target_type == "string":
        out[column] = out[column].astype("object").where(out[column].notna(), np.nan)
    elif target_type == "int_nullable":
        out[column] = pd.to_numeric(out[column], errors="coerce").round().astype("Int64")
    else:
        raise ValueError(f"Unsupported dtype conversion: {target_type}")
    return out, f"Converted '{column}' to '{target_type}'."


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def df_to_excel_bytes(df: pd.DataFrame, max_rows: int = 200000) -> bytes:
    """Export dataframe to .xlsx bytes (guards memory for huge datasets)."""
    buf = io.BytesIO()
    export_df = df.head(max_rows)
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        export_df.to_excel(writer, index=False, sheet_name="Cleaned_Data")
    return buf.getvalue()
