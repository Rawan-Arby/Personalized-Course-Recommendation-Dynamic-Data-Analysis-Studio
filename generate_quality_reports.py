"""Generate CNPC_Data_Quality_Report.html and CNPC_Data_Quality_Report_Cleaned.html.

Run from your project root after Member 1 finishes cleaning:
    python generate_quality_reports.py --raw data/<raw>.csv --cleaned data/<cleaned>.csv
"""

from __future__ import annotations

import argparse
import html
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from engines import data_quality_engine as dqe
except Exception:
    dqe = None

HIDDEN_MISSING_TOKENS = ["?", "N/A", "NA", "n/a", "null", "NULL", "None", "-", "--", ""]
LEAKAGE_HINTS = {
    "grade",
    "completed_%",
    "completed_pct",
    "final_grade",
    "final_score",
    "certified",
    "certificate",
}


def find_csv_candidates(data_dir: Path) -> tuple[Path | None, Path | None]:
    if not data_dir.exists():
        return None, None
    csvs = sorted(data_dir.glob("*.csv"))
    if not csvs:
        return None, None
    cleaned = [p for p in csvs if "clean" in p.name.lower()]
    raw = [p for p in csvs if "clean" not in p.name.lower()]
    raw_path = raw[0] if raw else csvs[0]
    cleaned_path = cleaned[0] if cleaned else None
    return raw_path, cleaned_path


def detect_hidden_missing(df: pd.DataFrame) -> pd.DataFrame:
    if dqe is not None and hasattr(dqe, "detect_hidden_missing"):
        try:
            res = dqe.detect_hidden_missing(df)
            if isinstance(res, pd.DataFrame) and not res.empty:
                return res
        except Exception:
            pass

    token_set = set(HIDDEN_MISSING_TOKENS)
    rows = []
    for col in df.select_dtypes(include=["object", "string", "category"]).columns:
        s = df[col].dropna().astype(str).str.strip()
        cnt = int(s.isin(token_set).sum())
        if cnt > 0:
            rows.append(
                {
                    "column": col,
                    "hidden_missing_count": cnt,
                    "pct_of_rows": round(100.0 * cnt / max(len(df), 1), 2),
                }
            )
    return pd.DataFrame(rows)


def build_html_report(
    df: pd.DataFrame,
    title: str,
    source_name: str,
    baseline_stats: dict | None = None,
) -> str:
    if dqe is not None and hasattr(dqe, "generate_quality_audit") and hasattr(dqe, "build_html_quality_report"):
        try:
            audit = dqe.generate_quality_audit(df)
            report = dqe.build_html_quality_report(audit)
            if isinstance(report, str) and "<html" in report.lower():
                return report
        except Exception:
            pass

    n_rows, n_cols = df.shape
    total_cells = max(n_rows * n_cols, 1)
    missing_cells = int(df.isna().sum().sum())
    missing_pct = 100.0 * missing_cells / total_cells
    dup_rows = int(df.duplicated().sum())
    mem_mb = float(df.memory_usage(deep=True).sum() / (1024 ** 2))
    hidden_df = detect_hidden_missing(df)

    comparison_html = ""
    if baseline_stats:
        dm = missing_cells - baseline_stats["missing_cells"]
        dd = dup_rows - baseline_stats["dup_rows"]
        dr = n_rows - baseline_stats["n_rows"]
        comparison_html = f"""
        <section class="card compare">
          <h2>Before vs. After Cleaning Delta</h2>
          <p>
            Rows: <strong>{dr:+,}</strong> &nbsp;|&nbsp;
            Missing cells: <strong>{dm:+,}</strong> &nbsp;|&nbsp;
            Duplicate rows: <strong>{dd:+,}</strong>
          </p>
        </section>
        """

    col_rows = []
    for col in df.columns:
        s = df[col]
        miss = int(s.isna().sum())
        miss_p = 100.0 * miss / max(n_rows, 1)
        nunique = int(s.nunique(dropna=True))
        flags = []
        if miss_p >= 50:
            flags.append("High Missing")
        if nunique <= 1:
            flags.append("Constant")
        if col.lower() in LEAKAGE_HINTS or "completed_%" in col.lower():
            flags.append("Leakage Risk")
        flag_str = ", ".join(flags) if flags else "OK"
        sample_vals = ", ".join(html.escape(str(v)) for v in s.dropna().head(3).tolist())
        col_rows.append(
            f"<tr><td>{html.escape(str(col))}</td><td>{html.escape(str(s.dtype))}</td>"
            f"<td>{miss:,}</td><td>{miss_p:.2f}%</td><td>{nunique:,}</td>"
            f"<td>{html.escape(flag_str)}</td><td>{sample_vals}</td></tr>"
        )

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_rows = []
    for col in num_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        q1, med, q3 = s.quantile(0.25), s.median(), s.quantile(0.75)
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        num_rows.append(
            f"<tr><td>{html.escape(str(col))}</td><td>{s.min():.3f}</td><td>{q1:.3f}</td>"
            f"<td>{med:.3f}</td><td>{s.mean():.3f}</td><td>{q3:.3f}</td>"
            f"<td>{s.max():.3f}</td><td>{s.std():.3f}</td><td>{s.skew():.3f}</td>"
            f"<td>{outliers:,}</td></tr>"
        )

    hidden_section = (
        hidden_df.to_html(index=False, classes="tbl")
        if not hidden_df.empty
        else "<p>No hidden missing tokens detected in object/string/categorical columns.</p>"
    )
    num_section = (
        f"""<table class="tbl">
          <thead><tr><th>Column</th><th>Min</th><th>Q1</th><th>Median</th><th>Mean</th>
          <th>Q3</th><th>Max</th><th>Std</th><th>Skew</th><th>IQR Outliers</th></tr></thead>
          <tbody>{''.join(num_rows)}</tbody></table>"""
        if num_rows
        else "<p>No numeric columns found.</p>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
         margin: 28px; color: #1f2937; background: #f8fafc; }}
  h1 {{ margin-bottom: 4px; color: #0f172a; }}
  h2 {{ margin-top: 24px; color: #1e293b; border-bottom: 1px solid #cbd5e1; padding-bottom: 6px; }}
  .subtitle {{ color: #475569; margin-bottom: 20px; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; }}
  .kpi .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #0f172a; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 18px; }}
  .compare {{ border-left: 4px solid #0ea5e9; background: #f0f9ff; }}
  .tbl {{ border-collapse: collapse; width: 100%; font-size: 12.5px; background: #fff; }}
  .tbl th, .tbl td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }}
  .tbl th {{ background: #e2e8f0; font-weight: 600; }}
  .tbl tr:nth-child(even) {{ background: #f8fafc; }}
</style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="subtitle">
    Source file: <strong>{html.escape(source_name)}</strong> &nbsp;|&nbsp;
    Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
  </div>
  <div class="grid">
    <div class="kpi"><div class="label">Rows</div><div class="val">{n_rows:,}</div></div>
    <div class="kpi"><div class="label">Columns</div><div class="val">{n_cols:,}</div></div>
    <div class="kpi"><div class="label">Missing Cells</div><div class="val">{missing_cells:,} ({missing_pct:.2f}%)</div></div>
    <div class="kpi"><div class="label">Duplicate Rows</div><div class="val">{dup_rows:,}</div></div>
    <div class="kpi"><div class="label">Memory Usage</div><div class="val">{mem_mb:.2f} MB</div></div>
  </div>
  {comparison_html}
  <section class="card">
    <h2>Column Profile &amp; Risk Flags</h2>
    <table class="tbl">
      <thead><tr><th>Column</th><th>Dtype</th><th>Missing</th><th>Missing %</th>
      <th>Unique</th><th>Flags</th><th>Sample Values</th></tr></thead>
      <tbody>{''.join(col_rows)}</tbody>
    </table>
  </section>
  <section class="card">
    <h2>Hidden Missing Tokens Scan</h2>
    {hidden_section}
  </section>
  <section class="card">
    <h2>Numeric Statistics &amp; IQR Outliers</h2>
    {num_section}
  </section>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CNPC HTML data quality reports.")
    parser.add_argument("--raw", type=Path, default=None, help="Path to raw CSV dataset")
    parser.add_argument("--cleaned", type=Path, default=None, help="Path to cleaned CSV dataset")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"), help="Output directory")
    args = parser.parse_args()

    raw_auto, cleaned_auto = find_csv_candidates(Path("data"))
    raw_path = args.raw or raw_auto
    cleaned_path = args.cleaned or cleaned_auto

    if raw_path is None or not raw_path.exists():
        print("Error: raw CSV not found. Pass --raw data/<your_file>.csv", file=sys.stderr)
        sys.exit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(raw_path, low_memory=False)
    raw_html = build_html_report(raw_df, "CNPC Data Quality Report (Raw)", raw_path.name)
    raw_out = args.out_dir / "CNPC_Data_Quality_Report.html"
    raw_out.write_text(raw_html, encoding="utf-8")
    print(f"Wrote {raw_out}")

    baseline = {
        "n_rows": len(raw_df),
        "missing_cells": int(raw_df.isna().sum().sum()),
        "dup_rows": int(raw_df.duplicated().sum()),
    }

    if cleaned_path is not None and cleaned_path.exists():
        clean_df = pd.read_csv(cleaned_path, low_memory=False)
        clean_html = build_html_report(
            clean_df,
            "CNPC Data Quality Report (Cleaned)",
            cleaned_path.name,
            baseline_stats=baseline,
        )
        clean_out = args.out_dir / "CNPC_Data_Quality_Report_Cleaned.html"
        clean_out.write_text(clean_html, encoding="utf-8")
        print(f"Wrote {clean_out}")
    else:
        print(
            "Skipped cleaned report: no cleaned CSV found. Pass --cleaned data/<cleaned>.csv when ready."
        )


if __name__ == "__main__":
    main()
