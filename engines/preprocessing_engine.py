"""
02_preprocessing_engine.py
==========================
Leak-Free Data Cleaning, Feature Engineering, Encoding & Scaling Pipeline.
Designed for Canvas Network (CNPC_cleaned.csv) and general tabular datasets.

Key capabilities:
- clean_raw_dataframe(): trims whitespace, normalizes hidden missing tokens, deduplicates, drops zero-variance cols
- apply_impute_column(): explicit column imputation (median, mean, mode, constant)
- engineer_mooc_features(): creates log1p_nevents, log1p_ndays_act, events_per_active_day,
  engagement_score, is_active, user_enrollment_count, course_enrollment_count (leak-free option)
- compare_scalers(): evaluates StandardScaler vs MinMaxScaler vs RobustScaler statistics
- fit_transform_preprocessing(): strictly leak-free train/test split FIRST, then fits
  imputers, encoders (One-Hot / Ordinal / Frequency), and scalers ONLY on train!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)


HIDDEN_MISSING_TOKENS = {
    "", " ", "na", "n/a", "nan", "null", "none", "nil", "missing",
    "unknown", "unk", "?", "-", "--", "---", "not available", "undefined"
}

LEARNER_TYPE_CANONICAL_MAP = {
    "passive": "Passive",
    "observer": "Passive",
    "auditor": "Passive",
    "active": "Active",
    "participant": "Active",
    "engaged": "Active",
    "drop-in": "Drop-in",
    "dropin": "Drop-in",
    "browser": "Drop-in",
    "completer": "Completer",
    "certified": "Completer",
    "graduate": "Completer",
}


def apply_impute_column(
    series: pd.Series,
    strategy: Literal["median", "mean", "mode", "constant"] = "median",
    fill_value: Any = None,
) -> Tuple[pd.Series, Any]:
    """Impute a single Series and return (imputed_series, value_used)."""
    if strategy == "constant":
        val = "Not Provided" if fill_value is None else fill_value
    elif strategy == "mean":
        val = float(pd.to_numeric(series, errors="coerce").mean())
    elif strategy == "median":
        val = float(pd.to_numeric(series, errors="coerce").median())
    elif strategy == "mode":
        modes = series.dropna().mode()
        val = modes.iloc[0] if len(modes) > 0 else ("Not Provided" if fill_value is None else fill_value)
    else:
        raise ValueError(f"Unsupported strategy: {strategy}")
    return series.fillna(val), val


def clean_raw_dataframe(
    df: pd.DataFrame,
    drop_zero_variance: bool = True,
    deduplicate: bool = True,
    subset_dedup_cols: Optional[Sequence[str]] = None,
    standardize_learner_type: bool = True,
    replace_hidden_with_nan: bool = True,
    log_transform_cols: Optional[Sequence[str]] = ("nevents", "ndays_act"),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Deterministic cleaning before splitting (only row/string-level operations —
    no global target/distribution leakage!).
    """
    out = df.copy()
    log: Dict[str, Any] = {"rows_before": len(out), "cols_before": out.shape[1]}

    # 1. Strip whitespace & normalize hidden missing values in text columns
    obj_cols = out.select_dtypes(include=["object", "string"]).columns.tolist()
    hidden_replaced = 0
    for col in obj_cols:
        s = out[col].astype("string").str.strip()
        if replace_hidden_with_nan:
            mask = s.str.lower().isin(HIDDEN_MISSING_TOKENS)
            hidden_replaced += int(mask.sum())
            s = s.mask(mask, pd.NA)
        out[col] = s.astype(object).where(s.notna(), np.nan)
    log["hidden_missing_replaced"] = hidden_replaced

    # 2. Harmonize learner_type if present (4 canonical classes)
    if standardize_learner_type and "learner_type" in out.columns:
        def _map_lt(val: Any) -> Any:
            if pd.isna(val):
                return "Not Provided"
            key = str(val).strip().lower()
            for token, canon in LEARNER_TYPE_CANONICAL_MAP.items():
                if token in key:
                    return canon
            return str(val).strip().title()
        out["learner_type"] = out["learner_type"].map(_map_lt)

    # 3. Drop exact duplicates (or key-based duplicates keeping highest nevents if present)
    if deduplicate:
        if subset_dedup_cols and all(c in out.columns for c in subset_dedup_cols):
            if "nevents" in out.columns:
                out = out.sort_values("nevents", ascending=False, na_position="last")
            out = out.drop_duplicates(subset=list(subset_dedup_cols), keep="first")
        else:
            out = out.drop_duplicates(keep="first")
    log["duplicates_removed"] = log["rows_before"] - len(out)

    # 4. Drop zero-variance columns
    dropped_zv: List[str] = []
    if drop_zero_variance:
        dropped_zv = [c for c in out.columns if out[c].nunique(dropna=False) <= 1]
        if dropped_zv:
            out = out.drop(columns=dropped_zv)
    log["dropped_zero_variance_cols"] = dropped_zv

    # 5. Row-wise safe log1p transforms (deterministic, leak-free)
    created_logs: List[str] = []
    if log_transform_cols:
        for col in log_transform_cols:
            if col in out.columns:
                vals = pd.to_numeric(out[col], errors="coerce").clip(lower=0)
                new_col = f"log1p_{col}"
                out[new_col] = np.log1p(vals)
                created_logs.append(new_col)
    log["log_transformed_cols"] = created_logs
    log["rows_after"] = len(out)
    log["cols_after"] = out.shape[1]
    return out.reset_index(drop=True), log


def engineer_row_features(
    df: pd.DataFrame,
    nevents_col: str = "nevents",
    ndays_col: str = "ndays_act",
    viewed_col: str = "viewed",
    explored_col: str = "explored",
    certified_col: str = "certified",
    grade_col: str = "grade",
) -> pd.DataFrame:
    """
    Create deterministic row-level engineered features (safe before train/test split).
    Works gracefully even if only a subset of MOOC columns exist.
    """
    out = df.copy()

    if nevents_col in out.columns:
        ne = pd.to_numeric(out[nevents_col], errors="coerce").fillna(0).clip(lower=0)
        if f"log1p_{nevents_col}" not in out.columns:
            out[f"log1p_{nevents_col}"] = np.log1p(ne)
        out["is_active"] = (ne > 0).astype(int)

    if ndays_col in out.columns:
        nd = pd.to_numeric(out[ndays_col], errors="coerce").fillna(0).clip(lower=0)
        if f"log1p_{ndays_col}" not in out.columns:
            out[f"log1p_{ndays_col}"] = np.log1p(nd)

    if nevents_col in out.columns and ndays_col in out.columns:
        ne = pd.to_numeric(out[nevents_col], errors="coerce").fillna(0).clip(lower=0)
        nd = pd.to_numeric(out[ndays_col], errors="coerce").fillna(0).clip(lower=0)
        out["events_per_active_day"] = np.where(nd > 0, ne / np.maximum(nd, 1.0), 0.0)
        out["log1p_events_per_day"] = np.log1p(out["events_per_active_day"])

    # Engagement depth score across binary funnel indicators
    funnel_cols = [c for c in (viewed_col, explored_col, certified_col) if c in out.columns]
    if funnel_cols:
        funnel_sum = sum(pd.to_numeric(out[c], errors="coerce").fillna(0).clip(0, 1) for c in funnel_cols)
        out["engagement_stage_score"] = funnel_sum / float(len(funnel_cols))

    # Grade tier binning (categorical, domain-aligned)
    if grade_col in out.columns:
        g = pd.to_numeric(out[grade_col], errors="coerce")
        out["grade_bucket"] = pd.cut(
            g,
            bins=[-0.01, 0.0, 0.5, 0.75, 1.01],
            labels=["Zero", "Low", "Medium", "High"],
        ).astype(object).where(g.notna(), "Missing")

    return out


def add_train_only_group_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    user_col: str = "userid_DI",
    course_col: str = "course_id_DI",
    activity_col: str = "nevents",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Add aggregation features strictly fit on train_df and mapped to test_df
    (prevents target/count data leakage!).
    """
    tr = train_df.copy()
    te = test_df.copy()

    if user_col in tr.columns:
        user_cnt = tr.groupby(user_col).size()
        tr["train_user_course_count"] = tr[user_col].map(user_cnt).fillna(0).astype(float)
        te["train_user_course_count"] = te[user_col].map(user_cnt).fillna(0).astype(float)

    if course_col in tr.columns:
        course_cnt = tr.groupby(course_col).size()
        tr["train_course_popularity"] = tr[course_col].map(course_cnt).fillna(0).astype(float)
        te["train_course_popularity"] = te[course_col].map(course_cnt).fillna(0).astype(float)

        if activity_col in tr.columns:
            c_med = pd.to_numeric(tr[activity_col], errors="coerce").groupby(tr[course_col]).median()
            global_med = float(pd.to_numeric(tr[activity_col], errors="coerce").median())
            tr["train_course_median_nevents"] = tr[course_col].map(c_med).fillna(global_med)
            te["train_course_median_nevents"] = te[course_col].map(c_med).fillna(global_med)

    return tr, te


def _make_scaler(name: Literal["standard", "minmax", "robust", "none"]):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    if name == "robust":
        return RobustScaler()
    if name == "none":
        return "passthrough"
    raise ValueError(f"Unknown scaler: {name}")


def compare_scalers(df: pd.DataFrame, numeric_cols: Sequence[str]) -> pd.DataFrame:
    """Compare Standard, MinMax, and Robust scaling outputs on numeric columns."""
    valid_cols = [c for c in numeric_cols if c in df.columns]
    X = df[valid_cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    rows = []
    for name in ("standard", "minmax", "robust"):
        scaler = _make_scaler(name)
        arr = scaler.fit_transform(X)
        rows.append({
            "scaler": name,
            "mean_avg": round(float(np.mean(arr)), 4),
            "std_avg": round(float(np.std(arr)), 4),
            "min_global": round(float(np.min(arr)), 4),
            "max_global": round(float(np.max(arr)), 4),
            "p99_abs": round(float(np.percentile(np.abs(arr), 99)), 4),
        })
    return pd.DataFrame(rows)


@dataclass
class PreprocessingArtifacts:
    """Bundle returned by fit_transform_preprocessing."""
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: Optional[np.ndarray]
    y_test: Optional[np.ndarray]
    feature_names: List[str]
    preprocessor: ColumnTransformer
    numeric_cols: List[str]
    categorical_cols: List[str]
    scaler_name: str
    encoder_name: str
    train_index: pd.Index
    test_index: pd.Index
    frequency_maps: Dict[str, Dict[Any, float]] = field(default_factory=dict)


def fit_transform_preprocessing(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    drop_cols: Optional[Sequence[str]] = None,
    numeric_cols: Optional[Sequence[str]] = None,
    categorical_cols: Optional[Sequence[str]] = None,
    scaler: Literal["standard", "minmax", "robust", "none"] = "robust",
    encoder: Literal["onehot", "ordinal", "frequency"] = "onehot",
    num_impute_strategy: Literal["median", "mean", "most_frequent"] = "median",
    cat_impute_value: str = "Not Provided",
    max_onehot_categories: int = 25,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
    add_group_features: bool = True,
    user_col: str = "userid_DI",
    course_col: str = "course_id_DI",
) -> PreprocessingArtifacts:
    """
    Strictly leak-free preprocessing pipeline:
      1) Split train/test FIRST (with optional stratification).
      2) Fit train-only group aggregation features (user/course counts).
      3) Fit imputers, encoders, and scalers ONLY on train_df.
      4) Transform both train_df and test_df.
    """
    work_df = df.copy()
    y = None
    if target_col and target_col in work_df.columns:
        y = work_df[target_col]
        work_df = work_df.drop(columns=[target_col])

    strat_arg = y if (stratify and y is not None and y.nunique(dropna=True) > 1) else None
    if y is not None:
        tr_df, te_df, y_tr, y_te = train_test_split(
            work_df, y, test_size=test_size, random_state=random_state, stratify=strat_arg
        )
        y_train_arr = y_tr.to_numpy()
        y_test_arr = y_te.to_numpy()
    else:
        tr_df, te_df = train_test_split(work_df, test_size=test_size, random_state=random_state)
        y_train_arr, y_test_arr = None, None

    if add_group_features and (user_col in tr_df.columns or course_col in tr_df.columns):
        tr_df, te_df = add_train_only_group_features(tr_df, te_df, user_col=user_col, course_col=course_col)

    drop_set = set(drop_cols or [])
    # Never feed raw ID columns directly to OneHotEncoder/scaler by default
    for id_col in (user_col,):
        if id_col in tr_df.columns and (categorical_cols is None or id_col not in categorical_cols):
            drop_set.add(id_col)

    candidate_cols = [c for c in tr_df.columns if c not in drop_set]
    if numeric_cols is None:
        num_cols = tr_df[candidate_cols].select_dtypes(include=[np.number]).columns.tolist()
    else:
        num_cols = [c for c in numeric_cols if c in tr_df.columns]

    if categorical_cols is None:
        cat_cols = [c for c in candidate_cols if c not in num_cols]
    else:
        cat_cols = [c for c in categorical_cols if c in tr_df.columns]

    # Frequency encoding handled explicitly (fit ONLY on train)
    freq_maps: Dict[str, Dict[Any, float]] = {}
    if encoder == "frequency" and cat_cols:
        for col in cat_cols:
            s_tr = tr_df[col].fillna(cat_impute_value).astype(str)
            s_te = te_df[col].fillna(cat_impute_value).astype(str)
            fmap = s_tr.value_counts(normalize=True).to_dict()
            freq_maps[col] = fmap
            tr_df[col] = s_tr.map(fmap).astype(float)
            te_df[col] = s_te.map(fmap).fillna(0.0).astype(float)
        num_cols = num_cols + cat_cols
        cat_cols = []

    transformers = []
    if num_cols:
        num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy=num_impute_strategy))]
        if scaler != "none":
            num_steps.append(("scaler", _make_scaler(scaler)))
        transformers.append(("num", Pipeline(num_steps), num_cols))

    if cat_cols:
        if encoder == "onehot":
            enc = OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                max_categories=max_onehot_categories,
                sparse_output=False,
            )
        elif encoder == "ordinal":
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        else:
            raise ValueError(f"Unsupported encoder: {encoder}")
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=cat_impute_value)),
            ("encoder", enc),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    X_train = ct.fit_transform(tr_df)
    X_test = ct.transform(te_df)

    # Extract readable feature names
    try:
        feat_names = list(ct.get_feature_names_out())
    except Exception:
        feat_names = [f"f_{i}" for i in range(X_train.shape[1])]

    return PreprocessingArtifacts(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train_arr,
        y_test=y_test_arr,
        feature_names=feat_names,
        preprocessor=ct,
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        scaler_name=scaler,
        encoder_name=encoder,
        train_index=tr_df.index,
        test_index=te_df.index,
        frequency_maps=freq_maps,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run leak-free cleaning & preprocessing pipeline.")
    parser.add_argument("--data", type=str, required=False, help="Input CSV path")
    parser.add_argument("--scaler", type=str, default="robust", choices=["standard", "minmax", "robust", "none"])
    parser.add_argument("--encoder", type=str, default="onehot", choices=["onehot", "ordinal", "frequency"])
    parser.add_argument("--target", type=str, default=None, help="Optional target column name")
    parser.add_argument("--save_cleaned", type=str, default=None, help="Optional path to save cleaned CSV")
    args = parser.parse_args()

    if args.data:
        raw = pd.read_csv(args.data)
        cleaned, clean_log = clean_raw_dataframe(raw)
        cleaned = engineer_row_features(cleaned)
        if args.save_cleaned:
            cleaned.to_csv(args.save_cleaned, index=False)
        arts = fit_transform_preprocessing(
            cleaned, target_col=args.target, scaler=args.scaler, encoder=args.encoder
        )
        print("Clean log:", clean_log)
        print(f"X_train: {arts.X_train.shape}, X_test: {arts.X_test.shape}, n_features={len(arts.feature_names)}")
    else:
        print("Usage: python 02_preprocessing_engine.py --data CNPC_cleaned.csv --scaler robust --encoder onehot")
