import copy
import json
import os
import time
import pandas as pd
import duckdb
from dateutil.relativedelta import relativedelta
from datetime import datetime

from pipeline_utils import (
    load_data,
    run_pipeline_from_dataframes,
    get_supplier_list,
)


# ============================================================
# DATE WINDOW GENERATION
# ============================================================
def generate_rolling_windows(data_start, data_end, train_months=11, test_months=1):
    """Generate rolling train/test date windows.

    Returns a list of dicts with keys:
        fold_id, train_start, train_end, test_start, test_end
    """
    start = datetime.strptime(data_start, "%Y-%m-%d")
    end = datetime.strptime(data_end, "%Y-%m-%d")

    windows = []
    fold_id = 0
    current_train_start = start

    while True:
        train_end = current_train_start + relativedelta(months=train_months)
        test_start = train_end
        test_end = test_start + relativedelta(months=test_months)

        if test_end > end:
            break

        windows.append({
            "fold_id": fold_id,
            "train_start": current_train_start.strftime("%Y-%m-%d"),
            "train_end": train_end.strftime("%Y-%m-%d"),
            "test_start": test_start.strftime("%Y-%m-%d"),
            "test_end": test_end.strftime("%Y-%m-%d"),
        })
        fold_id += 1
        current_train_start += relativedelta(months=test_months)

    return windows


# ============================================================
# DATA LOADING (full range)
# ============================================================
def load_all_data(config, data_start, data_end):
    """Load all data in a single date range. Returns one DataFrame.

    Includes columns from ``feature_columns`` and any names in
    ``auction_feature_columns`` (each entry is a ``{"name": ..., "type": ...}``
    dict), so graph-based pipelines have the lot metadata they need.
    """
    all_cols = set(config["feature_columns"])
    for fc in config.get("auction_feature_columns", []):
        all_cols.add(fc["name"])
    all_cols.add("participating_suppliers")
    all_cols.add("date_executed")
    cols = ", ".join(sorted(all_cols))

    db_path = os.path.expanduser(config["db_path"])
    if db_path.endswith(".parquet"):
        conn = duckdb.connect()
        source = f"read_parquet('{db_path}')"
    else:
        conn = duckdb.connect(db_path)
        source = config["table"]

    query = f"""
        SELECT {cols}
        FROM {source}
        WHERE participating_suppliers IS NOT NULL
          AND len(participating_suppliers) > 0
          AND date_executed >= '{data_start}'
          AND date_executed < '{data_end}'
    """
    df = conn.execute(query).fetchdf()
    conn.close()

    if "n_participating" in config.get("derived_features", []):
        df["n_participating"] = df["participating_suppliers"].apply(
            lambda x: len(x) if x is not None else 0
        )

    print(f"Loaded {len(df):,} rows ({data_start} to {data_end})")
    return df


# ============================================================
# ROLLING CROSS-VALIDATION
# ============================================================
def run_rolling_cv(base_config, train_fn, predict_fn, save_fn,
                   data_start, data_end, train_months=11, test_months=1,
                   metadata=None):
    """Run rolling-window temporal CV with warm-start support.

    The previous model is passed to train_fn via config["prev_model"].
    train_fn can use it for warm-starting or ignore it.

    For warm-start to work, the supplier list is fixed from fold 0 across
    all subsequent folds (otherwise the label space shifts).

    Returns a DataFrame with per-fold metrics and a summary row.
    """
    windows = generate_rolling_windows(data_start, data_end, train_months, test_months)
    print(f"Rolling CV: {len(windows)} folds")
    for w in windows:
        print(f"  Fold {w['fold_id']}: train {w['train_start']}→{w['train_end']}  "
              f"test {w['test_start']}→{w['test_end']}")
    print()

    fold_results = []
    prev_model = None
    fixed_supplier_list = None

    for w in windows:
        print("=" * 60)
        print(f"FOLD {w['fold_id']}: train {w['train_start']}→{w['train_end']}  "
              f"test {w['test_start']}→{w['test_end']}")
        print("=" * 60)

        fold_config = copy.deepcopy(base_config)
        fold_config["train_start"] = w["train_start"]
        fold_config["train_end"] = w["train_end"]
        fold_config["test_start"] = w["test_start"]
        fold_config["test_end"] = w["test_end"]

        # Pass prev_model via config for train_fn, but remove before saving
        if prev_model is not None:
            fold_config["prev_model"] = prev_model

        print("Loading data...")
        train_df, test_df = load_data(fold_config)

        # Fix supplier list from first fold for warm-start label consistency
        if fixed_supplier_list is None:
            fixed_supplier_list = get_supplier_list(train_df, fold_config)

        fold_metadata = metadata or ""
        if fold_metadata:
            fold_metadata += f" | "
        fold_metadata += (f"rolling_cv fold {w['fold_id']}, "
                          f"data_start={data_start}, data_end={data_end}, "
                          f"train={w['train_start']}→{w['train_end']}, "
                          f"test={w['test_start']}→{w['test_end']}")

        model, results = run_pipeline_from_dataframes(
            train_df, test_df, fold_config, train_fn, predict_fn, save_fn,
            supplier_list=fixed_supplier_list,
            metadata=fold_metadata,
        )

        prev_model = model

        row = {
            "fold_id": w["fold_id"],
            "train_start": w["train_start"],
            "train_end": w["train_end"],
            "test_start": w["test_start"],
            "test_end": w["test_end"],
        }
        for scorer_name, metrics in results.items():
            for k, v in metrics.items():
                row[f"{scorer_name}_{k}"] = v
        fold_results.append(row)

    return _build_summary_df(fold_results)


# ============================================================
# LEAVE-ONE-MONTH-OUT CROSS-VALIDATION
# ============================================================
def run_leave_one_month_out_cv(base_config, pipeline_fn, holdout_month,
                                data_start=None, data_end=None, metadata=None,
                                output_dir=None):
    """Hold out a specific calendar month from every year, train on the rest.

    pipeline_fn: callable(train_df, test_df, config, metadata=None) -> (model, results).
    Use ``functools.partial`` to bind train/predict/save callbacks for the
    tabular pipeline (``run_pipeline_from_dataframes``) or the walk embedding
    pipeline (``run_walk_embedding_pipeline_from_dataframes``).

    Returns a dict with:
        "combined" — results from training on all non-holdout data, testing on all holdout data
        "per_year" — DataFrame with one row per year's holdout month
    """
    data_start = data_start or base_config.get("train_start", "2016-01-01")
    data_end = data_end or base_config.get("test_end", "2024-01-01")

    print(f"Leave-one-month-out CV: holdout month = {holdout_month}")
    print(f"Data range: {data_start} to {data_end}")

    all_df = load_all_data(base_config, data_start, data_end)
    all_df["date_executed"] = pd.to_datetime(all_df["date_executed"])
    all_df["_month"] = all_df["date_executed"].dt.month
    all_df["_year"] = all_df["date_executed"].dt.year

    holdout_mask = all_df["_month"] == holdout_month
    train_df = all_df[~holdout_mask].copy()
    test_df = all_df[holdout_mask].copy()

    print(f"Train rows (non-{holdout_month}): {len(train_df):,}")
    print(f"Test rows (month {holdout_month}): {len(test_df):,}")

    # Clean up helper columns
    for df in [train_df, test_df]:
        df.drop(columns=["_month", "_year"], inplace=True)

    # --- Combined fold ---
    print("\n" + "=" * 60)
    print("COMBINED FOLD: all holdout months")
    print("=" * 60)

    combined_config = copy.deepcopy(base_config)
    combined_metadata = metadata or ""
    if combined_metadata:
        combined_metadata += " | "
    combined_metadata += (f"leave_one_month_out_cv combined fold, "
                          f"holdout_month={holdout_month}, "
                          f"data_start={data_start}, data_end={data_end}")

    combined_output_dir = (
        os.path.join(output_dir, "overall") if output_dir else None
    )
    combined_model, combined_results = pipeline_fn(
        train_df, test_df, combined_config, metadata=combined_metadata,
        output_dir=combined_output_dir,
    )

    # --- Per-year folds ---
    # Re-add year column for splitting
    all_df_with_year = all_df.copy()
    years_with_holdout = sorted(
        all_df_with_year[all_df_with_year["_month"] == holdout_month]["_year"].unique()
    )

    print(f"\nPer-year folds: {list(years_with_holdout)}")
    per_year_results = []

    for year in years_with_holdout:
        year_test_mask = (all_df_with_year["_month"] == holdout_month) & (all_df_with_year["_year"] == year)
        year_test_df = all_df_with_year[year_test_mask].copy()
        year_train_df = all_df_with_year[~year_test_mask].copy()

        # Clean up helper columns
        for df in [year_train_df, year_test_df]:
            df.drop(columns=["_month", "_year"], inplace=True)

        print("\n" + "=" * 60)
        print(f"YEAR {year}: test month {holdout_month}/{year} "
              f"({len(year_test_df):,} rows), train on rest ({len(year_train_df):,} rows)")
        print("=" * 60)

        year_config = copy.deepcopy(base_config)
        year_metadata = metadata or ""
        if year_metadata:
            year_metadata += " | "
        year_metadata += (f"leave_one_month_out_cv year={year}, "
                          f"holdout_month={holdout_month}, "
                          f"data_start={data_start}, data_end={data_end}")

        year_output_dir = (
            os.path.join(output_dir, f"{year}_{year + 1}") if output_dir else None
        )
        _, year_results = pipeline_fn(
            year_train_df, year_test_df, year_config, metadata=year_metadata,
            output_dir=year_output_dir,
        )

        row = {"year": year}
        for scorer_name, metrics in year_results.items():
            for k, v in metrics.items():
                row[f"{scorer_name}_{k}"] = v
        per_year_results.append(row)

    per_year_df = _build_summary_df(per_year_results)

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        per_year_path = os.path.join(output_dir, f"lomo_per_year_{timestamp}.csv")
        per_year_df.to_csv(per_year_path, index=False)
        print(f"\nPer-year summary saved: {per_year_path}")

        combined_path = os.path.join(output_dir, f"lomo_combined_{timestamp}.json")
        with open(combined_path, "w") as f:
            json.dump(combined_results, f, indent=2)
        print(f"Combined results saved: {combined_path}")

    return {
        "combined": combined_results,
        "per_year": per_year_df,
    }


# ============================================================
# HELPERS
# ============================================================
def _build_summary_df(fold_results):
    """Build a DataFrame from fold results with mean/std summary rows."""
    df = pd.DataFrame(fold_results)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    # Remove id/year columns from summary stats
    stat_cols = [c for c in numeric_cols if c not in ("fold_id", "year")]

    if stat_cols:
        mean_row = {c: df[c].mean() for c in stat_cols}
        std_row = {c: df[c].std() for c in stat_cols}

        id_col = "fold_id" if "fold_id" in df.columns else "year"
        mean_row[id_col] = "mean"
        std_row[id_col] = "std"

        summary = pd.DataFrame([mean_row, std_row])
        df = pd.concat([df, summary], ignore_index=True)

    return df
