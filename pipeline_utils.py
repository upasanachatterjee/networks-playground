import duckdb
import numpy as np
import pandas as pd
import time
import os
import json
import joblib
from scipy import sparse
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
from plot_utils import plot_accuracy_vs_popularity

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "model_outputs")


# ============================================================
# DATA LOADING
# ============================================================
def load_data(config):
    """Load train and test DataFrames from DuckDB, filtered by date range.

    Supports files that can be loaded with DuckDB. Runs successful_pharma_data.parquet 
    by default. Automatically includes columns from ``auction_feature_columns`` 
    (if present) in addition to ``feature_columns``, ``participating_suppliers``, and
    ``date_executed``.

    The ``cd_classe_filter`` config key controls the class filter (defaults to
    ``["6531", "6532", "6534"]``).  Set to ``None`` or ``[]`` to disable.
    """
    db_path = os.path.expanduser(config["db_path"]) or "successful_pharma_data.parquet"

    # Determine all columns needed
    all_cols = set(config["feature_columns"])
    for fc in config.get("auction_feature_columns", []):
        all_cols.add(fc["name"])
    all_cols.add("participating_suppliers")
    all_cols.add("date_executed")


    cols = ", ".join(sorted(all_cols))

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
            AND date_executed >= '{{start}}'
            AND date_executed < '{{end}}'
    """
    train_df = conn.execute(
        query.format(start=config["train_start"], end=config["train_end"])
    ).fetchdf()
    test_df = conn.execute(
        query.format(start=config["test_start"], end=config["test_end"])
    ).fetchdf()
    conn.close()

    # Derived features
    if "n_participating" in config.get("derived_features", []):
        for df in [train_df, test_df]:
            df["n_participating"] = df["participating_suppliers"].apply(
                lambda x: len(x) if x is not None else 0
            )

    print(f"Train rows: {len(train_df):,}  |  Test rows: {len(test_df):,}")
    return train_df, test_df


# ============================================================
# LABEL BUILDING
# ============================================================
def get_supplier_list(train_df, config):
    """Get supplier IDs for labels. If limit_potential_suppliers_to_top_x is set,
    use the top X most frequent participants from participating_suppliers in training data.
    Otherwise, use all unique suppliers from participating_suppliers."""
    top_x = config.get("limit_potential_suppliers_to_top_x")

    if top_x is not None:
        from collections import Counter
        participant_counts = Counter()
        for ps in train_df["participating_suppliers"]:
            if ps is not None:
                participant_counts.update(str(s) for s in ps)
        supplier_list = [s for s, _ in participant_counts.most_common(top_x)]
        print(f"Label suppliers (top {top_x} participants from training): {len(supplier_list):,}")
    else:
        all_suppliers = set()
        for ps in train_df["participating_suppliers"]:
            if ps is not None:
                all_suppliers.update(str(s) for s in ps)
        supplier_list = sorted(all_suppliers)
        print(f"Label suppliers (all from training participating_suppliers): {len(supplier_list):,}")

    return supplier_list


def build_labels(df, supplier_list):
    """Build a sparse binary label matrix: rows x suppliers."""
    supplier_to_idx = {s: i for i, s in enumerate(supplier_list)}
    n_rows = len(df)
    n_suppliers = len(supplier_list)

    row_indices = []
    col_indices = []
    for i, participants in enumerate(df["participating_suppliers"]):
        if participants is not None:
            for p in participants:
                idx = supplier_to_idx.get(str(p))
                if idx is not None:
                    row_indices.append(i)
                    col_indices.append(idx)

    data = np.ones(len(row_indices), dtype=np.int8)
    y = sparse.csr_matrix(
        (data, (row_indices, col_indices)), shape=(n_rows, n_suppliers), dtype=np.int8
    )
    return y


# ============================================================
# FEATURE PREPARATION
# ============================================================
def prepare_features(train_df, test_df, config):
    """Label-encode categorical features. Returns X_train, X_test, encoders."""
    feature_cols = list(config["feature_columns"])
    if "n_participating" in config.get("derived_features", []):
        feature_cols.append("n_participating")

    encoders = {}
    X_train = pd.DataFrame()
    X_test = pd.DataFrame()

    for col in feature_cols:
        if col == "n_participating":
            X_train[col] = train_df[col].values
            X_test[col] = test_df[col].values
        else:
            le = LabelEncoder()
            train_vals = train_df[col].astype(str).values
            le.fit(train_vals)
            X_train[col] = le.transform(train_vals)

            # Handle unseen values in test — vectorised lookup
            test_vals = test_df[col].astype(str).values
            classes_to_int = {c: i for i, c in enumerate(le.classes_)}
            test_mapped = np.array(
                [classes_to_int.get(v, -1) for v in test_vals]
            )
            X_test[col] = test_mapped
            encoders[col] = le

    print(f"Feature columns: {feature_cols}")
    return X_train, X_test, encoders


# ============================================================
# AUCTION FEATURE ENCODING (for graph-based pipelines)
# ============================================================
def encode_auction_features(train_df, test_df, config):
    """Encode auction metadata columns into tensors for graph-based models.

    Returns a dict with:
      - "cat_columns": list of categorical column names (incl. date-derived)
      - "cat_train": dict {col_name: LongTensor (n_train,)}
      - "cat_test": dict {col_name: LongTensor (n_test,)}
      - "cat_vocab_sizes": dict {col_name: int}  (size EXCLUDING unknown token)
      - "num_train": FloatTensor (n_train, n_numeric) or None
      - "num_test": FloatTensor (n_test, n_numeric) or None
      - "n_numeric": int
      - "encoders": dict of LabelEncoders and scalers for reproducibility
    """
    feature_specs = config["auction_feature_columns"]
    encoders = {}

    cat_train = {}
    cat_test = {}
    cat_vocab_sizes = {}
    cat_columns = []

    num_train_cols = []
    num_test_cols = []

    for spec in feature_specs:
        name = spec["name"]
        ftype = spec["type"]

        if ftype == "categorical":
            le = LabelEncoder()
            train_vals = train_df[name].astype(str).fillna("__NULL__").values
            le.fit(train_vals)
            vocab_size = len(le.classes_)

            classes_to_int = {c: i for i, c in enumerate(le.classes_)}
            train_encoded = np.array([classes_to_int[v] for v in train_vals])
            test_vals = test_df[name].astype(str).fillna("__NULL__").values
            test_encoded = np.array([classes_to_int.get(v, vocab_size) for v in test_vals])

            cat_train[name] = torch.tensor(train_encoded, dtype=torch.long)
            cat_test[name] = torch.tensor(test_encoded, dtype=torch.long)
            cat_vocab_sizes[name] = vocab_size
            cat_columns.append(name)
            encoders[name] = {"type": "categorical", "encoder": le, "vocab_size": vocab_size}

        elif ftype == "numeric":
            train_vals = pd.to_numeric(train_df[name], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            mean = train_vals.mean()
            std = train_vals.std()
            if std == 0:
                std = 1.0
            train_standardized = (train_vals - mean) / std
            test_vals = pd.to_numeric(test_df[name], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            test_standardized = (test_vals - mean) / std

            num_train_cols.append(train_standardized)
            num_test_cols.append(test_standardized)
            encoders[name] = {"type": "numeric", "mean": float(mean), "std": float(std)}

        elif ftype == "date":
            train_dates = train_df[name].astype(str).values
            test_dates = test_df[name].astype(str).values

            for suffix, extractor in [("_month", lambda d: d[5:7]), ("_year", lambda d: d[:4])]:
                col_name = name + suffix
                le = LabelEncoder()
                train_vals = np.array([extractor(d) for d in train_dates])
                le.fit(train_vals)
                vocab_size = len(le.classes_)

                classes_to_int = {c: i for i, c in enumerate(le.classes_)}
                train_encoded = np.array([classes_to_int[v] for v in train_vals])
                test_vals_arr = np.array([extractor(d) for d in test_dates])
                test_encoded = np.array([classes_to_int.get(v, vocab_size) for v in test_vals_arr])

                cat_train[col_name] = torch.tensor(train_encoded, dtype=torch.long)
                cat_test[col_name] = torch.tensor(test_encoded, dtype=torch.long)
                cat_vocab_sizes[col_name] = vocab_size
                cat_columns.append(col_name)
                encoders[col_name] = {"type": "categorical", "encoder": le, "vocab_size": vocab_size}

    # Stack numeric columns
    n_numeric = len(num_train_cols)
    if n_numeric > 0:
        num_train = torch.tensor(np.column_stack(num_train_cols), dtype=torch.float32)
        num_test = torch.tensor(np.column_stack(num_test_cols), dtype=torch.float32)
    else:
        num_train = None
        num_test = None

    print(f"  Categorical features: {len(cat_columns)} columns")
    for col in cat_columns:
        print(f"    {col}: {cat_vocab_sizes[col]} unique values (+1 unknown)")
    print(f"  Numeric features: {n_numeric} columns")

    return {
        "cat_columns": cat_columns,
        "cat_train": cat_train,
        "cat_test": cat_test,
        "cat_vocab_sizes": cat_vocab_sizes,
        "num_train": num_train,
        "num_test": num_test,
        "n_numeric": n_numeric,
        "encoders": encoders,
    }


# ============================================================
# AUCTION FEATURE ENCODER (nn.Module for graph-based pipelines)
# ============================================================
class AuctionFeatureEncoder(nn.Module):
    """Encode raw auction lot features (categorical indices + numerics) into a dense vector."""

    def __init__(self, cat_vocab_sizes, n_numeric, cat_embed_dim, output_dim):
        super().__init__()
        self.cat_columns = sorted(cat_vocab_sizes.keys())
        self.n_numeric = n_numeric

        # One embedding per categorical column (+1 for unknown index)
        self.cat_embeddings = nn.ModuleDict({
            col: nn.Embedding(vocab_size + 1, cat_embed_dim)
            for col, vocab_size in cat_vocab_sizes.items()
        })

        input_dim = len(self.cat_columns) * cat_embed_dim + n_numeric
        self.projection = nn.Linear(input_dim, output_dim)

    def forward(self, cat_dict, num_features=None):
        parts = []
        for col in self.cat_columns:
            parts.append(self.cat_embeddings[col](cat_dict[col]))
        if num_features is not None:
            parts.append(num_features)
        x = torch.cat(parts, dim=-1)
        return self.projection(x)


# ============================================================
# PREDICTION STRATEGY (for graph-based pipelines)
# ============================================================
def apply_prediction_strategy(scores, config, output_dir=None):
    """Convert a score matrix to binary predictions using top_k or threshold strategy.

    Args:
        scores: torch.Tensor of shape (n_rows, n_suppliers) — raw dot-product scores
        config: dict with "prediction_strategy", "top_k", "threshold" keys
        output_dir: directory for the threshold_probs npz (threshold strategy only).
            Defaults to module-level OUTPUT_DIR.

    Returns:
        y_pred: np.ndarray of shape (n_rows, n_suppliers), dtype int8
    """
    n_rows, n_suppliers = scores.shape
    strategy = config.get("prediction_strategy", "top_k")

    if strategy == "top_k":
        top_k = config.get("top_k", 10)
        top_k = min(top_k, n_suppliers)
        y_pred = np.zeros((n_rows, n_suppliers), dtype=np.int8)
        _, top_indices = torch.topk(scores, top_k, dim=1)
        top_indices = top_indices.cpu().numpy()
        for i in range(n_rows):
            y_pred[i, top_indices[i]] = 1
    else:
        threshold = config.get("threshold", 0.5)
        probs = torch.sigmoid(scores)
        y_pred = (probs >= threshold).cpu().numpy().astype(np.int8)

        current_output_dir = output_dir or OUTPUT_DIR
        os.makedirs(current_output_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        probs_path = os.path.join(current_output_dir, f"threshold_probs_{timestamp}.npz")
        np.savez_compressed(
            probs_path,
            probs=probs.cpu().numpy(),
            threshold=np.float32(threshold),
        )
        print(f"  Per-row probabilities + threshold saved: {probs_path}")

    n_predicted = y_pred.sum()
    print(f"  Prediction strategy: {strategy}" +
          (f" (k={config.get('top_k', 10)})" if strategy == "top_k" else
           f" (threshold={config.get('threshold', 0.5)})"))
    print(f"  Total predicted links: {n_predicted:,}")
    print(f"  Avg predictions per lot: {n_predicted / max(n_rows, 1):.1f}")

    return y_pred


# ============================================================
# SCORING
# ============================================================
def score_any_hit(y_true, y_pred, supplier_list, actual_participants_list):
    """
    'Any hit' scorer: for each scorable row, did the model predict
    at least one correct participating supplier?

    Rows are discounted (excluded) if none of their actual participants
    appear in the supplier_list (i.e., the model had no chance).
    """
    supplier_set = set(supplier_list)
    n_total = len(actual_participants_list)
    scorable_mask = []

    for participants in actual_participants_list:
        has_known = any(str(p) in supplier_set for p in (participants if participants is not None else []))
        scorable_mask.append(has_known)

    scorable_mask = np.array(scorable_mask)
    n_scorable = scorable_mask.sum()
    n_discounted = n_total - n_scorable

    if n_scorable == 0:
        return {
            "total_rows": n_total,
            "discounted_rows": n_discounted,
            "scorable_rows": 0,
            "any_hit_rate": 0.0,
        }

    y_true_scorable = y_true[scorable_mask]
    y_pred_scorable = y_pred[scorable_mask]

    # A "hit" means at least one column where both true=1 and pred=1
    if sparse.issparse(y_true_scorable):
        y_true_scorable = y_true_scorable.toarray()

    hits = ((y_true_scorable == 1) & (y_pred_scorable == 1)).any(axis=1)
    hit_rate = hits.mean()

    return {
        "total_rows": n_total,
        "discounted_rows": int(n_discounted),
        "scorable_rows": int(n_scorable),
        "any_hit_rate": float(hit_rate),
    }


def score_f1(y_true, y_pred, supplier_list, actual_participants_list):
    """
    Sample-averaged F1 scorer for multi-label predictions.

    For each scorable row, computes precision, recall, and F1 over the
    supplier_list columns, then averages across rows. Rows whose actual
    participants are entirely outside supplier_list are discounted.
    """
    supplier_set = set(supplier_list)
    n_total = len(actual_participants_list)
    scorable_mask = []

    for participants in actual_participants_list:
        has_known = any(str(p) in supplier_set for p in (participants if participants is not None else []))
        scorable_mask.append(has_known)

    scorable_mask = np.array(scorable_mask)
    n_scorable = scorable_mask.sum()
    n_discounted = n_total - n_scorable

    if n_scorable == 0:
        return {
            "total_rows": n_total,
            "discounted_rows": n_discounted,
            "scorable_rows": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    y_true_scorable = y_true[scorable_mask]
    y_pred_scorable = y_pred[scorable_mask]

    if sparse.issparse(y_true_scorable):
        y_true_scorable = y_true_scorable.toarray()
    if sparse.issparse(y_pred_scorable):
        y_pred_scorable = y_pred_scorable.toarray()

    tp = ((y_true_scorable == 1) & (y_pred_scorable == 1)).sum(axis=1)
    pred_pos = (y_pred_scorable == 1).sum(axis=1)
    true_pos = (y_true_scorable == 1).sum(axis=1)

    precision = np.where(pred_pos > 0, tp / np.maximum(pred_pos, 1), 0.0)
    recall = np.where(true_pos > 0, tp / np.maximum(true_pos, 1), 0.0)
    denom = precision + recall
    f1 = np.where(denom > 0, 2 * precision * recall / np.maximum(denom, 1e-12), 0.0)

    return {
        "total_rows": n_total,
        "discounted_rows": int(n_discounted),
        "scorable_rows": int(n_scorable),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
    }


# Registry of scoring functions — add new ones here
SCORERS = {
    "any_hit": score_any_hit,
    "f1": score_f1,
}


def score_predictions(y_true, y_pred, supplier_list, actual_participants_list, config):
    """Run all registered scorers and return combined results."""
    results = {}
    for name, scorer in SCORERS.items():
        results[name] = scorer(y_true, y_pred, supplier_list, actual_participants_list)
    return results


# ============================================================
# OUTPUT SAVING
# ============================================================
def save_common_outputs(y_pred, y_train, y_test, supplier_list, encoders, results, timings, config,
                        metadata=None, output_dir=None):
    """Save predictions, metadata, and results to disk.

    Returns the timestamp string so callers can save their model
    using the same timestamp.
    """
    current_output_dir = output_dir or OUTPUT_DIR
    os.makedirs(current_output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    # Save predictions as supplier IDs per row
    pred_matrix = y_pred.toarray() if sparse.issparse(y_pred) else np.asarray(y_pred)
    pred_supplier_ids = []
    for row in pred_matrix:
        pred_supplier_ids.append([supplier_list[j] for j in np.where(row == 1)[0]])

    # Convert expected (y_test) to supplier IDs per row
    test_matrix = y_test.toarray() if sparse.issparse(y_test) else np.asarray(y_test)
    expected_supplier_ids = []
    for row in test_matrix:
        expected_supplier_ids.append([supplier_list[j] for j in np.where(row == 1)[0]])

    # Save supplier list and encoders
    meta_path = os.path.join(current_output_dir, f"metadata_{timestamp}.joblib")
    joblib.dump({"supplier_list": supplier_list, "encoders": encoders, "config": config}, meta_path)
    print(f"  Metadata saved: {meta_path}")

    # Save results and timings as JSON
    results_path = os.path.join(current_output_dir, f"results_{timestamp}.json")
    results_payload = {
        "results": results,
        "timings": timings,
        "config": config,
        "predictions": pred_supplier_ids,
        "expected": expected_supplier_ids,
    }
    if metadata is not None:
        results_payload["metadata"] = metadata
    with open(results_path, "w") as f:
        json.dump(results_payload, f, indent=2)
    print(f"  Results saved: {results_path}")

    # Generate accuracy and f1 vs popularity plots
    plot_accuracy_vs_popularity(y_test, y_pred, y_train, supplier_list, current_output_dir, timestamp,
                                metric="accuracy")
    plot_accuracy_vs_popularity(y_test, y_pred, y_train, supplier_list, current_output_dir, timestamp,
                                metric="f1")

    return timestamp


# ============================================================
# PIPELINE ORCHESTRATION
# ============================================================
def run_pipeline_from_dataframes(train_df, test_df, config, train_fn, predict_fn, save_fn,
                                  supplier_list=None, metadata=None, output_dir=None):
    """Pipeline from pre-loaded DataFrames: labels → features → train → predict → score → save.

    If supplier_list is provided, it is used directly (useful for warm-start CV where the
    label space must stay fixed across folds). Otherwise derived from train_df.

    train_fn:   callable(X_train, y_train, config) -> trained model
    predict_fn: callable(model, X_test, config) -> prediction matrix
    save_fn:    callable(model, y_pred, y_train, y_test, supplier_list, encoders, results, timings, config, metadata)
    """
    timings = {}
    pipeline_start = time.time()

    t = time.time()
    if supplier_list is None:
        print("\nBuilding label set...")
        supplier_list = get_supplier_list(train_df, config)
    else:
        print(f"\nUsing fixed supplier list ({len(supplier_list):,} suppliers)")

    print("\nBuilding labels...")
    y_train = build_labels(train_df, supplier_list)
    y_test = build_labels(test_df, supplier_list)
    print(f"  Train label matrix: {y_train.shape}  (nnz: {y_train.nnz:,})")
    print(f"  Test label matrix:  {y_test.shape}  (nnz: {y_test.nnz:,})")
    timings["build_labels"] = time.time() - t

    t = time.time()
    print("\nPreparing features...")
    X_train, X_test, encoders = prepare_features(train_df, test_df, config)
    timings["prepare_features"] = time.time() - t

    t = time.time()
    print("\nTraining model...")
    model = train_fn(X_train, y_train, config)
    # Remove non-serializable objects from config after train_fn has used them
    config.pop("prev_model", None)
    timings["train_model"] = time.time() - t

    t = time.time()
    print("\nPredicting...")
    y_pred = predict_fn(model, X_test, config)
    timings["predict"] = time.time() - t

    t = time.time()
    print("\nScoring...")
    actual_participants_list = test_df["participating_suppliers"].tolist()
    results = score_predictions(y_test, y_pred, supplier_list, actual_participants_list, config)
    timings["score"] = time.time() - t

    timings["total"] = time.time() - pipeline_start

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    for scorer_name, metrics in results.items():
        print(f"\n[{scorer_name}]")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v:,}")

    print("\nTIMINGS")
    print("-" * 40)
    for step, elapsed in timings.items():
        print(f"  {step}: {elapsed:.1f}s")

    print("\nSaving outputs...")
    save_fn(model, y_pred, y_train, y_test, supplier_list, encoders, results, timings, config,
            metadata=metadata, output_dir=output_dir)

    return model, results


def run_pipeline(config, train_fn, predict_fn, save_fn, metadata=None):
    """Full pipeline: load → labels → features → train → predict → score.

    train_fn:   callable(X_train, y_train, config) -> trained model
    predict_fn: callable(model, X_test, config) -> prediction matrix
    save_fn:    callable(model, y_pred, y_train, y_test, supplier_list, encoders, results, timings, config, metadata)
    """
    print("=" * 60)
    t = time.time()
    print("Loading data...")
    train_df, test_df = load_data(config)
    load_time = time.time() - t

    model, results = run_pipeline_from_dataframes(
        train_df, test_df, config, train_fn, predict_fn, save_fn,
        metadata=metadata,
    )
    return model, results
