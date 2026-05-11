import numpy as np
import os
import joblib
from pipeline_utils import run_pipeline, save_common_outputs, OUTPUT_DIR


# ============================================================
# XGBOOST-SPECIFIC CALLBACKS
# ============================================================
def predict_xgboost(model, X_test, config):
    """Return binary prediction matrix from XGBoost."""
    y_pred = model.predict(X_test)
    return np.array(y_pred)


def save_xgboost(model, y_pred, y_train, y_test, supplier_list, encoders, results, timings, config,
                  metadata=None, output_dir=None):
    """Save XGBoost model (joblib) and shared outputs."""
    timestamp = save_common_outputs(y_pred, y_train, y_test, supplier_list, encoders, results, timings, config,
                                    metadata=metadata, output_dir=output_dir)

    current_output_dir = output_dir or OUTPUT_DIR
    model_path = os.path.join(current_output_dir, f"model_{timestamp}.joblib")
    os.makedirs(current_output_dir, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"  Model saved: {model_path}")


# ============================================================
# CONFIG & ENTRY POINT
# ============================================================
CONFIG = {
    "db_path": os.path.expanduser("~/code/networks_lab/bec_cleaned_up.duckdb"),
    "table": "joined_data",
    "feature_columns": ["cd_uge", "cd_item", "cd_oc", "n_participating"],
    "derived_features": ["participating_suppliers"],
    "train_start": "2017-01-01",
    "train_end": "2017-07-01",
    "test_start": "2017-07-01",
    "test_end": "2018-01-01",
    "limit_potential_suppliers_to_top_x": 200,
}

if __name__ == "__main__":
    # Define your XGBoost train_fn here, e.g.:
    # from xgboost import XGBClassifier
    # from sklearn.multioutput import MultiOutputClassifier
    #
    # def train_xgb(X_train, y_train, config):
    #     base = XGBClassifier(n_estimators=100, max_depth=6, tree_method="hist")
    #     model = MultiOutputClassifier(base)
    #     model.fit(X_train, y_train.toarray())
    #     return model
    #
    # run_pipeline(CONFIG, train_xgb, predict_xgboost, save_xgboost)
    raise NotImplementedError(
        "Define a train_fn (see comments above) and call "
        "run_pipeline(CONFIG, train_fn, predict_xgboost, save_xgboost)"
    )
