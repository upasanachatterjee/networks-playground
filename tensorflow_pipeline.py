import numpy as np
import os
import tensorflow as tf
from pipeline_utils import run_pipeline, save_common_outputs, OUTPUT_DIR


# ============================================================
# MODEL ARCHITECTURE
# ============================================================
def build_model(n_features, n_labels, config):
    """Build a multi-label classification neural network."""
    hidden_layers = config.get("hidden_layers", [256, 128, 64])
    dropout_rate = config.get("dropout_rate", 0.3)
    learning_rate = config.get("learning_rate", 0.001)

    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(n_features,)))

    for units in hidden_layers:
        model.add(tf.keras.layers.Dense(units, activation="relu"))
        model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Dropout(dropout_rate))

    model.add(tf.keras.layers.Dense(n_labels, activation="sigmoid"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc", multi_label=True)],
    )
    return model


# ============================================================
# TENSORFLOW-SPECIFIC CALLBACKS
# ============================================================
def train_tensorflow(X_train, y_train, config):
    """Train a TensorFlow neural network for multi-label classification."""
    X_train_np = X_train.values.astype(np.float32)
    y_train_dense = y_train.toarray().astype(np.float32)

    n_features = X_train_np.shape[1]
    n_labels = y_train_dense.shape[1]

    model = build_model(n_features, n_labels, config)
    model.summary()

    callbacks = []
    patience = config.get("early_stopping_patience")
    if patience:
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        ))

    model.fit(
        X_train_np,
        y_train_dense,
        epochs=config.get("epochs", 50),
        batch_size=config.get("batch_size", 256),
        validation_split=config.get("validation_split", 0.15),
        callbacks=callbacks,
        verbose=1,
    )
    return model


def predict_tensorflow(model, X_test, config):
    """Return binary prediction matrix from TF sigmoid outputs."""
    X_test_np = X_test.values.astype(np.float32)
    probabilities = model.predict(X_test_np)
    threshold = config.get("threshold", 0.5)
    y_pred = (probabilities >= threshold).astype(np.int8)
    return y_pred


def save_tensorflow(model, y_pred, y_train, y_test, supplier_list, encoders, results, timings, config,
                     metadata=None):
    """Save TF model (.keras) and shared outputs."""
    timestamp = save_common_outputs(y_pred, y_train, y_test, supplier_list, encoders, results, timings, config,
                                    metadata=metadata)
    model_path = os.path.join(OUTPUT_DIR, f"model_{timestamp}.keras")
    model.save(model_path)
    print(f"  Model saved: {model_path}")


# ============================================================
# CONFIG & ENTRY POINT
# ============================================================
CONFIG = {
    "db_path": os.path.expanduser("~/code/networks_lab/bec_cleaned_up.duckdb"),
    "table": "joined_data",
    "feature_columns": ["cd_uge", "cd_item", "cd_oc"],
    "derived_features": ["n_participating"],
    "train_start": "2017-01-01",
    "train_end": "2017-07-01",
    "test_start": "2017-07-01",
    "test_end": "2018-01-01",
    "limit_potential_suppliers_to_top_x": 200,
    # TensorFlow-specific
    "epochs": 50,
    "batch_size": 256,
    "learning_rate": 0.001,
    "hidden_layers": [256, 128, 64],
    "dropout_rate": 0.3,
    "threshold": 0.5,
    "validation_split": 0.15,
    "early_stopping_patience": 5,
}

if __name__ == "__main__":
    run_pipeline(CONFIG, train_tensorflow, predict_tensorflow, save_tensorflow)
