import numpy as np
import os
import time
import joblib
import networkx as nx
from node2vec import Node2Vec
from sklearn.linear_model import LogisticRegression
from pipeline_utils import (
    load_data,
    get_supplier_list,
    build_labels,
    score_predictions,
    save_common_outputs,
    OUTPUT_DIR,
)


# ============================================================
# GRAPH CONSTRUCTION
# ============================================================
def build_graph(train_df):
    """Build a tripartite graph with buyer, lot, and supplier nodes.

    Nodes are string-prefixed to avoid ID collisions:
      buyer_{cd_uge}, lot_{cd_uge}_{cd_item}_{cd_oc}, supplier_{id}

    Edges: buyer--lot (one per row), supplier--lot (one per participant).
    All suppliers are included (not just top-X) to capture full graph structure.
    """
    G = nx.Graph()

    n_buyer_lot_edges = 0
    n_supplier_lot_edges = 0

    for _, row in train_df.iterrows():
        buyer = f"buyer_{row['cd_uge']}"
        lot = f"lot_{row['cd_uge']}_{row['cd_item']}_{row['cd_oc']}"

        # buyer -- lot edge
        G.add_edge(buyer, lot)
        n_buyer_lot_edges += 1

        # supplier -- lot edges
        if row["participating_suppliers"] is not None:
            for s in row["participating_suppliers"]:
                supplier = f"supplier_{s}"
                G.add_edge(supplier, lot)
                n_supplier_lot_edges += 1

    # Count nodes by type
    buyers = [n for n in G.nodes() if n.startswith("buyer_")]
    lots = [n for n in G.nodes() if n.startswith("lot_")]
    suppliers = [n for n in G.nodes() if n.startswith("supplier_")]

    print(f"  Graph nodes: {G.number_of_nodes():,}")
    print(f"    Buyers: {len(buyers):,}  |  Lots: {len(lots):,}  |  Suppliers: {len(suppliers):,}")
    print(f"  Graph edges: {G.number_of_edges():,}")
    print(f"    Buyer-lot: {n_buyer_lot_edges:,}  |  Supplier-lot: {n_supplier_lot_edges:,}")

    return G


# ============================================================
# NODE2VEC EMBEDDING
# ============================================================
def train_node2vec(graph, config):
    """Train Node2Vec embeddings on the graph. Returns gensim KeyedVectors."""
    n2v = Node2Vec(
        graph,
        dimensions=config.get("n2v_dimensions", 128),
        walk_length=config.get("n2v_walk_length", 30),
        num_walks=config.get("n2v_num_walks", 200),
        p=config.get("n2v_p", 1.0),
        q=config.get("n2v_q", 0.5),
        workers=config.get("n2v_workers", 4),
        seed=config.get("n2v_seed", 42),
    )
    model = n2v.fit(
        window=config.get("n2v_window", 10),
        min_count=config.get("n2v_min_count", 1),
        batch_words=4,
    )
    print(f"  Embedding dimensions: {model.wv.vector_size}")
    print(f"  Vocabulary size: {len(model.wv):,}")
    return model.wv


# ============================================================
# LINK PREDICTION CLASSIFIER
# ============================================================
def build_edge_features_train(train_df, embeddings, supplier_list, config):
    """Build training data for the link prediction classifier.

    Positive samples: existing (supplier, lot) edges where supplier is in supplier_list.
    Negative samples: random (supplier, lot) pairs that don't exist, sampled per lot.
    Edge feature = Hadamard product of node embeddings.
    """
    rng = np.random.RandomState(config.get("n2v_seed", 42))
    neg_ratio = config.get("negative_sample_ratio", 1.0)
    dim = embeddings.vector_size
    supplier_set = set(supplier_list)

    X_list = []
    y_list = []

    for _, row in train_df.iterrows():
        lot_key = f"lot_{row['cd_uge']}_{row['cd_item']}_{row['cd_oc']}"
        if lot_key not in embeddings:
            continue
        lot_emb = embeddings[lot_key]

        # Positive samples: participating suppliers that are in supplier_list
        participants_in_list = []
        if row["participating_suppliers"] is not None:
            for s in row["participating_suppliers"]:
                s_str = str(s)
                s_key = f"supplier_{s}"
                if s_str in supplier_set and s_key in embeddings:
                    participants_in_list.append(s_str)
                    sup_emb = embeddings[s_key]
                    X_list.append(lot_emb * sup_emb)  # Hadamard product
                    y_list.append(1)

        # Negative samples: suppliers in supplier_list NOT participating in this lot
        n_pos = len(participants_in_list)
        if n_pos == 0:
            continue
        n_neg = max(1, int(n_pos * neg_ratio))
        participant_set = set(participants_in_list)
        non_participants = [s for s in supplier_list if s not in participant_set]
        if len(non_participants) == 0:
            continue
        neg_suppliers = rng.choice(
            non_participants, size=min(n_neg, len(non_participants)), replace=False
        )
        for s_str in neg_suppliers:
            s_key = f"supplier_{s_str}"
            if s_key in embeddings:
                sup_emb = embeddings[s_key]
                X_list.append(lot_emb * sup_emb)
                y_list.append(0)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int8)
    print(f"  Edge features: {X.shape[0]:,} samples ({y.sum():,} positive, {(y == 0).sum():,} negative)")
    return X, y


def train_link_classifier(X_edges, y_edges, config):
    """Train a logistic regression classifier on edge features."""
    clf = LogisticRegression(max_iter=1000, random_state=config.get("n2v_seed", 42))
    clf.fit(X_edges, y_edges)
    train_acc = clf.score(X_edges, y_edges)
    print(f"  Classifier training accuracy: {train_acc:.4f}")
    return clf


# ============================================================
# PREDICTION
# ============================================================
def predict_links(test_df, embeddings, classifier, supplier_list, config):
    """Predict supplier participation for test lots using buyer-proxy embeddings.

    For each test lot, the buyer's embedding serves as a proxy (test lots are
    unseen in the training graph). Falls back to mean buyer embedding if the
    buyer is also unseen.
    """
    threshold = config.get("threshold", 0.5)
    dim = embeddings.vector_size
    n_test = len(test_df)
    n_suppliers = len(supplier_list)

    # Precompute mean buyer embedding as fallback
    buyer_keys = [k for k in embeddings.index_to_key if k.startswith("buyer_")]
    if buyer_keys:
        mean_buyer_emb = np.mean([embeddings[k] for k in buyer_keys], axis=0)
    else:
        mean_buyer_emb = np.zeros(dim, dtype=np.float32)

    # Precompute supplier embeddings matrix (n_suppliers, dim)
    supplier_embs = np.zeros((n_suppliers, dim), dtype=np.float32)
    supplier_in_emb = np.ones(n_suppliers, dtype=bool)
    for j, s in enumerate(supplier_list):
        s_key = f"supplier_{s}"
        if s_key in embeddings:
            supplier_embs[j] = embeddings[s_key]
        else:
            supplier_in_emb[j] = False

    # Predict for each test row
    y_pred = np.zeros((n_test, n_suppliers), dtype=np.int8)
    n_fallback = 0

    for i, (_, row) in enumerate(test_df.iterrows()):
        buyer_key = f"buyer_{row['cd_uge']}"
        if buyer_key in embeddings:
            proxy_emb = embeddings[buyer_key]
        else:
            proxy_emb = mean_buyer_emb
            n_fallback += 1

        # Hadamard product: proxy_emb * each supplier embedding
        edge_features = proxy_emb * supplier_embs  # (n_suppliers, dim)

        # Predict probabilities
        probs = classifier.predict_proba(edge_features)[:, 1]
        y_pred[i] = (probs >= threshold).astype(np.int8)

    print(f"  Test rows using fallback (unseen buyer): {n_fallback:,} / {n_test:,}")
    print(f"  Total predicted links: {y_pred.sum():,}")
    return y_pred


# ============================================================
# SAVE
# ============================================================
def save_embedding(model, y_pred, y_train, y_test, supplier_list, encoders, results, timings, config,
                   metadata=None):
    """Save embeddings, classifier, and shared outputs.

    model is a (embeddings, classifier) tuple.
    """
    embeddings, classifier = model
    timestamp = save_common_outputs(y_pred, y_train, y_test, supplier_list, encoders, results, timings, config,
                                    metadata=metadata)

    emb_path = os.path.join(OUTPUT_DIR, f"embeddings_{timestamp}.kv")
    embeddings.save(emb_path)
    print(f"  Embeddings saved: {emb_path}")

    clf_path = os.path.join(OUTPUT_DIR, f"classifier_{timestamp}.joblib")
    joblib.dump(classifier, clf_path)
    print(f"  Classifier saved: {clf_path}")


# ============================================================
# PIPELINE ORCHESTRATION
# ============================================================
def run_embedding_pipeline_from_dataframes(train_df, test_df, config, metadata=None):
    """Embedding pipeline from pre-loaded DataFrames: graph → embed → classify → predict → score."""
    timings = {}
    pipeline_start = time.time()

    print("=" * 60)

    # 2. Build supplier list and labels
    t = time.time()
    print("\nBuilding label set...")
    supplier_list = get_supplier_list(train_df, config)

    print("\nBuilding labels...")
    y_train = build_labels(train_df, supplier_list)
    y_test = build_labels(test_df, supplier_list)
    print(f"  Train label matrix: {y_train.shape}  (nnz: {y_train.nnz:,})")
    print(f"  Test label matrix:  {y_test.shape}  (nnz: {y_test.nnz:,})")
    timings["build_labels"] = time.time() - t

    # 3. Build graph
    t = time.time()
    print("\nBuilding graph...")
    graph = build_graph(train_df)
    timings["build_graph"] = time.time() - t

    # 4. Train Node2Vec
    t = time.time()
    print("\nTraining Node2Vec embeddings...")
    embeddings = train_node2vec(graph, config)
    timings["train_node2vec"] = time.time() - t

    # 5. Build edge features and train classifier
    t = time.time()
    print("\nBuilding edge features...")
    X_edges, y_edges = build_edge_features_train(train_df, embeddings, supplier_list, config)
    print("\nTraining link classifier...")
    classifier = train_link_classifier(X_edges, y_edges, config)
    timings["train_classifier"] = time.time() - t

    # 6. Predict
    t = time.time()
    print("\nPredicting...")
    y_pred = predict_links(test_df, embeddings, classifier, supplier_list, config)
    timings["predict"] = time.time() - t

    # 7. Score
    t = time.time()
    print("\nScoring...")
    actual_participants_list = test_df["participating_suppliers"].tolist()
    results = score_predictions(y_test, y_pred, supplier_list, actual_participants_list, config)
    timings["score"] = time.time() - t

    timings["total"] = time.time() - pipeline_start

    # 8. Print results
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

    # 9. Save
    print("\nSaving outputs...")
    model = (embeddings, classifier)
    save_embedding(model, y_pred, y_train, y_test, supplier_list, {}, results, timings, config,
                   metadata=metadata)

    return model, results


def run_embedding_pipeline(config, metadata=None):
    """Full embedding pipeline: load → graph → embed → classify → predict → score."""
    print("=" * 60)
    print("Loading data...")
    train_df, test_df = load_data(config)
    return run_embedding_pipeline_from_dataframes(train_df, test_df, config, metadata=metadata)


# ============================================================
# CONFIG & ENTRY POINT
# ============================================================
CONFIG = {
    "db_path": "successful_pharma_data.parquet",
    "table": "successful_pharma_data",
    "feature_columns": ["cd_uge", "cd_item", "cd_oc"],
    "train_start": "2017-10-01",
    "train_end": "2018-09-01",
    "test_start": "2018-09-02",
    "test_end": "2018-10-01",
    "limit_potential_suppliers_to_top_x": 200,
    # Node2Vec hyperparameters
    "n2v_dimensions": 128,
    "n2v_walk_length": 30,
    "n2v_num_walks": 200,
    "n2v_p": 1.0,
    "n2v_q": 0.5,
    "n2v_workers": 4,
    "n2v_window": 10,
    "n2v_min_count": 1,
    "n2v_seed": 42,
    # Link prediction
    "negative_sample_ratio": 1.0,
    "threshold": 0.5,
}

if __name__ == "__main__":
    run_embedding_pipeline(CONFIG)
