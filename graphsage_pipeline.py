import numpy as np
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, to_hetero
import torch_geometric.transforms as T
from pipeline_utils import (
    load_data,
    get_supplier_list,
    build_labels,
    score_predictions,
    save_common_outputs,
    OUTPUT_DIR,
    encode_auction_features,
    AuctionFeatureEncoder,
    apply_prediction_strategy,
)


# ============================================================
# GRAPH CONSTRUCTION
# ============================================================
def build_bipartite_graph(train_df, supplier_list, feature_data, config):
    """Build a PyG HeteroData bipartite graph: lot <-> supplier.

    Returns (data, lot_key_to_idx, supplier_to_idx).
    """
    supplier_to_idx = {s: i for i, s in enumerate(supplier_list)}
    supplier_set = set(supplier_list)
    n_suppliers = len(supplier_list)

    # Build lot index: each row in train_df is one lot
    n_lots = len(train_df)
    lot_key_to_idx = {
        (str(row.cd_uge), str(row.cd_item), str(row.cd_oc)): i
        for i, row in enumerate(train_df.itertuples(index=False))
    }

    # Build edge lists via vectorized explode (avoids iterrows overhead)
    import pandas as pd
    edge_df = pd.DataFrame({
        "lot_idx": np.arange(n_lots),
        "participating_suppliers": train_df["participating_suppliers"].values,
    })
    edge_df = edge_df.explode("participating_suppliers")
    edge_df = edge_df.dropna(subset=["participating_suppliers"])
    edge_df["s_str"] = edge_df["participating_suppliers"].astype(str)
    edge_df = edge_df[edge_df["s_str"].isin(supplier_set)]
    edge_df["supplier_idx"] = edge_df["s_str"].map(supplier_to_idx)

    src_supplier = edge_df["supplier_idx"].tolist()
    dst_lot = edge_df["lot_idx"].tolist()

    edge_index = torch.tensor([src_supplier, dst_lot], dtype=torch.long)

    # Build HeteroData
    data = HeteroData()

    # Lot node features: store raw encoded indices and numeric features.
    # The model's encode() method will replace these with proper embeddings.
    for col in feature_data["cat_columns"]:
        data["lot"][f"cat_{col}"] = feature_data["cat_train"][col]
    if feature_data["num_train"] is not None:
        data["lot"]["num_features"] = feature_data["num_train"]
    data["lot"].num_nodes = n_lots

    # Supplier nodes: no raw features, just a count. The model uses nn.Embedding.
    data["supplier"].num_nodes = n_suppliers

    # Edges
    data["supplier", "participates_in", "lot"].edge_index = edge_index

    # Make undirected (adds reverse edge type)
    data = T.ToUndirected()(data)

    print(f"  Lot nodes: {n_lots:,}")
    print(f"  Supplier nodes: {n_suppliers:,}")
    print(f"  Participation edges: {edge_index.shape[1]:,} (x2 after ToUndirected)")

    return data, lot_key_to_idx, supplier_to_idx


# ============================================================
# MODEL ARCHITECTURE
# ============================================================
class HomoGNN(nn.Module):
    """Homogeneous GraphSAGE stack — converted to heterogeneous via to_hetero."""

    def __init__(self, hidden_channels, out_channels, num_layers, dropout):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            out_ch = out_channels if i == num_layers - 1 else hidden_channels
            self.convs.append(SAGEConv((-1, -1), out_ch))
        self.dropout = dropout

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class GraphSAGELinkPredictor(nn.Module):
    """Full model: feature encoding + heterogeneous GraphSAGE + dot-product decoder."""

    def __init__(self, metadata, cat_vocab_sizes, n_numeric, n_suppliers, config):
        super().__init__()
        hidden = config["gs_hidden_dim"]
        out = config["gs_embedding_dim"]

        self.auction_encoder = AuctionFeatureEncoder(
            cat_vocab_sizes, n_numeric,
            config["gs_categorical_embedding_dim"], hidden,
        )
        self.supplier_embedding = nn.Embedding(n_suppliers, hidden)

        gnn = HomoGNN(hidden, out, config["gs_num_layers"], config["gs_dropout"])
        self.gnn = to_hetero(gnn, metadata)

    def encode(self, data):
        """Run feature encoding + GNN. Returns dict of node embeddings."""
        cat_dict = {}
        for col in self.auction_encoder.cat_columns:
            cat_dict[col] = data["lot"][f"cat_{col}"]
        num_features = data["lot"].get("num_features", None)
        lot_x = self.auction_encoder(cat_dict, num_features)

        sup_x = self.supplier_embedding.weight

        x_dict = {"lot": lot_x, "supplier": sup_x}
        z_dict = self.gnn(x_dict, data.edge_index_dict)
        return z_dict

    def decode(self, z_lot, z_sup, edge_label_index):
        """Dot-product link prediction. Returns logits (pre-sigmoid)."""
        return (z_lot[edge_label_index[0]] * z_sup[edge_label_index[1]]).sum(dim=-1)


# ============================================================
# TRAINING
# ============================================================
def sample_negative_edges(pos_edge_index, n_lots, n_suppliers, ratio, existing_edges_set):
    """Sample negative (supplier, lot) pairs not in the positive edge set."""
    n_pos = pos_edge_index.shape[1]
    n_neg = int(n_pos * ratio)

    neg_src = []
    neg_dst = []
    rng = np.random.default_rng()
    while len(neg_src) < n_neg:
        batch_size = n_neg - len(neg_src)
        s = rng.integers(0, n_suppliers, size=batch_size * 2)
        l = rng.integers(0, n_lots, size=batch_size * 2)
        for si, li in zip(s, l):
            if (int(si), int(li)) not in existing_edges_set:
                neg_src.append(int(si))
                neg_dst.append(int(li))
                if len(neg_src) >= n_neg:
                    break

    return torch.tensor([neg_src[:n_neg], neg_dst[:n_neg]], dtype=torch.long)


def build_and_train_model(data, feature_data, config):
    """Instantiate GraphSAGELinkPredictor and train with dot-product link prediction."""
    torch.manual_seed(config.get("seed", 42))
    np.random.seed(config.get("seed", 42))

    n_suppliers = data["supplier"].num_nodes
    n_lots = data["lot"].num_nodes

    model = GraphSAGELinkPredictor(
        metadata=data.metadata(),
        cat_vocab_sizes=feature_data["cat_vocab_sizes"],
        n_numeric=feature_data["n_numeric"],
        n_suppliers=n_suppliers,
        config=config,
    )

    # Lazy initialization: run one forward pass to materialize weights
    with torch.no_grad():
        z_dict = model.encode(data)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["gs_lr"])

    # Positive edges: supplier -> lot
    pos_edge_index = data["supplier", "participates_in", "lot"].edge_index
    existing_set = set(
        (int(pos_edge_index[0, j]), int(pos_edge_index[1, j]))
        for j in range(pos_edge_index.shape[1])
    )

    neg_ratio = config.get("gs_neg_sampling_ratio", 1.0)
    n_epochs = config.get("gs_epochs", 50)

    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()

        z_dict = model.encode(data)

        # Positive logits
        pos_logits = model.decode(z_dict["lot"], z_dict["supplier"], pos_edge_index.flip(0))
        # pos_edge_index is (supplier, lot) but decode expects (lot_indices, supplier_indices)
        # flip(0) swaps rows: (supplier, lot) -> (lot, supplier)

        # Negative sampling (resample each epoch for diversity)
        neg_edge_index = sample_negative_edges(
            pos_edge_index, n_lots, n_suppliers, neg_ratio, existing_set
        )
        neg_logits = model.decode(z_dict["lot"], z_dict["supplier"], neg_edge_index.flip(0))

        # BCE loss
        pos_labels = torch.ones(pos_logits.shape[0])
        neg_labels = torch.zeros(neg_logits.shape[0])
        logits = torch.cat([pos_logits, neg_logits])
        labels = torch.cat([pos_labels, neg_labels])

        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            with torch.no_grad():
                pos_acc = (torch.sigmoid(pos_logits) >= 0.5).float().mean().item()
                neg_acc = (torch.sigmoid(neg_logits) < 0.5).float().mean().item()
            print(f"  Epoch {epoch+1:3d}/{n_epochs}  loss={loss.item():.4f}  "
                  f"pos_acc={pos_acc:.3f}  neg_acc={neg_acc:.3f}")

    return model


# ============================================================
# PREDICTION
# ============================================================
def predict_test_lots(model, test_df, feature_data, train_data, supplier_list, config):
    """Predict supplier participation for test lots.

    Test lots are appended as isolated nodes (no edges) to the graph.
    SAGEConv still produces meaningful embeddings from the root weight term.
    Dot product of test lot embeddings with supplier embeddings -> score.

    Prediction strategy (configured via config):
      - "top_k" (default): predict the top K suppliers per lot by dot-product score.
        Set config["top_k"] (default 10).
      - "threshold": predict suppliers with sigmoid(score) >= config["threshold"].
    """
    model.eval()
    n_train_lots = train_data["lot"].num_nodes
    n_test_lots = len(test_df)
    n_suppliers = len(supplier_list)

    # Build augmented HeteroData with test lots appended as isolated nodes
    augmented = train_data.clone()

    # Append test lot features
    for col in feature_data["cat_columns"]:
        train_cat = train_data["lot"][f"cat_{col}"]
        test_cat = feature_data["cat_test"][col]
        augmented["lot"][f"cat_{col}"] = torch.cat([train_cat, test_cat])
    if feature_data["num_train"] is not None:
        augmented["lot"]["num_features"] = torch.cat([
            train_data["lot"]["num_features"],
            feature_data["num_test"],
        ])
    augmented["lot"].num_nodes = n_train_lots + n_test_lots

    with torch.no_grad():
        z_dict = model.encode(augmented)

    # Extract test lot embeddings (last n_test_lots rows)
    z_test_lots = z_dict["lot"][n_train_lots:]  # (n_test_lots, embed_dim)
    z_suppliers = z_dict["supplier"]  # (n_suppliers, embed_dim)

    # Dot product: all test lots vs all suppliers
    scores = torch.mm(z_test_lots, z_suppliers.t())  # (n_test_lots, n_suppliers)

    print(f"  Test lots: {n_test_lots:,}")
    y_pred = apply_prediction_strategy(scores, config)

    return y_pred


# ============================================================
# GRAPHSAGE-SPECIFIC CALLBACKS
# ============================================================
def save_graphsage(model, y_pred, y_train, y_test, supplier_list, encoders, results, timings, config,
                   metadata=None):
    """Save GraphSAGE model state dict (.pt) and shared outputs."""
    timestamp = save_common_outputs(y_pred, y_train, y_test, supplier_list, encoders, results, timings, config,
                                    metadata=metadata)
    model_path = os.path.join(OUTPUT_DIR, f"graphsage_model_{timestamp}.pt")
    torch.save(model.state_dict(), model_path)
    print(f"  Model saved: {model_path}")


# ============================================================
# PIPELINE ORCHESTRATION
# ============================================================
def run_graphsage_pipeline(config, metadata=None):
    """Full GraphSAGE pipeline: load -> labels -> features -> graph -> train -> predict -> score -> save.

    GraphSAGE operates on a bipartite graph rather than flat feature matrices,
    so it uses its own orchestration while sharing data loading, label building,
    scoring, and output saving with the other pipelines via pipeline_utils.
    """
    timings = {}
    pipeline_start = time.time()

    print("=" * 60)

    # 1. Load data
    t = time.time()
    print("Loading data...")
    train_df, test_df = load_data(config)
    timings["load_data"] = time.time() - t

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

    # 3. Encode auction features
    t = time.time()
    print("\nEncoding auction features...")
    feature_data = encode_auction_features(train_df, test_df, config)
    timings["encode_features"] = time.time() - t

    # 4. Build bipartite graph
    t = time.time()
    print("\nBuilding bipartite graph...")
    data, lot_key_to_idx, supplier_to_idx = build_bipartite_graph(
        train_df, supplier_list, feature_data, config
    )
    timings["build_graph"] = time.time() - t

    # 5. Train model
    t = time.time()
    print("\nTraining GraphSAGE...")
    model = build_and_train_model(data, feature_data, config)
    timings["train_model"] = time.time() - t

    # 6. Predict
    t = time.time()
    print("\nPredicting...")
    y_pred = predict_test_lots(model, test_df, feature_data, data, supplier_list, config)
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
    save_graphsage(
        model, y_pred, y_train, y_test, supplier_list,
        feature_data["encoders"], results, timings, config,
        metadata=metadata,
    )

    return model, results


# ============================================================
# CONFIG & ENTRY POINT
# ============================================================
CONFIG = {
    # Shared with other pipelines
    "db_path": os.path.join(os.path.dirname(__file__), "successful_pharma_data.parquet"),
    "table": "successful_pharma_data",
    "feature_columns": ["cd_uge", "cd_item", "cd_oc"],
    "cd_classe_filter": ["6531", "6532", "6534"],
    "train_start": "2017-10-01",
    "train_end": "2018-09-01",
    "test_start": "2018-09-02",
    "test_end": "2018-10-01",
    "limit_potential_suppliers_to_top_x": 100,

    # Auction metadata feature columns (extensible — add/remove dicts to change)
    "auction_feature_columns": [
        {"name": "cd_uge", "type": "categorical"},
        {"name": "cd_oc", "type": "categorical"},
        {"name": "cd_tipo_licitacao", "type": "categorical"},
        {"name": "cd_modalidade_licitacao", "type": "categorical"},
        {"name": "cd_natureza_despesa_oc", "type": "categorical"},
        {"name": "cd_status_item", "type": "categorical"},
        {"name": "nr_quantidade", "type": "numeric"},
        {"name": "cd_municipio", "type": "categorical"},
        {"name": "cd_regiao", "type": "categorical"},
        {"name": "date_executed", "type": "date"},
        {"name": "st_cota_ME_EPP", "type": "categorical"},
    ],

    # GraphSAGE hyperparameters
    "gs_embedding_dim": 128,
    "gs_hidden_dim": 128,
    "gs_num_layers": 2,
    "gs_dropout": 0.3,
    "gs_lr": 0.001,
    "gs_epochs": 50,
    "gs_neg_sampling_ratio": 1.0,
    "gs_categorical_embedding_dim": 16,

    # Prediction
    "prediction_strategy": "top_k",  # "top_k" or "threshold"
    "top_k": 10,
    "threshold": 0.5,
    "seed": 42,
}

if __name__ == "__main__":
    run_graphsage_pipeline(CONFIG)
