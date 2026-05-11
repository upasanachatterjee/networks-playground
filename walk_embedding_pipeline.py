import numpy as np
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from pipeline_utils import (
    load_data,
    get_supplier_list,
    build_labels,
    encode_auction_features,
    AuctionFeatureEncoder,
    apply_prediction_strategy,
    score_predictions,
    save_common_outputs,
    OUTPUT_DIR,
)


# ============================================================
# GRAPH BUILDERS (PLUGGABLE)
# ============================================================
def build_lot_supplier_graph(train_df, supplier_list, config):
    """Bipartite lot <-> supplier graph.

    Nodes: ``lot_<row_idx>``, ``sup_<supplier_idx>``.
    Edges: one per (lot, supplier) participation in training.
    """
    supplier_to_idx = {s: i for i, s in enumerate(supplier_list)}
    supplier_set = set(supplier_to_idx)
    n_lots = len(train_df)
    n_sups = len(supplier_list)

    G = nx.Graph()
    for i in range(n_lots):
        G.add_node(f"lot_{i}")
    for j in range(n_sups):
        G.add_node(f"sup_{j}")

    n_edges = 0
    for i, participants in enumerate(train_df["participating_suppliers"]):
        if participants is None:
            continue
        for s in participants:
            s_str = str(s)
            if s_str in supplier_set:
                G.add_edge(f"lot_{i}", f"sup_{supplier_to_idx[s_str]}")
                n_edges += 1

    print(f"  Lot nodes: {n_lots:,}")
    print(f"  Supplier nodes: {n_sups:,}")
    print(f"  Participation edges: {n_edges:,}")

    return {
        "G": G,
        "node_types": ["lot", "sup"],
        "n_nodes": {"lot": n_lots, "sup": n_sups},
        "id_mappings": {"sup": supplier_to_idx},
        "pair_types": [("lot", "sup")],
    }


def build_supplier_buyer_graph(train_df, supplier_list, config):
    """Bipartite supplier <-> buyer (cd_uge) graph.

    Nodes: ``sup_<supplier_idx>``, ``buyer_<buyer_idx>``.
    Edges: one per unique (supplier, cd_uge) co-occurrence in training.
    Lots are NOT in the graph; lot metadata is fed to the classifier in stage 2.
    """
    supplier_to_idx = {s: i for i, s in enumerate(supplier_list)}
    supplier_set = set(supplier_to_idx)

    buyer_ids = sorted({str(b) for b in train_df["cd_uge"]})
    buyer_to_idx = {b: i for i, b in enumerate(buyer_ids)}
    n_sups = len(supplier_list)
    n_buyers = len(buyer_ids)

    G = nx.Graph()
    for j in range(n_sups):
        G.add_node(f"sup_{j}")
    for k in range(n_buyers):
        G.add_node(f"buyer_{k}")

    edge_set = set()
    for participants, buyer in zip(train_df["participating_suppliers"], train_df["cd_uge"]):
        if participants is None:
            continue
        b_idx = buyer_to_idx[str(buyer)]
        for s in participants:
            s_str = str(s)
            if s_str in supplier_set:
                s_idx = supplier_to_idx[s_str]
                key = (s_idx, b_idx)
                if key not in edge_set:
                    G.add_edge(f"sup_{s_idx}", f"buyer_{b_idx}")
                    edge_set.add(key)

    print(f"  Supplier nodes: {n_sups:,}")
    print(f"  Buyer nodes: {n_buyers:,}")
    print(f"  Supplier-buyer edges: {len(edge_set):,}")

    return {
        "G": G,
        "node_types": ["sup", "buyer"],
        "n_nodes": {"sup": n_sups, "buyer": n_buyers},
        "id_mappings": {"sup": supplier_to_idx, "buyer": buyer_to_idx},
        "pair_types": [("sup", "buyer")],
    }


# ============================================================
# WALK GENERATION (generic, works on any prefixed networkx graph)
# ============================================================
def _deepwalk_step(G, current, rng):
    neighbors = list(G.neighbors(current))
    if not neighbors:
        return None
    return neighbors[rng.integers(len(neighbors))]


def _node2vec_step(G, prev, current, p, q, rng):
    neighbors = list(G.neighbors(current))
    if not neighbors:
        return None

    prev_neighbors = set(G.neighbors(prev)) if prev is not None else set()
    weights = []
    for nbr in neighbors:
        if nbr == prev:
            weights.append(1.0 / p)
        elif nbr in prev_neighbors:
            weights.append(1.0)
        else:
            weights.append(1.0 / q)

    weights = np.array(weights)
    weights /= weights.sum()
    return neighbors[rng.choice(len(neighbors), p=weights)]


def generate_walks(G, config):
    """Generate random walks. Walk method controlled by config['walk_method']."""
    walk_method = config.get("walk_method", "deepwalk")
    walk_length = config.get("wk_walk_length", 20)
    num_walks = config.get("wk_num_walks", 10)
    p = config.get("wk_p", 1.0)
    q = config.get("wk_q", 1.0)
    seed = config.get("seed", 42)
    rng = np.random.default_rng(seed)

    nodes = list(G.nodes())
    walks = []
    for _ in range(num_walks):
        rng.shuffle(nodes)
        for start_node in nodes:
            if G.degree(start_node) == 0:
                continue
            walk = [start_node]
            prev = None
            current = start_node
            for _ in range(walk_length - 1):
                if walk_method == "node2vec":
                    next_node = _node2vec_step(G, prev, current, p, q, rng)
                else:
                    next_node = _deepwalk_step(G, current, rng)
                if next_node is None:
                    break
                walk.append(next_node)
                prev = current
                current = next_node
            walks.append(walk)

    print(f"  Walk method: {walk_method}" +
          (f" (p={p}, q={q})" if walk_method == "node2vec" else ""))
    print(f"  Generated {len(walks):,} walks (length={walk_length}, per_node={num_walks})")
    return walks


# ============================================================
# CO-OCCURRENCE PAIR EXTRACTION
# ============================================================
def _parse_node(node):
    idx_pos = node.rfind("_")
    return node[:idx_pos], int(node[idx_pos + 1:])


def extract_cooccurrence_pairs(walks, graph_data, config):
    """Extract typed co-occurrence pairs within a context window.

    Only pair-types listed in ``graph_data['pair_types']`` are kept.
    Returns dict ``{(type_a, type_b): np.ndarray (n_pairs, 2)}`` with
    type-a indices in column 0 and type-b indices in column 1.
    """
    context_size = config.get("wk_context_size", 5)
    pair_types = graph_data["pair_types"]

    canonical = {}
    for a, b in pair_types:
        canonical[(a, b)] = (a, b)
        canonical[(b, a)] = (a, b)

    acc = {(a, b): ([], []) for (a, b) in pair_types}

    for walk in walks:
        parsed = [_parse_node(n) for n in walk]
        for i in range(len(walk)):
            ta, ia = parsed[i]
            start = max(0, i - context_size)
            end = min(len(walk), i + context_size + 1)
            for j in range(start, end):
                if j == i:
                    continue
                tb, ib = parsed[j]
                canon = canonical.get((ta, tb))
                if canon is None:
                    continue
                if (ta, tb) == canon:
                    acc[canon][0].append(ia)
                    acc[canon][1].append(ib)
                else:
                    acc[canon][0].append(ib)
                    acc[canon][1].append(ia)

    pairs_by_type = {}
    print(f"  Context size: {context_size}")
    for (a, b), (col_a, col_b) in acc.items():
        if col_a:
            arr = np.column_stack([col_a, col_b]).astype(np.int64)
        else:
            arr = np.empty((0, 2), dtype=np.int64)
        pairs_by_type[(a, b)] = arr
        print(f"  ({a}, {b}) co-occurrence pairs: {len(arr):,}")
    return pairs_by_type


# ============================================================
# SKIP-GRAM EMBEDDING TRAINING (stage 1)
# ============================================================
def train_node_embeddings(pairs_by_type, graph_data, config):
    """Skip-gram with negative sampling, jointly across all type pairs.

    Returns dict ``{node_type: nn.Embedding}``. Embeddings for types that never
    appear in any pair are left at xavier init (still returned, never updated).
    """
    torch.manual_seed(config.get("seed", 42))

    embed_dim = config.get("wk_embedding_dim", 128)
    lr = config.get("wk_lr", 0.01)
    epochs = config.get("wk_epochs", 10)
    batch_size = config.get("wk_batch_size", 1024)
    num_negatives = config.get("wk_num_negatives", 5)

    embeddings = {}
    for ntype, n in graph_data["n_nodes"].items():
        emb = nn.Embedding(n, embed_dim)
        nn.init.xavier_uniform_(emb.weight)
        embeddings[ntype] = emb

    params = []
    for emb in embeddings.values():
        params.extend(emb.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(config.get("seed", 42))

    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0

        for (type_a, type_b), pairs in pairs_by_type.items():
            n_pairs = len(pairs)
            if n_pairs == 0:
                continue
            n_b = graph_data["n_nodes"][type_b]
            emb_a = embeddings[type_a]
            emb_b = embeddings[type_b]

            perm = rng.permutation(n_pairs)
            for start in range(0, n_pairs, batch_size):
                batch_idx = perm[start:start + batch_size]
                batch_a = torch.tensor(pairs[batch_idx, 0], dtype=torch.long)
                batch_b = torch.tensor(pairs[batch_idx, 1], dtype=torch.long)
                actual_batch = len(batch_idx)

                optimizer.zero_grad()
                a_vecs = emb_a(batch_a)
                pos_b_vecs = emb_b(batch_b)
                pos_scores = (a_vecs * pos_b_vecs).sum(dim=1)

                neg_idxs = torch.tensor(
                    rng.integers(0, n_b, size=(actual_batch, num_negatives)),
                    dtype=torch.long,
                )
                neg_b_vecs = emb_b(neg_idxs)
                neg_scores = (a_vecs.unsqueeze(1) * neg_b_vecs).sum(dim=2)

                pos_loss = -F.logsigmoid(pos_scores).mean()
                neg_loss = -F.logsigmoid(-neg_scores).mean()
                loss = pos_loss + neg_loss

                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch == 0:
            print(f"  Embedding epoch {epoch+1:3d}/{epochs}  loss={avg_loss:.4f}")

    return embeddings


# ============================================================
# MLP CLASSIFIER (stage 2, pluggable)
# ============================================================
class EdgeMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout=0.0):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _build_pair_features(lot_meta_emb, sup_emb, buyer_emb=None):
    """Concat features for an (lot, supplier) pair: [lot, sup, lot*sup, buyer?, lot*buyer?]."""
    parts = [lot_meta_emb, sup_emb, lot_meta_emb * sup_emb]
    if buyer_emb is not None:
        parts.append(buyer_emb)
        parts.append(lot_meta_emb * buyer_emb)
    return torch.cat(parts, dim=-1)


def _lookup_buyer_indices(df, buyer_to_idx):
    """Return (idx_tensor, mask_tensor). Unseen buyers map to idx 0 with mask=False."""
    idxs = []
    mask = []
    for b in df["cd_uge"]:
        b_str = str(b)
        if b_str in buyer_to_idx:
            idxs.append(buyer_to_idx[b_str])
            mask.append(True)
        else:
            idxs.append(0)
            mask.append(False)
    return torch.tensor(idxs, dtype=torch.long), torch.tensor(mask, dtype=torch.bool)


def train_mlp_classifier(embeddings, graph_data, train_df, y_train,
                         feature_data, supplier_list, config):
    """Train an MLP that scores (lot, supplier) pairs from lot metadata + graph embeddings.

    Graph embeddings are FROZEN here (already learned in stage 1). The auction encoder
    and the MLP are the trainable parameters.
    """
    torch.manual_seed(config.get("seed", 42))

    embed_dim = config.get("wk_embedding_dim", 128)
    cat_embed_dim = config.get("wk_categorical_embedding_dim", 16)
    lr = config.get("wk_clf_lr", 0.001)
    epochs = config.get("wk_clf_epochs", 20)
    batch_size = config.get("wk_clf_batch_size", 1024)
    hidden_dims = config.get("wk_clf_hidden_dims", [256, 128])
    dropout = config.get("wk_clf_dropout", 0.0)
    neg_ratio = config.get("wk_neg_sampling_ratio", 1.0)

    has_buyer = "buyer" in graph_data["node_types"]

    auction_encoder = AuctionFeatureEncoder(
        feature_data["cat_vocab_sizes"],
        feature_data["n_numeric"],
        cat_embed_dim,
        embed_dim,
    )

    input_dim = 3 * embed_dim + (2 * embed_dim if has_buyer else 0)
    mlp = EdgeMLP(input_dim, hidden_dims, dropout=dropout)

    sup_emb = embeddings["sup"]
    sup_emb.weight.requires_grad = False
    buyer_emb = None
    if has_buyer:
        buyer_emb = embeddings["buyer"]
        buyer_emb.weight.requires_grad = False

    params = list(auction_encoder.parameters()) + list(mlp.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)

    cat_train = {col: feature_data["cat_train"][col] for col in feature_data["cat_columns"]}
    num_train = feature_data["num_train"]

    if has_buyer:
        buyer_idx_train, _ = _lookup_buyer_indices(train_df, graph_data["id_mappings"]["buyer"])

    y_train_coo = y_train.tocoo()
    pos_lot_idx = y_train_coo.row.astype(np.int64)
    pos_sup_idx = y_train_coo.col.astype(np.int64)
    n_pos = len(pos_lot_idx)
    n_neg = int(n_pos * neg_ratio)
    n_lots, n_sups = y_train.shape

    rng = np.random.default_rng(config.get("seed", 42))
    auction_encoder.train()
    mlp.train()

    for epoch in range(epochs):
        neg_lot_idx = rng.integers(0, n_lots, size=n_neg)
        neg_sup_idx = rng.integers(0, n_sups, size=n_neg)

        all_lot = np.concatenate([pos_lot_idx, neg_lot_idx])
        all_sup = np.concatenate([pos_sup_idx, neg_sup_idx])
        all_y = np.concatenate([
            np.ones(n_pos, dtype=np.float32),
            np.zeros(n_neg, dtype=np.float32),
        ])

        perm = rng.permutation(len(all_lot))
        all_lot = all_lot[perm]
        all_sup = all_sup[perm]
        all_y = all_y[perm]

        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, len(all_lot), batch_size):
            batch_lot = torch.tensor(all_lot[start:start + batch_size], dtype=torch.long)
            batch_sup = torch.tensor(all_sup[start:start + batch_size], dtype=torch.long)
            batch_y = torch.tensor(all_y[start:start + batch_size], dtype=torch.float32)

            cat_batch = {col: cat_train[col][batch_lot] for col in cat_train}
            num_batch = num_train[batch_lot] if num_train is not None else None
            lot_meta = auction_encoder(cat_batch, num_batch)

            sup_vec = sup_emb(batch_sup)

            if has_buyer:
                buyer_vec = buyer_emb(buyer_idx_train[batch_lot])
            else:
                buyer_vec = None

            x = _build_pair_features(lot_meta, sup_vec, buyer_vec)

            optimizer.zero_grad()
            logits = mlp(x)
            loss = F.binary_cross_entropy_with_logits(logits, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch == 0:
            print(f"  Classifier epoch {epoch+1:3d}/{epochs}  loss={avg_loss:.4f}")

    return {
        "auction_encoder": auction_encoder,
        "mlp": mlp,
        "embeddings": embeddings,
        "graph_data": graph_data,
    }


# ============================================================
# PREDICTION
# ============================================================
def predict_mlp_classifier(model, test_df, feature_data, supplier_list, config, output_dir=None):
    """Score every (test_lot, supplier) pair and apply prediction strategy."""
    auction_encoder = model["auction_encoder"]
    mlp = model["mlp"]
    embeddings = model["embeddings"]
    graph_data = model["graph_data"]
    has_buyer = "buyer" in graph_data["node_types"]

    auction_encoder.eval()
    mlp.eval()

    cat_test = {col: feature_data["cat_test"][col] for col in feature_data["cat_columns"]}
    num_test = feature_data["num_test"]
    n_test = cat_test[feature_data["cat_columns"][0]].shape[0]
    n_sups = len(supplier_list)

    chunk_size = config.get("wk_predict_chunk_size", 256)

    with torch.no_grad():
        lot_meta_all = auction_encoder(cat_test, num_test)  # (n_test, D)
        sup_vec_all = embeddings["sup"].weight  # (n_sups, D)

        if has_buyer:
            buyer_table = embeddings["buyer"]
            buyer_idx, mask = _lookup_buyer_indices(test_df, graph_data["id_mappings"]["buyer"])
            buyer_vec_all = buyer_table(buyer_idx).clone()
            mean_buyer = buyer_table.weight.mean(dim=0)
            buyer_vec_all[~mask] = mean_buyer

        scores = torch.zeros(n_test, n_sups)
        for i_start in range(0, n_test, chunk_size):
            i_end = min(i_start + chunk_size, n_test)
            bsz = i_end - i_start

            lot_meta = lot_meta_all[i_start:i_end]
            lot_exp = lot_meta.unsqueeze(1).expand(-1, n_sups, -1).reshape(bsz * n_sups, -1)
            sup_exp = sup_vec_all.unsqueeze(0).expand(bsz, -1, -1).reshape(bsz * n_sups, -1)

            if has_buyer:
                buyer_vec = buyer_vec_all[i_start:i_end]
                buyer_exp = buyer_vec.unsqueeze(1).expand(-1, n_sups, -1).reshape(bsz * n_sups, -1)
            else:
                buyer_exp = None

            x = _build_pair_features(lot_exp, sup_exp, buyer_exp)
            chunk_scores = mlp(x).reshape(bsz, n_sups)
            scores[i_start:i_end] = chunk_scores

    print(f"  Test lots: {n_test:,}")
    y_pred = apply_prediction_strategy(scores, config, output_dir=output_dir)
    return y_pred


# ============================================================
# SAVE
# ============================================================
def save_walk_embedding(model, y_pred, y_train, y_test, supplier_list, encoders,
                        results, timings, config, metadata=None, output_dir=None):
    """Save shared outputs + a .pt checkpoint with encoder, MLP, and embeddings."""
    timestamp = save_common_outputs(y_pred, y_train, y_test, supplier_list, encoders,
                                    results, timings, config, metadata=metadata, output_dir=output_dir)
    payload = {
        "auction_encoder": model["auction_encoder"].state_dict(),
        "mlp": model["mlp"].state_dict(),
        "embeddings": {
            ntype: emb.state_dict() for ntype, emb in model["embeddings"].items()
        },
        "node_types": model["graph_data"]["node_types"],
        "n_nodes": model["graph_data"]["n_nodes"],
    }
    current_output_dir = output_dir or OUTPUT_DIR
    model_path = os.path.join(current_output_dir, f"walk_embedding_model_{timestamp}.pt")
    os.makedirs(current_output_dir, exist_ok=True)
    torch.save(payload, model_path)
    print(f"  Model saved: {model_path}")


# ============================================================
# PIPELINE ORCHESTRATION
# ============================================================
def run_walk_embedding_pipeline_from_dataframes(
    train_df, test_df, config, graph_fn, train_fn, predict_fn, save_fn, metadata=None,output_dir=None
):
    """Two-stage pipeline from pre-loaded DataFrames:
      Stage 1 (graph -> embeddings): graph_fn -> walks -> co-occurrence pairs -> skip-gram
      Stage 2 (embeddings + lot metadata -> classifier): train_fn -> predict_fn -> score
    """
    timings = {}
    pipeline_start = time.time()
    print("=" * 60)

    t = time.time()
    print("\nBuilding label set...")
    supplier_list = get_supplier_list(train_df, config)
    print("\nBuilding labels...")
    y_train = build_labels(train_df, supplier_list)
    y_test = build_labels(test_df, supplier_list)
    print(f"  Train label matrix: {y_train.shape}  (nnz: {y_train.nnz:,})")
    print(f"  Test label matrix:  {y_test.shape}  (nnz: {y_test.nnz:,})")
    timings["build_labels"] = time.time() - t

    t = time.time()
    print("\nEncoding auction features...")
    feature_data = encode_auction_features(train_df, test_df, config)
    timings["encode_features"] = time.time() - t

    t = time.time()
    print("\nBuilding graph...")
    graph_data = graph_fn(train_df, supplier_list, config)
    timings["build_graph"] = time.time() - t

    t = time.time()
    print("\nGenerating walks...")
    walks = generate_walks(graph_data["G"], config)
    timings["generate_walks"] = time.time() - t

    t = time.time()
    print("\nExtracting co-occurrence pairs...")
    pairs_by_type = extract_cooccurrence_pairs(walks, graph_data, config)
    timings["extract_pairs"] = time.time() - t

    t = time.time()
    print("\nTraining graph embeddings...")
    embeddings = train_node_embeddings(pairs_by_type, graph_data, config)
    timings["train_embeddings"] = time.time() - t

    t = time.time()
    print("\nTraining classifier...")
    model = train_fn(embeddings, graph_data, train_df, y_train,
                     feature_data, supplier_list, config)
    timings["train_classifier"] = time.time() - t

    t = time.time()
    print("\nPredicting...")
    y_pred = predict_fn(model, test_df, feature_data, supplier_list, config, output_dir=output_dir)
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
    save_fn(model, y_pred, y_train, y_test, supplier_list, feature_data["encoders"],
            results, timings, config, metadata=metadata, output_dir=output_dir)

    return model, results


def run_walk_embedding_pipeline(config, graph_fn, train_fn, predict_fn, save_fn, metadata=None):
    """Full walk embedding pipeline: load → build graph → embed → classify → predict → score."""
    print("=" * 60)
    print("Loading data...")
    train_df, test_df = load_data(config)
    return run_walk_embedding_pipeline_from_dataframes(
        train_df, test_df, config, graph_fn, train_fn, predict_fn, save_fn, metadata=metadata,
    )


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
    "limit_potential_suppliers_to_top_x": 100,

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

    # Stage 1: walk + skip-gram embeddings
    "walk_method": "deepwalk",        # "deepwalk" or "node2vec"
    "wk_walk_length": 20,
    "wk_num_walks": 10,
    "wk_context_size": 5,
    "wk_p": 1.0,
    "wk_q": 1.0,
    "wk_embedding_dim": 128,
    "wk_lr": 0.01,
    "wk_epochs": 10,
    "wk_batch_size": 1024,
    "wk_num_negatives": 5,

    # Stage 2: MLP classifier
    "wk_categorical_embedding_dim": 16,
    "wk_clf_hidden_dims": [256, 128],
    "wk_clf_lr": 0.001,
    "wk_clf_epochs": 20,
    "wk_clf_batch_size": 1024,
    "wk_clf_dropout": 0.0,
    "wk_neg_sampling_ratio": 1.0,
    "wk_predict_chunk_size": 256,

    # Prediction
    "prediction_strategy": "top_k",
    "top_k": 10,
    "threshold": 0.5,
    "seed": 42,
}


if __name__ == "__main__":
    run_walk_embedding_pipeline(
        CONFIG,
        graph_fn=build_lot_supplier_graph,
        train_fn=train_mlp_classifier,
        predict_fn=predict_mlp_classifier,
        save_fn=save_walk_embedding,
    )
