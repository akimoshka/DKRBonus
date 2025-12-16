import argparse
import os
import pickle
import random
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from model import GraphSAGEEncoder, DotProductDecoder, GAE

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_edge_index(edges: Any, device: torch.device) -> torch.Tensor:
    """
    Convert edges into shape [2, E] LongTensor.
    Accepts:
      - torch Tensor [2, E] or [E, 2]
      - numpy arrays
      - list of pairs
    """
    if edges is None:
        raise ValueError("Edges are None")

    if isinstance(edges, torch.Tensor):
        ei = edges.long()
    else:
        ei = torch.tensor(edges, dtype=torch.long)

    if ei.ndim != 2:
        raise ValueError(f"Edge array must be 2D, got shape {tuple(ei.shape)}")

    if ei.shape[0] == 2:
        return ei.to(device)
    if ei.shape[1] == 2:
        return ei.t().contiguous().to(device)

    raise ValueError(f"Edge array must be [2,E] or [E,2], got {tuple(ei.shape)}")


def edge_index_to_set(edge_index: torch.Tensor) -> set:
    ei = edge_index.detach().cpu().numpy()
    if ei.shape[0] != 2:
        raise ValueError("edge_index must be [2,E]")
    return set(zip(ei[0].tolist(), ei[1].tolist()))


def sample_negative_edges(
    num_nodes: int,
    num_samples: int,
    forbidden: Optional[set] = None,
    seed: int = 0,
) -> np.ndarray:
    """
    Sample negative edges (u,v) where u!=v and (u,v) not in forbidden.
    forbidden should contain tuples (u,v).
    """
    rng = np.random.default_rng(seed)
    neg = []
    tries = 0
    max_tries = max(1_000_000, num_samples * 50)

    if forbidden is None:
        forbidden = set()

    while len(neg) < num_samples and tries < max_tries:
        u = int(rng.integers(0, num_nodes))
        v = int(rng.integers(0, num_nodes))
        tries += 1
        if u == v:
            continue
        if (u, v) in forbidden:
            continue
        neg.append((u, v))

    if len(neg) < num_samples:
        raise RuntimeError(
            f"Could only sample {len(neg)}/{num_samples} negative edges. "
            "Graph might be extremely dense or forbidden set too large."
        )

    return np.array(neg, dtype=np.int64)


def filter_edge_index(ei: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    Keep only edges where both endpoints are in [0, num_nodes).
    """
    mask = (ei[0] < num_nodes) & (ei[1] < num_nodes) & (ei[0] >= 0) & (ei[1] >= 0)
    return ei[:, mask]

def load_pickle(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def infer_edges_from_object(obj: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    FutureOfAIviaAI SemanticGraph .pkl format (observed from your inspect):

    obj is a list of len=7:
      obj[0]: (E,3) int32  -> training graph edges with extra column (use [:,:2])
      obj[1]: (M,2) int32  -> candidate pairs for evaluation
      obj[2]: (M,)  int32  -> labels for candidate pairs (1=positive, 0=negative)
      obj[3..6]: ints      -> metadata (NOT reliable for num_nodes)

    Returns:
      train_edges (np.ndarray [E,2]),
      test_pairs  (np.ndarray [M,2]),
      test_labels (np.ndarray [M])
    """
    if not isinstance(obj, (list, tuple)) or len(obj) < 3:
        raise KeyError("Expected list/tuple dataset with at least 3 elements.")

    edges_train = obj[0]
    pairs = obj[1]
    labels = obj[2]

    if not (isinstance(edges_train, np.ndarray) and edges_train.ndim == 2 and edges_train.shape[1] >= 2):
        raise KeyError(
            f"obj[0] expected edge array (E,>=2), got {type(edges_train)} shape={getattr(edges_train,'shape',None)}"
        )

    if not (isinstance(pairs, np.ndarray) and pairs.ndim == 2 and pairs.shape[1] == 2):
        raise KeyError(
            f"obj[1] expected pair array (M,2), got {type(pairs)} shape={getattr(pairs,'shape',None)}"
        )

    if not (isinstance(labels, np.ndarray) and labels.ndim == 1 and labels.shape[0] == pairs.shape[0]):
        raise KeyError(
            f"obj[2] expected labels (M,), got {type(labels)} shape={getattr(labels,'shape',None)}"
        )

    return edges_train[:, :2], pairs, labels.astype(np.int64)


def infer_node_features(num_nodes: int, device: torch.device) -> torch.Tensor:
    """
    No explicit node features in this dataset -> learn embeddings.
    Return node indices [0..N-1] and use nn.Embedding during training.
    """
    return torch.arange(num_nodes, device=device, dtype=torch.long)


@dataclass
class TrainConfig:
    hidden_dim: int = 64
    out_dim: int = 64
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 30
    batch_edges: int = 200_000
    neg_ratio: int = 1
    seed: int = 42
    max_train_edges: int = 2_000_000

def compute_auc(model: GAE, z: torch.Tensor, pos_edges: torch.Tensor, neg_edges: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        pos_logits = model.decode_logits(z, pos_edges)
        neg_logits = model.decode_logits(z, neg_edges)

        y_true = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)]).cpu().numpy()
        y_score = torch.cat([pos_logits, neg_logits]).sigmoid().cpu().numpy()

    return float(roc_auc_score(y_true, y_score))


def train_gae(
    edge_index_train: torch.Tensor,
    pos_edge_index_test: torch.Tensor,
    neg_edge_index_test: torch.Tensor,
    x_or_idx: torch.Tensor,
    num_nodes: int,
    cfg: TrainConfig,
    device: torch.device,
) -> Dict[str, float]:
    uses_embedding = (x_or_idx.dtype == torch.long and x_or_idx.ndim == 1)
    if not uses_embedding:
        raise ValueError("Expected node indices (long) for embedding-based features.")

    emb = torch.nn.Embedding(num_nodes, cfg.hidden_dim).to(device)
    encoder = GraphSAGEEncoder(cfg.hidden_dim, cfg.hidden_dim, cfg.out_dim, dropout=cfg.dropout).to(device)
    model = GAE(encoder, DotProductDecoder()).to(device)

    optimizer = torch.optim.Adam(
        list(emb.parameters()) + list(encoder.parameters()),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    forbidden = edge_index_to_set(edge_index_train)
    forbidden |= edge_index_to_set(pos_edge_index_test)
    forbidden |= edge_index_to_set(neg_edge_index_test)

    pos_test = pos_edge_index_test
    neg_test = neg_edge_index_test

    pos_train = edge_index_train
    E = pos_train.size(1)

    best_auc = -1.0
    best_epoch = -1

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad()

        if E > cfg.batch_edges:
            idx = torch.randint(0, E, (cfg.batch_edges,), device=device)
            pos_batch = pos_train[:, idx]
        else:
            pos_batch = pos_train

        neg_batch_np = sample_negative_edges(
            num_nodes=num_nodes,
            num_samples=pos_batch.size(1) * cfg.neg_ratio,
            forbidden=forbidden,
            seed=cfg.seed + epoch,
        )
        neg_batch = to_edge_index(neg_batch_np, device)

        x = emb(x_or_idx)
        z = model.encode(x, edge_index_train)

        pos_logits = model.decode_logits(z, pos_batch)
        neg_logits = model.decode_logits(z, neg_batch)

        loss_pos = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
        loss_neg = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
        loss = loss_pos + loss_neg

        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            model.eval()
            with torch.no_grad():
                x_eval = emb(x_or_idx)
                z_eval = model.encode(x_eval, edge_index_train)
                auc = compute_auc(model, z_eval, pos_test, neg_test)

            if auc > best_auc:
                best_auc = auc
                best_epoch = epoch

            print(f"[Epoch {epoch:03d}] loss={loss.item():.4f}  AUC={auc:.4f}  best={best_auc:.4f}")

    return {
        "best_auc": float(best_auc),
        "best_epoch": float(best_epoch),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True, help="Path to one .pkl dataset file")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--out_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--batch_edges", type=int, default=200_000)
    parser.add_argument("--neg_ratio", type=int, default=1)
    parser.add_argument("--max_train_edges", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    obj = load_pickle(args.data_path)

    train_edges_raw, test_pairs_raw, test_labels_raw = infer_edges_from_object(obj)

    train_edges_raw = np.asarray(train_edges_raw)
    test_pairs_raw = np.asarray(test_pairs_raw)
    test_labels_raw = np.asarray(test_labels_raw).astype(np.int64)

    num_nodes = int(max(train_edges_raw.max(), test_pairs_raw.max())) + 1

    edge_index_train = to_edge_index(train_edges_raw, device)

    if edge_index_train.size(1) > args.max_train_edges:
        idx = torch.randint(0, edge_index_train.size(1), (args.max_train_edges,), device=device)
        edge_index_train = edge_index_train[:, idx]

    edge_index_train = filter_edge_index(edge_index_train, num_nodes)

    pos_pairs = test_pairs_raw[test_labels_raw == 1]
    neg_pairs = test_pairs_raw[test_labels_raw == 0]

    pos_edge_index_test = to_edge_index(pos_pairs, device)
    neg_edge_index_test = to_edge_index(neg_pairs, device)

    pos_edge_index_test = filter_edge_index(pos_edge_index_test, num_nodes)
    neg_edge_index_test = filter_edge_index(neg_edge_index_test, num_nodes)

    cfg = TrainConfig(
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        batch_edges=args.batch_edges,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
        max_train_edges=args.max_train_edges,
    )

    x_or_idx = infer_node_features(num_nodes=num_nodes, device=device)

    print(f"Loaded: {os.path.basename(args.data_path)}")
    print(f"num_nodes={num_nodes}")
    print(f"train_edges={edge_index_train.size(1)} (after subsample), test_pos={pos_edge_index_test.size(1)}, test_neg={neg_edge_index_test.size(1)}")
    print(f"device={device}")

    results = train_gae(
        edge_index_train=edge_index_train,
        pos_edge_index_test=pos_edge_index_test,
        neg_edge_index_test=neg_edge_index_test,
        x_or_idx=x_or_idx,
        num_nodes=num_nodes,
        cfg=cfg,
        device=device,
    )

    print("\n=== M9_GAE Results ===")
    print(f"Best AUC:   {results['best_auc']:.4f}")
    print(f"Best epoch: {int(results['best_epoch'])}")


if __name__ == "__main__":
    main()
