import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import SAGEConv
except Exception as e:
    raise ImportError(
        "torch_geometric is required for M9_GAE"
        "Install PyG matching your torch version"
    ) from e


class GraphSAGEEncoder(nn.Module):
    """
    Simple 2-layer GraphSAGE encoder
    If no node features exist, you can use learnable embeddings as x
    """
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.2):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class DotProductDecoder(nn.Module):
    """Dot-product decoder for link prediction"""
    def forward(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        logits = (z[src] * z[dst]).sum(dim=-1)
        return logits


class GAE(nn.Module):
    """
    minimal Graph AutoEncoder:
    z = encoder(x, edge_index_train)
    p(edge) = sigmoid(decoder(z, edge))
    """
    def __init__(self, encoder: nn.Module, decoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    def decode_logits(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.decoder(z, edge_index)
