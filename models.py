import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv, GATv2Conv, GCNConv, GraphConv, SAGEConv,
    GraphNorm, global_mean_pool, global_max_pool, MessagePassing
)


class KANActivation(nn.Module):
    def __init__(self, num_features: int, init_std: float = 0.1):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(num_features, 4) * init_std)
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.weights, dim=-1)
        b1 = F.silu(x)
        b2 = torch.tanh(x)
        b3 = torch.sin(x)
        b4 = torch.exp(-0.5 * x * x)
        return (w[:, 0] * b1 + w[:, 1] * b2 + w[:, 2] * b3 + w[:, 3] * b4 + self.bias)


class AttentiveSAGEConv(MessagePassing):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = True):
        super().__init__(aggr='add')
        self.lin_self = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_neigh = nn.Linear(in_channels, out_channels, bias=False)
        self.att = nn.Linear(2 * in_channels, 1, bias=False)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_self.weight)
        nn.init.xavier_uniform_(self.lin_neigh.weight)
        nn.init.xavier_uniform_(self.att.weight)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        out = self.propagate(edge_index, x=x)
        out = self.lin_self(x) + out
        if self.bias is not None:
            out = out + self.bias
        return out

    def message(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        pair = torch.cat([x_i, x_j], dim=-1)
        alpha = torch.sigmoid(self.att(F.leaky_relu(pair, negative_slope=0.2)))
        self._alpha = alpha
        return alpha * self.lin_neigh(x_j)

    def aggregate(self, inputs: torch.Tensor, index: torch.Tensor, ptr=None, dim_size=None) -> torch.Tensor:
        agg = super().aggregate(inputs, index, ptr=ptr, dim_size=dim_size)
        alpha_sum = super().aggregate(self._alpha, index, ptr=ptr, dim_size=dim_size).clamp(min=1e-6)
        return agg / alpha_sum


gnn_layer_by_name = {
    "GCN": GCNConv,
    "GAT": GATConv,
    "GATv2": GATv2Conv,
    "GraphConv": GraphConv,
    "SAGE": SAGEConv,
    "AttentiveSAGE": AttentiveSAGEConv,
}


class GNNModel(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_hidden: int,
        c_out: int,
        num_layers: int = 3,
        layer_name: str = "AttentiveSAGE",
        dp_rate: float = 0.3,
        **kwargs
    ):
        super().__init__()
        gnn_layer_cls = gnn_layer_by_name[layer_name]
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.acts = nn.ModuleList()
        self.drops = nn.ModuleList()

        in_ch = c_in
        for _ in range(num_layers - 1):
            self.convs.append(gnn_layer_cls(in_channels=in_ch, out_channels=c_hidden, **kwargs))
            self.norms.append(GraphNorm(c_hidden))
            self.acts.append(KANActivation(c_hidden))
            self.drops.append(nn.Dropout(dp_rate))
            in_ch = c_hidden

        self.convs.append(gnn_layer_cls(in_channels=in_ch, out_channels=c_out, **kwargs))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.norms[i](x, batch)
            x = self.acts[i](x)
            x = self.drops[i](x)
        x = self.convs[-1](x, edge_index)
        return x


class GraphGNNModel(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_out: int,
        c_hidden: int = 64,
        num_layers: int = 3,
        layer_name: str = "AttentiveSAGE",
        dp_rate: float = 0.3,
        dp_rate_linear: float = 0.5,
        **kwargs
    ):
        super().__init__()
        self.gnn = GNNModel(
            c_in=c_in,
            c_hidden=c_hidden,
            c_out=c_hidden,
            num_layers=num_layers,
            layer_name=layer_name,
            dp_rate=dp_rate,
            **kwargs
        )
        pool_out = 2 * c_hidden
        self.head = nn.Sequential(
            nn.LayerNorm(pool_out),
            nn.Dropout(dp_rate_linear),
            nn.Linear(pool_out, c_hidden),
            KANActivation(c_hidden),
            nn.Dropout(dp_rate_linear / 2),
            nn.Linear(c_hidden, c_out),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch_idx: torch.Tensor) -> torch.Tensor:
        node_emb = self.gnn(x, edge_index, batch_idx)
        g_mean = global_mean_pool(node_emb, batch_idx)
        g_max = global_max_pool(node_emb, batch_idx)
        g = torch.cat([g_mean, g_max], dim=-1)
        return self.head(g)
