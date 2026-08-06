"""Fixed adduct-aware molecular graph neural network baseline."""

import torch
from torch import nn
from torch_geometric.nn import GINEConv, global_add_pool, global_max_pool, global_mean_pool


class MolecularGNN(nn.Module):
    """Four residual GINE layers and a 512→256→1 regression head."""

    HIDDEN_DIM = 256
    NUM_LAYERS = 4
    DROPOUT = 0.10

    def __init__(self, node_feature_dim: int, bond_feature_dim: int, adduct_dim: int):
        super().__init__()
        self.node_encoder = nn.Linear(node_feature_dim, self.HIDDEN_DIM)
        self.convolutions = nn.ModuleList()
        self.normalizations = nn.ModuleList()
        for _ in range(self.NUM_LAYERS):
            message_mlp = nn.Sequential(
                nn.Linear(self.HIDDEN_DIM, self.HIDDEN_DIM),
                nn.ReLU(),
                nn.Linear(self.HIDDEN_DIM, self.HIDDEN_DIM),
            )
            self.convolutions.append(GINEConv(message_mlp, edge_dim=bond_feature_dim))
            self.normalizations.append(nn.BatchNorm1d(self.HIDDEN_DIM))

        # The original categorical one-hot representation conditions every
        # message-passing layer and is also retained by the regression head.
        self.adduct_to_hidden = nn.Linear(adduct_dim, self.HIDDEN_DIM)
        self.dropout = nn.Dropout(self.DROPOUT)
        self.head_input = nn.Linear(self.HIDDEN_DIM * 3 + adduct_dim, 512)
        self.head_hidden = nn.Linear(512, 256)
        self.head_output = nn.Linear(256, 1)
        self._initialize_regression_head()

    def _initialize_regression_head(self) -> None:
        nn.init.xavier_uniform_(self.adduct_to_hidden.weight)
        nn.init.zeros_(self.adduct_to_hidden.bias)
        nn.init.xavier_uniform_(self.head_input.weight)
        nn.init.zeros_(self.head_input.bias)
        nn.init.kaiming_normal_(self.head_hidden.weight, nonlinearity="relu")
        nn.init.zeros_(self.head_hidden.bias)
        nn.init.xavier_uniform_(self.head_output.weight)
        nn.init.zeros_(self.head_output.bias)

    def forward(self, batch):
        x = self.node_encoder(batch.x)
        adduct_update = self.adduct_to_hidden(batch.adduct_features)[batch.batch]
        for convolution, normalization in zip(self.convolutions, self.normalizations):
            update = convolution(x, batch.edge_index, batch.edge_attr) + adduct_update
            x = x + self.dropout(torch.relu(normalization(update)))

        pooled = torch.cat(
            [
                global_add_pool(x, batch.batch),
                global_mean_pool(x, batch.batch),
                global_max_pool(x, batch.batch),
            ],
            dim=1,
        )
        features = torch.cat([pooled, batch.adduct_features], dim=1)
        x = torch.relu(self.head_input(features))
        x = torch.relu(self.head_hidden(x))
        return self.head_output(x).squeeze(-1)
