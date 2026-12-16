"""City embeddings from betweenness, closeness, degree and triangle clustering."""

import networkx as nx
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from torch_geometric.nn import GCNConv


class GCN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)  # 保持隐藏层维度不变

    def forward(self, data):
        x, edge_index = data["x"], data["edge_index"]
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)  # 输出层不再使用 softmax，直接输出节点表示
        return x


def convert_to_data(G):
    # Calculate network metrics
    bet_centrality = nx.betweenness_centrality(G)
    close_centrality = nx.closeness_centrality(G)
    deg_centrality = nx.degree_centrality(G)
    clustering_coef = nx.clustering(G)

    # Construct node features
    node_features = []
    for node_id in G.nodes:
        features = [
            bet_centrality[node_id],
            close_centrality[node_id],
            deg_centrality[node_id],
            clustering_coef[node_id],
        ]
        node_features.append(features)
    node_features = torch.tensor(node_features, dtype=torch.float)

    # Construct edge index
    node_id_to_index = {node_id: i for i, node_id in enumerate(G.nodes())}
    edge_index = (
        torch.tensor(
            [[node_id_to_index[u], node_id_to_index[v]] for u, v in G.to_directed().edges()],
            dtype=torch.long,
        )
        .reshape(-1, 2)
        .t()
        .contiguous()
    )

    # Construct data object
    data = {
        "x": node_features,
        "edge_index": edge_index,
    }
    return data


def pair_loss(output, edge_index, num_nodes):
    """Fraction of assignment similarity on non-edges, including the diagonal."""
    communities = F.softmax(output, dim=1)

    # 创建邻接矩阵
    adj = torch.zeros(num_nodes, num_nodes, device=output.device)
    adj[edge_index[0], edge_index[1]] = 1

    # 计算社区内和社区外的连接
    comm_matrix = torch.matmul(communities, communities.t())
    internal_edges = torch.sum(comm_matrix * adj)
    external_edges = torch.sum(comm_matrix * (1 - adj))

    return external_edges / (internal_edges + external_edges).clamp_min(1e-12)


def detect(graph, clusters=2, epochs=30, seed=42):
    """Train on graph structure only. Returns a community per city."""
    if not 1 < clusters <= len(graph) or epochs < 1 or not graph.number_of_edges():
        raise ValueError("Need at least one link, positive epochs and 2 <= clusters <= cities")
    torch.manual_seed(seed)
    data = convert_to_data(graph)
    net = GCN(4, 16)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    net.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = pair_loss(net(data), data["edge_index"], len(graph))
        loss.backward()
        optimizer.step()
    net.eval()
    with torch.no_grad(), threadpool_limits(limits=1):
        labels = KMeans(n_clusters=clusters, random_state=seed, n_init=10).fit_predict(
            net(data).numpy()
        )
    return dict(zip(graph.nodes, map(int, labels)))
