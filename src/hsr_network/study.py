"""Structural communities and held-out node-disruption estimates on city graphs."""

import csv
import math
import random

import networkx as nx
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import ndcg_score
from torch.nn import functional as F
from torch_geometric.nn import GCNConv

from .communities import GCN, convert_to_data, pair_loss
from .network import build_graph, indicators

DEFAULTS = {"clusters": 3, "hidden": 16, "limit_services": 0}


def arguments(p):
    p.add_argument("--clusters", type=int)
    p.add_argument("--hidden", type=int)
    p.add_argument(
        "--limit-services", type=int, help="First N unique service IDs, keeping all stops of each"
    )


def rows(path):
    if path is None:
        routes = [
            "ABCDA",
            "ADBEC",
            "EFGHI",
            "IGFH",
            "IJKLM",
            "MKJL",
            "MNOPQ",
            "QOMPN",
            "EIM",
            "CGK",
        ]
        return [{"train": str(i), "city": city} for i, route in enumerate(routes) for city in route]
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True, data_only=True)
        try:
            values = iter(book.active.values)
            keys = next(values)
            return [
                {k: str(v).strip() if v is not None else "" for k, v in zip(keys, row)}
                for row in values
                if any(row)
            ]
        finally:
            book.close()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def loss_of_connectivity(graph):
    """Share of previously connected survivor pairs disconnected by node removal."""
    denom = sum(math.comb(len(cc), 2) for cc in nx.connected_components(graph))
    scores = {v: 0.0 for v in graph}
    for cc in nx.connected_components(graph):
        sub = graph.subgraph(cc).copy()
        for node in nx.articulation_points(sub):
            remaining = sub.copy()
            remaining.remove_node(node)
            after = sum(math.comb(len(c), 2) for c in nx.connected_components(remaining))
            lost = math.comb(len(cc) - 1, 2) - after
            scores[node] = lost / max(1, denom - (len(cc) - 1))
    return scores


class ImpactGCN(torch.nn.Module):
    """Scalar regression head for one measured outcome per city."""

    def __init__(self, width):
        super().__init__()
        self.a = GCNConv(4, width)
        self.b = GCNConv(width, 1)

    def forward(self, data):
        h = F.relu(self.a(data["x"], data["edge_index"]))
        return torch.sigmoid(self.b(h, data["edge_index"])).flatten()


def prepare(path, c, seed):
    observations = rows(path)
    if c["limit_services"]:
        keys = list(dict.fromkeys(x["train"] for x in observations))
        keep = set(keys[: c["limit_services"]])
        observations = [x for x in observations if x["train"] in keep]
    graph = build_graph(observations)
    if (
        len(graph) < 5
        or not graph.size()
        or not 2 <= c["clusters"] < len(graph)
        or c["limit_services"] < 0
    ):
        raise ValueError("Check network size and cluster count")
    features = convert_to_data(graph)
    scores = loss_of_connectivity(graph)
    order = list(range(len(graph)))
    random.Random(seed).shuffle(order)
    k = max(2, len(order) // 4)
    return dict(
        graph=graph,
        data=features,
        y=torch.tensor([scores[n] for n in graph]),
        test=order[:k],
        train=order[k:],
    )


def train(d, c, seed):
    graph = d["graph"]
    z = GCN(4, c["hidden"])
    impact = ImpactGCN(c["hidden"])
    opt = torch.optim.Adam([*z.parameters(), *impact.parameters()], lr=0.01)
    history = []
    for i in range(c["epochs"]):
        opt.zero_grad()
        h = z(d["data"])
        community_loss = pair_loss(h, d["data"]["edge_index"], len(graph))
        reg = F.mse_loss(impact(d["data"])[d["train"]], d["y"][d["train"]])
        (community_loss + reg).backward()
        opt.step()
        history.append(
            {"epoch": i + 1, "pair_loss": community_loss.item(), "regression_mse": reg.item()}
        )
    z.eval()
    with torch.no_grad():
        state = {"encoder": z.state_dict(), "regressor": impact.state_dict()}
        for name, x in [("gcn", z(d["data"])), ("features", d["data"]["x"])]:
            km = KMeans(n_clusters=c["clusters"], random_state=seed, n_init=10).fit(x.numpy())
            state[name] = torch.from_numpy(km.cluster_centers_)
    return state, history


@torch.no_grad()
def evaluate(d, state, c, seed):
    g = d["graph"]
    model = GCN(4, c["hidden"])
    model.load_state_dict(state["encoder"])
    model.eval()
    head = ImpactGCN(c["hidden"])
    head.load_state_dict(state["regressor"])
    head.eval()
    metrics = {}
    partitions = {}
    for name, x in [("gcn", model(d["data"])), ("features", d["data"]["x"])]:
        idx = torch.cdist(x, state[name]).argmin(dim=1).tolist()
        groups = [{v for v, j in zip(g, idx) if j == k} for k in sorted(set(idx))]
        metrics[name + "_modularity"] = float(nx.community.modularity(g, groups))
        partitions[name] = idx
    test = d["test"]
    truth = d["y"][test]
    pred = head(d["data"])[test]
    mean = d["y"][d["train"]].mean()
    metrics.update(
        impact_mae=float((truth - pred).abs().mean()),
        mean_control_mae=float((truth - mean).abs().mean()),
    )
    if truth.sum() > 0:
        for name, x in [("impact", pred), ("degree", d["data"]["x"][test, 2])]:
            metrics[name + "_ndcg"] = float(
                ndcg_score(truth[None].numpy(), x[None].numpy(), k=min(10, len(test)))
            )
    else:
        # No ranking information in an all-zero label set.
        metrics.update(impact_ndcg=0.0, degree_ndcg=0.0)
    return dict(
        metrics=metrics,
        graph=indicators(g),
        nodes=list(g),
        partitions=partitions,
        rich_club={str(k): v for k, v in nx.rich_club_coefficient(g, normalized=False).items()},
        test_indices=test,
        impact_observed=truth.tolist(),
        impact_predicted=pred.tolist(),
        nonzero_test_targets=int((truth > 0).sum()),
    )
