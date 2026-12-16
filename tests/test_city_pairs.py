"""Cross-check the structural score with direct enumeration on small networks."""

from itertools import combinations
from pathlib import Path

import networkx as nx
import pytest

from hsr_network import study


def enumerate_losses(g, v):
    h = g.copy()
    h.remove_node(v)
    pairs = [(a, b) for a, b in combinations(h, 2) if nx.has_path(g, a, b)]
    return sum(not nx.has_path(h, a, b) for a, b in pairs) / max(1, len(pairs))


def test_six_city_example_and_disconnected_networks():
    graph = study.build_graph(
        study.rows(Path(__file__).resolve().parents[1] / "examples/stops.csv")
    )
    assert study.loss_of_connectivity(graph) == pytest.approx(
        dict(A=0, B=0, C=0.6, D=0.6, E=0, F=0)
    )
    for g in [
        graph,
        nx.disjoint_union(graph, nx.path_graph(3)),
        nx.empty_graph(4),
        nx.star_graph(6),
    ]:
        assert study.loss_of_connectivity(g) == pytest.approx(
            {v: enumerate_losses(g, v) for v in g}
        )
