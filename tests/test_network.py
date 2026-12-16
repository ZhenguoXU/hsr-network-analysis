import pytest

from hsr_network.communities import convert_to_data, detect
from hsr_network.network import build_graph, indicators, sample


def test_routes_do_not_connect_across_train_boundaries():
    rows = [{"train": t, "city": c} for t, c in zip("112211", "AABCCD")]
    graph = build_graph(rows)
    assert graph.number_of_edges() == 3
    assert not graph.has_edge("A", "B")
    assert graph["A"]["C"]["trains"] == {"1"}


def test_station_mapping_and_disconnected_graph():
    graph = build_graph(
        [
            dict(train="1", id_EN="Abeizhan"),
            dict(train="1", id_EN="Ananzhan"),
            dict(train="2", city="B"),
        ]
    )
    assert set(graph) == {"A", "B"}
    assert indicators(graph)["mean_path_length"] is None
    with pytest.raises(ValueError):
        build_graph([dict(train="", city="A")])


def test_gcn_input_and_partition():
    graph = build_graph(sample())
    data = convert_to_data(graph)
    assert data["x"].shape == (len(graph), 4)
    assert data["edge_index"].size(1) == 2 * graph.number_of_edges()
    assert detect(graph, epochs=2).keys() == graph.nodes.keys()
