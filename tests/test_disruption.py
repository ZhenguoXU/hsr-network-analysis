import networkx as nx
import torch

from hsr_network.study import DEFAULTS, loss_of_connectivity, prepare, train


def test_removal_excludes_deleted_endpoints():
    scores = loss_of_connectivity(nx.path_graph(4))
    assert scores[0] == 0 and scores[1] == 2 / 3
    assert not any(loss_of_connectivity(nx.cycle_graph(5)).values())


def test_held_out_impacts_cannot_change_training():
    c = dict(DEFAULTS, epochs=2)
    d = prepare(None, c, 19)
    torch.manual_seed(2)
    original, _ = train(d, c, 2)
    d["y"][d["test"]] = 17
    torch.manual_seed(2)
    other, _ = train(d, c, 2)
    for key, w in original["regressor"].items():
        torch.testing.assert_close(w, other["regressor"][key])
