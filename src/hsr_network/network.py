"""Build a city graph from an ordered sequence of stops for each service."""

import re
from collections import defaultdict
from itertools import pairwise

import networkx as nx

STATION = re.compile(r"(.*?)(dongzhan|nanzhan|beizhan|xizhan|zhan)$")


def build_graph(rows):
    """Rows for the same train must be in stop order. Interleaving trains is fine."""
    graph = nx.Graph()
    routes = defaultdict(list)
    for index, row in enumerate(rows, 2):
        train = (row.get("train") or "").strip()
        city = (row.get("city") or "").strip()
        if not city:
            station = (row.get("id_EN") or "").strip()
            match = STATION.fullmatch(station)
            city = match.group(1) if match else station
        if not train or not city:
            raise ValueError(f"Row {index}: a service ID and city are required")
        routes[train].append(city)
        graph.add_node(city)

    for train, stops in routes.items():
        for u, v in pairwise(stops):
            if u == v:
                continue
            if not graph.has_edge(u, v):
                graph.add_edge(u, v, trains=set())
            graph[u][v]["trains"].add(train)
    return graph


def indicators(graph):
    if not graph:
        raise ValueError("The graph has no cities")
    degrees = [d for _, d in graph.degree()]
    return {
        "cities": len(graph),
        "links": graph.number_of_edges(),
        "components": nx.number_connected_components(graph),
        "mean_degree": sum(degrees) / len(graph),
        "mean_clustering": nx.average_clustering(graph),
        "transitivity": nx.transitivity(graph),
        "mean_path_length": nx.average_shortest_path_length(graph)
        if nx.is_connected(graph)
        else None,
    }


def sample():
    """Two dense groups with one intercity corridor."""
    routes = ["ABCA", "BDA", "CED", "EFGE", "FHE", "EGH"]
    return [{"train": str(i), "city": city} for i, path in enumerate(routes) for city in path]
