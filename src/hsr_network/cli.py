"""Analyze a timetable CSV or the built-in example."""

import argparse
import csv
import json
from pathlib import Path

from .communities import detect
from .network import build_graph, indicators, sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Ordered UTF-8 CSV of train,city stops")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--clusters", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.input:
        with args.input.open(encoding="utf-8-sig", newline="") as f:
            graph = build_graph(csv.DictReader(f))
    else:
        graph = build_graph(sample())
    report = indicators(graph)
    report["communities"] = detect(graph, args.clusters, args.epochs, args.seed)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
