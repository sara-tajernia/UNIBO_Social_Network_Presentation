"""Paths and small helpers shared by all the scripts."""
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MANUAL = ROOT / "data" / "manual"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"
GEPHI = ROOT / "gephi"
for folder in (PROCESSED, RESULTS, FIGURES, GEPHI):
    folder.mkdir(parents=True, exist_ok=True)

SEASONS = range(1, 9)
SEED = 2026
# The two ways of defining a tie that the report compares.
KINDS = {"interaction": "Interaction network", "scene": "Scene network"}


def load_edges(kind, season):
    return pd.read_csv(PROCESSED / f"{kind}_edges.csv").query("season == @season")


def load_network(kind, season, weight="weight"):
    """Undirected weighted network of one season."""
    edges = load_edges(kind, season)
    graph = nx.Graph(kind=kind, season=season)
    for row in edges.itertuples(index=False):
        w = getattr(row, weight)
        graph.add_edge(row.source, row.target, weight=float(w), distance=1 / float(w))
    return graph


def attributes():
    table = pd.read_csv(MANUAL / "character_attributes.csv").set_index("name")
    return table.where(table.notna(), None)


def largest_component(graph):
    return graph.subgraph(max(nx.connected_components(graph), key=len)).copy()


def compactness(graph):
    """Mean of 1/d(i,j) over all pairs, with 0 for pairs that cannot reach each other."""
    return nx.global_efficiency(graph)


def permutation_p(observed, null, two_sided=False):
    """Share of random values at least as extreme as the observed one."""
    null = np.asarray(null, float)
    if two_sided:
        return (1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (1 + len(null))
    return (1 + np.sum(null >= observed - 1e-12)) / (1 + len(null))
