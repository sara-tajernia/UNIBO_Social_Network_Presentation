"""Paths and small helpers shared by all the scripts."""
from math import lcm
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
    """Undirected weighted network of one season.

    Each tie carries the weight in the two forms the measures need:
      weight    how strong the tie is (number of interactions or shared scenes). Used by strength,
                eigenvector centrality, Louvain and modularity, where more means closer.
      distance  1 / weight, so a strong tie is short. Used by every shortest-path measure
                (closeness, betweenness), where NetworkX reads the attribute as a length.
                It is stored in whole units (unit / weight), because sums of rounded fractions
                would hide paths of equal length. graph.graph["unit"] converts it back.
    """
    edges = load_edges(kind, season)
    graph = nx.Graph(kind=kind, season=season)
    values = edges[weight]
    whole = (values == values.round()).all()
    unit = lcm(*(int(w) for w in values.unique())) if whole else 1
    graph.graph["unit"] = unit
    for a, b, w in zip(edges.source, edges.target, values):
        graph.add_edge(a, b, weight=float(w), distance=unit // int(w) if whole else 1 / w)
    return graph


def attributes():
    table = pd.read_csv(MANUAL / "character_attributes.csv").set_index("name")
    return table.where(table.notna(), None)


def closeness(graph):
    """Weighted closeness, with distances in units of 1 / weight."""
    raw = nx.closeness_centrality(graph, distance="distance")
    return {n: v * graph.graph["unit"] for n, v in raw.items()}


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
