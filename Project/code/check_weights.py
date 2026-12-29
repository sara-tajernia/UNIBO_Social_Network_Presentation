"""Check that every measure reads the weights in the right direction.

Small example: A and C know each other through a strong route (A-B-C, weight 10 each) and a weak
route (A-D-C, weight 1 each). The strong route must be the short one.
"""
import networkx as nx

from common import KINDS, SEASONS, load_network

g = nx.Graph()
for a, b, w in [("A", "B", 10), ("B", "C", 10), ("A", "D", 1), ("D", "C", 1)]:
    g.add_edge(a, b, weight=w, distance=1 / w)

between = nx.betweenness_centrality(g, weight="distance")
close = nx.closeness_centrality(g, distance="distance")
eigen = nx.eigenvector_centrality_numpy(g, weight="weight")
assert between["B"] > between["D"] == 0, "the strong route must carry the shortest path"
assert close["B"] > close["D"], "strong ties must bring a character closer"
assert eigen["B"] > eigen["D"], "strong ties must raise eigenvector centrality"
wrong = nx.betweenness_centrality(g, weight="weight")
assert wrong["D"] > wrong["B"], "raw weights as distances would turn the result around"

for kind in KINDS:
    for season in SEASONS:
        network = load_network(kind, season)
        for a, b, d in network.edges(data=True):
            assert d["weight"] >= 1 and int(d["weight"]) * d["distance"] == network.graph["unit"], (kind, season, a, b)
print("weights are aligned: strength-type measures use weight, path-type measures use 1/weight")
