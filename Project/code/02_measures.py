"""Node and network measures for the 16 season networks."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import networkx as nx
import numpy as np
import pandas as pd

from common import (KINDS, RESULTS, SEASONS, SEED, attributes, closeness, compactness,
                    largest_component, load_network)

N_RANDOM = 200      # random networks per season
N_LOUVAIN = 50      # Louvain depends on the visiting order, so we repeat it


def eigenvector(graph):
    """Leading eigenvector of the weighted adjacency matrix (exact solver, same result every run)."""
    order = sorted(graph)
    vector = np.linalg.eigh(nx.to_numpy_array(graph, nodelist=order))[1][:, -1]
    return dict(zip(order, np.abs(vector).round(10)))


def node_table(graph):
    core = nx.core_number(graph)
    main = largest_component(graph)
    eigen = dict.fromkeys(graph, 0.0) | eigenvector(main)
    total = compactness(graph)
    lost = {}
    for node in graph:                       # how much cohesion is lost without this character
        rest = graph.copy()
        rest.remove_node(node)
        lost[node] = (total - compactness(rest)) / total
    table = pd.DataFrame({
        "degree": dict(graph.degree()),
        "strength": dict(graph.degree(weight="weight")),
        "eigenvector": eigen,
        # shortest paths: strong ties are short (distance = 1 / weight)
        "closeness": closeness(graph),
        "betweenness": nx.betweenness_centrality(graph, weight="distance"),
        # the same two measures on binary ties: every tie counts as one step
        "closeness_binary": nx.closeness_centrality(graph),
        "betweenness_binary": nx.betweenness_centrality(graph),
        "local_clustering": nx.clustering(graph),
        "core": core,
        "compactness_loss": lost,
    })
    # mean number of ties a neighbour has with the other neighbours
    table["redundancy"] = table.local_clustering * (table.degree - 1)
    return table.rename_axis("character").reset_index()


def louvain(graph, seed, weight="weight"):
    parts = nx.community.louvain_communities(graph, weight=weight, seed=seed)
    return parts, nx.community.modularity(graph, parts, weight=weight)


def rewired(graph, rng):
    """Same degrees and same set of weights, ties placed at random."""
    seed = int(rng.integers(1 << 30))
    copy = nx.Graph(graph.edges())
    m = copy.number_of_edges()
    nx.double_edge_swap(copy, nswap=5 * m, max_tries=500 * m, seed=seed)
    weights = rng.permutation([w for *_, w in graph.edges(data="weight")])
    nx.set_edge_attributes(copy, dict(zip(copy.edges(), map(float, weights))), "weight")
    return copy


def core_periphery(graph):
    """Borgatti-Everett fit: best correlation with an ideal core, nodes added by degree."""
    order = sorted(graph, key=lambda n: (-graph.degree(n), n))
    a = nx.to_numpy_array(graph, nodelist=order, weight=None)
    upper = np.triu_indices(len(order), 1)
    best = (-1, 0)
    for size in range(2, len(order) - 1):
        ideal = np.zeros_like(a)
        ideal[:size, :] = 1
        ideal[:, :size] = 1
        best = max(best, (np.corrcoef(a[upper], ideal[upper])[0, 1], size))
    return best


def network_row(job):
    kind, season = job
    graph = load_network(kind, season)
    rng = np.random.default_rng([SEED, season, len(kind)])
    n, m = graph.number_of_nodes(), graph.number_of_edges()
    main = largest_component(graph)
    degrees = np.array([d for _, d in graph.degree()])
    runs = [louvain(graph, s) for s in range(N_LOUVAIN)]
    parts, best = max(runs, key=lambda r: r[1])
    mod_mean = np.mean([q for _, q in runs])
    plain = np.mean([louvain(graph, s, None)[1] for s in range(N_LOUVAIN)])
    clustering, path = nx.transitivity(graph), nx.average_shortest_path_length(main)
    avg_clustering = nx.average_clustering(main)
    fit, core_size = core_periphery(graph)

    null_mod, null_plain, null_clu, null_assort, null_core = [], [], [], [], []
    er_c, er_l = [], []
    for _ in range(N_RANDOM):
        r = rewired(graph, rng)
        null_mod.append(louvain(r, int(rng.integers(1 << 30)))[1])
        null_plain.append(louvain(r, int(rng.integers(1 << 30)), None)[1])
        null_clu.append(nx.transitivity(r))
        null_assort.append(nx.degree_assortativity_coefficient(r))
        null_core.append(max(nx.core_number(r).values()))
        er = nx.gnm_random_graph(len(main), main.number_of_edges(), seed=int(rng.integers(1 << 30)))
        er_c.append(nx.average_clustering(er))
        er_l.append(nx.average_shortest_path_length(largest_component(er)))
    k = 2 * main.number_of_edges() / len(main)
    lattice_c = 3 * (k - 2) / (4 * (k - 1))        # ring lattice with the same mean degree

    triads = nx.triadic_census(graph.to_directed())
    open_, closed = triads["201"], triads["300"]
    core = nx.core_number(graph)
    row = dict(
        kind=kind, season=season, nodes=n, edges=m, density=nx.density(graph),
        mean_degree=degrees.mean(), components=nx.number_connected_components(graph),
        main_share=len(main) / n, compactness=compactness(graph), path_length=path,
        connectedness=sum(len(c) * (len(c) - 1) for c in nx.connected_components(graph)) / (n * (n - 1)),
        diameter=nx.diameter(main), transitivity=clustering, avg_clustering=avg_clustering,
        centralisation=(degrees.max() - degrees).sum() / ((n - 1) * (n - 2)),
        communities=len(parts), modularity=best, modularity_mean=mod_mean,
        modularity_null=np.mean(null_mod),
        modularity_z=(mod_mean - np.mean(null_mod)) / np.std(null_mod),
        modularity_unweighted=plain, modularity_unweighted_null=np.mean(null_plain),
        modularity_unweighted_z=(plain - np.mean(null_plain)) / np.std(null_plain),
        transitivity_null=np.mean(null_clu),
        transitivity_z=(clustering - np.mean(null_clu)) / np.std(null_clu),
        degree_assortativity=nx.degree_assortativity_coefficient(graph),
        degree_assortativity_null=np.mean(null_assort),
        max_core=max(core.values()), max_core_null=np.mean(null_core),
        max_core_size=sum(v == max(core.values()) for v in core.values()),
        core_fit=fit, core_size=core_size,
        sigma=(avg_clustering / np.mean(er_c)) / (path / np.mean(er_l)),
        omega=np.mean(er_l) / path - avg_clustering / lattice_c,
        triads_empty=triads["003"], triads_one=triads["102"], triads_open=open_, triads_closed=closed)
    nodes = node_table(graph)
    label = {c: i for i, p in enumerate(sorted(parts, key=len, reverse=True), 1) for c in p}
    nodes["community"] = nodes.character.map(label)
    nodes.insert(0, "season", season)
    nodes.insert(0, "kind", kind)
    return row, nodes


if __name__ == "__main__":
    jobs = list(product(KINDS, SEASONS))
    with ProcessPoolExecutor() as pool:
        rows, tables = zip(*pool.map(network_row, jobs))
    network = pd.DataFrame(rows)
    nodes = pd.concat(tables, ignore_index=True)
    attrs = attributes()
    nodes["camp"] = nodes.character.map(attrs.camp)
    nodes["gender"] = nodes.character.map(attrs.gender)
    network.to_csv(RESULTS / "network_measures.csv", index=False)
    nodes.to_csv(RESULTS / "node_measures.csv", index=False)
    print(network.round(3).T.to_string())
