"""Shared helpers used by both prepare.py and app.py."""
import networkx as nx
import pandas as pd

# The exact After-SNA feature set from your notebook (B.7)
FEATURES = ["same_department", "common_neighbors", "jaccard_coeff",
            "adamic_adar", "pref_attachment"]


FEATURE_SETS = {"Before-SNA": ["same_department"], "After-SNA": FEATURES}
MODEL_NAMES = ["Logistic Regression", "Random Forest", "Gradient Boosting"]


def load_graph(data_dir="data"):
    edges = pd.read_csv(f"{data_dir}/email-Eu-core.txt", sep=r"\s+",
                        header=None, names=["source", "target"])
    labels = pd.read_csv(f"{data_dir}/email-Eu-core-department-labels.txt",
                         sep=r"\s+", header=None, names=["node", "community"])
    G = nx.DiGraph()
    G.add_edges_from(edges.itertuples(index=False, name=None))
    nx.set_node_attributes(G, dict(zip(labels["node"], labels["community"])), "community")
    return G


def undirected_clean(G):
    """Undirected version without self-loops (used for link prediction)."""
    U = G.to_undirected()
    U.remove_edges_from(nx.selfloop_edges(U))
    return U


def pair_features(graph, pairs, label=None):
    """Pairwise features for a list of (u, v) pairs, computed on `graph`."""
    pairs = list(pairs)
    jac = [p for _, _, p in nx.jaccard_coefficient(graph, pairs)]
    ada = [p for _, _, p in nx.adamic_adar_index(graph, pairs)]
    pref = [p for _, _, p in nx.preferential_attachment(graph, pairs)]
    rows = []
    for i, (u, v) in enumerate(pairs):
        rows.append({
            "u": u, "v": v,
            "same_department": int(graph.nodes[u].get("community") == graph.nodes[v].get("community")),
            "common_neighbors": len(list(nx.common_neighbors(graph, u, v))),
            "jaccard_coeff": jac[i],
            "adamic_adar": ada[i],
            "pref_attachment": pref[i],
        })
    df = pd.DataFrame(rows)
    if label is not None:
        df["label"] = label
    return df
