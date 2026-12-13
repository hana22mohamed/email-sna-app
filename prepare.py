"""Run ONCE (python prepare.py). Does the heavy work from your notebook and
saves results to ./artifacts so the Streamlit app starts instantly."""
import json, os, random
import joblib, networkx as nx, numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_curve, accuracy_score, adjusted_rand_score, f1_score,
                             normalized_mutual_info_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import FEATURES, FEATURE_SETS, load_graph, pair_features, undirected_clean

OUT = "artifacts"
os.makedirs(OUT, exist_ok=True)
G = load_graph()
N, E = G.number_of_nodes(), G.number_of_edges()
U = G.to_undirected()

# ---------------- Part A: SNA ----------------
print("Computing centralities ...")
nodes = pd.DataFrame({"node": list(G.nodes())})
nodes["department"] = [G.nodes[n]["community"] for n in nodes.node]
nodes["in_degree"] = [G.in_degree(n) for n in nodes.node]
nodes["out_degree"] = [G.out_degree(n) for n in nodes.node]
for name, d in {
    "degree_centrality": nx.degree_centrality(G),
    "betweenness": nx.betweenness_centrality(G, normalized=True),
    "closeness": nx.closeness_centrality(G),
    "out_closeness": nx.closeness_centrality(G.reverse()),
    "pagerank": nx.pagerank(G, alpha=0.85),
}.items():
    nodes[name] = nodes.node.map(d)

print("Detecting communities ...")
lou_u = nx.community.louvain_communities(U, seed=42, resolution=1)
lou_d = nx.community.louvain_communities(G, seed=42, resolution=1)
to_lbl = lambda comms: {n: i for i, c in enumerate(comms) for n in c}
lu, ld = to_lbl(lou_u), to_lbl(lou_d)
nodes["louvain_undirected"] = nodes.node.map(lu)
nodes["louvain_directed"] = nodes.node.map(ld)

truth = nodes.department.tolist()
comm_eval = pd.DataFrame([
    {"Algorithm": "Louvain (undirected)", "Communities": len(lou_u),
     "Modularity": nx.community.modularity(U, lou_u),
     "ARI": adjusted_rand_score(truth, nodes.louvain_undirected),
     "NMI": normalized_mutual_info_score(truth, nodes.louvain_undirected)},
    {"Algorithm": "Louvain (directed)", "Communities": len(lou_d),
     "Modularity": nx.community.modularity(G, lou_d),
     "ARI": adjusted_rand_score(truth, nodes.louvain_directed),
     "NMI": normalized_mutual_info_score(truth, nodes.louvain_directed)},
]).round(4)
comm_eval.to_csv(f"{OUT}/community_eval.csv", index=False)

# fixed layout so the network picture never changes between reruns
pos = nx.spring_layout(U, seed=42, k=0.15, iterations=50)
nodes["x"] = nodes.node.map(lambda n: pos[n][0])
nodes["y"] = nodes.node.map(lambda n: pos[n][1])
nodes.to_csv(f"{OUT}/nodes.csv", index=False)

print("Summary stats ...")
scc = max(nx.strongly_connected_components(G), key=len)
wcc = max(nx.weakly_connected_components(G), key=len)
scc_sub = G.subgraph(scc)
summary = {
    "nodes": N, "edges": E,
    "density": nx.density(G), "reciprocity": nx.reciprocity(G),
    "self_loops": nx.number_of_selfloops(G),
    "largest_wcc": len(wcc), "largest_scc": len(scc),
    "scc_avg_path": nx.average_shortest_path_length(scc_sub),
    "scc_diameter": nx.diameter(scc_sub),
    "departments": int(nodes.department.nunique()),
}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)

# ---------------- Part B: link prediction ----------------
print("Building link-prediction dataset ...")
Uc = undirected_clean(G)
all_edges = list(Uc.edges())
random.seed(42)
random.shuffle(all_edges)

num_test = int(0.2 * len(all_edges))
G_train, pos_test = Uc.copy(), []
for u, v in all_edges:
    if len(pos_test) >= num_test:
        break
    G_train.remove_edge(u, v)
    if nx.has_path(G_train, u, v):
        pos_test.append((u, v))
    else:
        G_train.add_edge(u, v)
pos_train = list(G_train.edges())

node_list = list(Uc.nodes())
existing = set(Uc.edges()) | {(v, u) for u, v in Uc.edges()}

def sample_neg(count, exclude):
    out = set()
    while len(out) < count:
        u, v = random.sample(node_list, 2)
        pair = (min(u, v), max(u, v))
        if pair not in exclude and (u, v) not in exclude:
            out.add(pair)
    return list(out)

neg_train = sample_neg(len(pos_train), existing)
used = set(neg_train) | {(v, u) for u, v in neg_train}
neg_test = sample_neg(len(pos_test), existing | used)

train_df = pd.concat([pair_features(G_train, pos_train, 1),
                      pair_features(G_train, neg_train, 0)]).sample(frac=1, random_state=42)
test_df = pd.concat([pair_features(G_train, pos_test, 1),
                     pair_features(G_train, neg_test, 0)]).sample(frac=1, random_state=42)
y_tr, y_te = train_df.label.values, test_df.label.values

models = {
    "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                     ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
}
sets = FEATURE_SETS

rows, trained, roc_parts, imp_rows = [], {}, [], []
for set_name, cols in sets.items():
    for m_name, m in models.items():
        mdl = clone(m).fit(train_df[cols], y_tr)
        pred, prob = mdl.predict(test_df[cols]), mdl.predict_proba(test_df[cols])[:, 1]
        rows.append({"Feature Set": set_name, "Model": m_name,
                     "Accuracy": accuracy_score(y_te, pred),
                     "Precision": precision_score(y_te, pred, zero_division=0),
                     "Recall": recall_score(y_te, pred, zero_division=0),
                     "F1-score": f1_score(y_te, pred, zero_division=0),
                     "ROC-AUC": roc_auc_score(y_te, prob)})
        trained[f"{set_name}|{m_name}"] = mdl

        fpr, tpr, _ = roc_curve(y_te, prob)
        step = max(1, len(fpr) // 200)
        roc_parts.append(pd.DataFrame({"Feature Set": set_name, "Model": m_name,
                                       "FPR": fpr[::step], "TPR": tpr[::step]}))

        if hasattr(mdl, "feature_importances_"):
            imp = mdl.feature_importances_
        else:
            imp = np.abs(mdl.named_steps["clf"].coef_[0])
            imp = imp / imp.sum()
        for f, v in zip(cols, imp):
            imp_rows.append({"Feature Set": set_name, "Model": m_name,
                             "Feature": f, "Importance": float(v)})

pd.DataFrame(rows).round(4).to_csv(f"{OUT}/model_metrics.csv", index=False)
pd.concat(roc_parts).to_csv(f"{OUT}/roc_curves.csv", index=False)
pd.DataFrame(imp_rows).to_csv(f"{OUT}/feature_importance.csv", index=False)
test_df.to_csv(f"{OUT}/test_pairs.csv", index=False)
joblib.dump({"models": trained, "feature_sets": sets}, f"{OUT}/link_models.joblib")

res = pd.DataFrame(rows)
top = res[res["Feature Set"] == "After-SNA"].sort_values("Accuracy", ascending=False).iloc[0]
print("Done. Best After-SNA model:", top["Model"], round(top["Accuracy"], 4))
