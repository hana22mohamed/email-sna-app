import json

import joblib
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from common import FEATURE_SETS, MODEL_NAMES, load_graph, pair_features, undirected_clean

st.set_page_config(page_title="Email-Eu-core: SNA & ML", page_icon="🕸️", layout="wide")

# ------------------------------------------------------------------ colours
PALETTE = ["#7C3AED", "#F97316", "#10B981", "#EC4899", "#F59E0B", "#06B6D4", "#EF4444", "#84CC16"]
FS_COLORS = {"Before-SNA": "#F97316", "After-SNA": "#7C3AED"}
MODEL_COLORS = {"Logistic Regression": "#F97316", "Random Forest": "#10B981",
                "Gradient Boosting": "#EC4899"}
METRICS = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
px.defaults.color_discrete_sequence = PALETTE
px.defaults.color_continuous_scale = "Plasma"

st.markdown("""
<style>
h1 {background: linear-gradient(90deg,#7C3AED,#EC4899,#F97316);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800;}
h2, h3 {color: #5B21B6;}
[data-testid="stSidebar"] {background: linear-gradient(180deg,#F1E8FF 0%,#FFE4F1 100%);}
[data-testid="stMetric"] {background: linear-gradient(135deg,#F6F1FF,#FFF0F6);
    border-left: 6px solid #7C3AED; padding: 12px 16px; border-radius: 14px;
    box-shadow: 0 2px 8px rgba(124,58,237,.12);}
div[data-baseweb="select"] > div {border-radius: 999px;}
.stButton button, div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg,#7C3AED,#EC4899); color: white; border: none;
    border-radius: 999px; font-weight: 700; padding: .6rem 1rem;}
.stButton button:hover, div[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(90deg,#F97316,#EC4899); color: white;}
button[data-baseweb="tab"] {font-weight: 600;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_everything():
    G = load_graph()
    bundle = joblib.load("artifacts/link_models.joblib")
    return {
        "G": G,
        "U": undirected_clean(G),
        "nodes": pd.read_csv("artifacts/nodes.csv"),
        "metrics": pd.read_csv("artifacts/model_metrics.csv"),
        "imp": pd.read_csv("artifacts/feature_importance.csv"),
        "roc": pd.read_csv("artifacts/roc_curves.csv"),
        "test": pd.read_csv("artifacts/test_pairs.csv"),
        "comm": pd.read_csv("artifacts/community_eval.csv"),
        "summary": json.load(open("artifacts/summary.json")),
        "models": bundle["models"],
    }


D = load_everything()
G, U, nodes, summary, MODELS = D["G"], D["U"], D["nodes"], D["summary"], D["models"]
FS_LABEL = {"Before SNA": "Before-SNA", "After SNA": "After-SNA"}

st.sidebar.title("🕸️ Email-Eu-core")
page = st.sidebar.radio("Go to", ["Overview", "Network Explorer", "Centrality",
                                  "Communities", "Link Prediction"])
st.sidebar.caption("Social Network Analysis + Machine Learning on a European research "
                   "institution's email network.")


def score_pair(u, v, model_name, fs):
    """Probability that u and v are linked. If they already are, the edge is hidden
    first so the model has to genuinely *predict* it (same as the test setup)."""
    H = U
    if U.has_edge(u, v):
        H = U.copy()
        H.remove_edge(u, v)
    feats = pair_features(H, [(u, v)])
    cols = FEATURE_SETS[fs]
    p = MODELS[f"{fs}|{model_name}"].predict_proba(feats[cols])[0, 1]
    return float(p), feats


# ================================================================ Overview
if page == "Overview":
    st.title("Uncovering Hidden Connections")
    st.write("Social Network Analysis & Machine Learning on the **Email-Eu-core** network.")
    c = st.columns(4)
    c[0].metric("People (nodes)", f"{summary['nodes']:,}")
    c[1].metric("Emails (directed edges)", f"{summary['edges']:,}")
    c[2].metric("Departments", summary["departments"])
    c[3].metric("Self-loops", summary["self_loops"])
    c = st.columns(4)
    c[0].metric("Density", f"{summary['density']:.4f}")
    c[1].metric("Reciprocity", f"{summary['reciprocity']:.1%}")
    c[2].metric("Largest SCC", f"{summary['largest_scc']} ({summary['largest_scc']/summary['nodes']:.1%})")
    c[3].metric("Largest WCC", f"{summary['largest_wcc']} ({summary['largest_wcc']/summary['nodes']:.1%})")
    c = st.columns(2)
    c[0].metric("Avg shortest path (SCC)", f"{summary['scc_avg_path']:.2f}")
    c[1].metric("Diameter (SCC)", summary["scc_diameter"])

    st.subheader("Degree distributions")
    l, r = st.columns(2)
    l.plotly_chart(px.histogram(nodes, x="in_degree", nbins=30, title="In-degree",
                                color_discrete_sequence=["#7C3AED"]), width="stretch")
    r.plotly_chart(px.histogram(nodes, x="out_degree", nbins=30, title="Out-degree",
                                color_discrete_sequence=["#F97316"]), width="stretch")
    st.info("The network is sparse but highly reciprocal, with a small-world structure and "
            "heavily skewed degrees: a few very active senders and receivers.")


# ================================================================ Network Explorer
elif page == "Network Explorer":
    st.title("Network Explorer")
    color_by = st.selectbox("Color nodes by", ["department", "louvain_undirected", "louvain_directed"])
    max_edges = st.slider("Edges to draw (random sample, for speed)", 1000, 20000, 6000, step=1000)

    pos = nodes.set_index("node")[["x", "y"]]
    edges = pd.DataFrame(list(U.edges()), columns=["a", "b"])
    edges = edges.sample(min(max_edges, len(edges)), random_state=1)
    ex, ey = [], []
    for a, b in edges.itertuples(index=False):
        ex += [pos.at[a, "x"], pos.at[b, "x"], None]
        ey += [pos.at[a, "y"], pos.at[b, "y"], None]

    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=ex, y=ey, mode="lines", hoverinfo="skip",
                               line=dict(width=0.3, color="rgba(150,150,150,0.35)")))
    fig.add_trace(go.Scattergl(
        x=nodes.x, y=nodes.y, mode="markers",
        marker=dict(size=7, color=nodes[color_by], colorscale="Turbo", showscale=False),
        text=[f"Researcher {n}<br>Dept {d}<br>In {i} / Out {o}" for n, d, i, o in
              zip(nodes.node, nodes.department, nodes.in_degree, nodes.out_degree)],
        hoverinfo="text"))
    fig.update_layout(height=700, showlegend=False, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    st.plotly_chart(fig, width="stretch")


# ================================================================ Centrality
elif page == "Centrality":
    st.title("Centrality Analysis")
    metric = st.selectbox("Measure", ["pagerank", "betweenness", "closeness", "out_closeness",
                                      "degree_centrality", "in_degree", "out_degree"])
    top_n = st.slider("Top N researchers", 5, 30, 10)
    top = nodes.nlargest(top_n, metric)[["node", "department", metric]]
    fig = px.bar(top, x=top["node"].astype(str), y=metric, color=metric,
                 color_continuous_scale="Sunsetdark",
                 labels={"x": "Researcher ID"}, title=f"Top {top_n} by {metric}")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(top, width="stretch", hide_index=True)

    st.subheader("Look up one researcher")
    pid = st.selectbox("Researcher ID", sorted(nodes.node), format_func=lambda n: f"Researcher {n}")
    st.dataframe(nodes[nodes.node == pid].drop(columns=["x", "y"]), hide_index=True)


# ================================================================ Communities
elif page == "Communities":
    st.title("Community Detection vs. Real Departments")
    st.write("How well do algorithms recover the true department structure? "
             "**ARI** and **NMI** measure agreement (1 = perfect).")
    st.dataframe(D["comm"], width="stretch", hide_index=True)
    long = D["comm"].melt(id_vars="Algorithm", value_vars=["ARI", "NMI"])
    st.plotly_chart(px.bar(long, x="Algorithm", y="value", color="variable", barmode="group",
                           color_discrete_sequence=["#EC4899", "#10B981"]), width="stretch")
    sizes = nodes.groupby("louvain_undirected").size().sort_values(ascending=False).reset_index(name="size")
    st.plotly_chart(px.bar(sizes, x=sizes["louvain_undirected"].astype(str), y="size", color="size",
                           color_continuous_scale="Sunset",
                           labels={"x": "Louvain community"}, title="Louvain community sizes"),
                    width="stretch")


# ================================================================ Link Prediction
else:
    st.title("Link Prediction")
    ids = sorted(nodes.node.tolist())
    rname = lambda n: f"Researcher {n}"
    idx = lambda n: ids.index(n) if n in ids else 0

    tab_demo, tab_cmp, tab_rec = st.tabs(["🔮 Prediction Demo", "📊 Model Comparison",
                                          "🤝 Recommend Contacts"])

    # ---------------------------------------------------------- demo (matches your mock-up)
    with tab_demo:
        left, right = st.columns([1, 1.2], gap="large")
        with left:
            st.subheader("Link Prediction Demo")
            st.caption("Live predictions from your trained models.")
            with st.form("predict_form"):
                u = st.selectbox("First researcher", ids, index=idx(10), format_func=rname)
                v = st.selectbox("Second researcher", ids, index=idx(20), format_func=rname)
                model_name = st.selectbox("ML model", MODEL_NAMES, index=2)
                fs_choice = st.radio("Feature set", list(FS_LABEL), index=1)
                submitted = st.form_submit_button("Predict connection", width="stretch")

        with right:
            if not submitted:
                st.info("👈 Choose two researchers, a model and a feature set, then press "
                        "**Predict connection**.")
            elif u == v:
                st.warning("Please pick two different researchers.")
            else:
                fs = FS_LABEL[fs_choice]
                p, feats = score_pair(u, v, model_name, fs)
                linked = p >= 0.5
                st.subheader(f"{rname(u)}  ↔  {rname(v)}")

                gauge = go.Figure(go.Indicator(
                    mode="gauge+number", value=p * 100, number={"suffix": "%"},
                    title={"text": "Probability of a communication link"},
                    gauge={"axis": {"range": [0, 100]},
                           "bar": {"color": "#7C3AED"},
                           "steps": [{"range": [0, 35], "color": "#FECACA"},
                                     {"range": [35, 65], "color": "#FDE68A"},
                                     {"range": [65, 100], "color": "#A7F3D0"}],
                           "threshold": {"line": {"color": "#1F1B2E", "width": 3},
                                         "value": 50}}))
                gauge.update_layout(height=280, margin=dict(l=20, r=20, t=60, b=10))
                st.plotly_chart(gauge, width="stretch")

                if linked:
                    st.success(f"✅ **Likely connected** ({model_name}, {fs_choice})")
                else:
                    st.error(f"❌ **Unlikely to be connected** ({model_name}, {fs_choice})")
                st.write("Actually connected in the real data:",
                         "**yes**" if U.has_edge(u, v) else "**no**")

                # the "SNA effect" for this exact pair
                p_b, _ = score_pair(u, v, model_name, "Before-SNA")
                p_a, _ = score_pair(u, v, model_name, "After-SNA")
                c1, c2 = st.columns(2)
                c1.metric("Before SNA", f"{p_b:.1%}")
                c2.metric("After SNA", f"{p_a:.1%}", delta=f"{(p_a - p_b) * 100:+.1f} pts")

                with st.expander("Features used for this pair"):
                    st.dataframe(feats.drop(columns=["u", "v"]), hide_index=True)

    # ---------------------------------------------------------- model comparison
    with tab_cmp:
        m = D["metrics"]
        st.subheader("Model comparison: accuracy and other metrics")

        best = m.sort_values(["Accuracy", "F1-score"], ascending=False).iloc[0]
        best_before = m[m["Feature Set"] == "Before-SNA"]["Accuracy"].max()
        best_after = m[m["Feature Set"] == "After-SNA"]["Accuracy"].max()
        k = st.columns(4)
        k[0].metric("🏆 Best model", f"{best['Model']}", help=f"Feature set: {best['Feature Set']}")
        k[1].metric("Accuracy", f"{best['Accuracy']:.1%}")
        k[2].metric("F1-score", f"{best['F1-score']:.1%}")
        k[3].metric("Gain from SNA (accuracy)", f"{(best_after - best_before) * 100:+.1f} pts",
                    help="Best After-SNA accuracy minus best Before-SNA accuracy")

        c1, c2 = st.columns(2)
        fs_filter = c1.multiselect("Feature sets", list(FS_COLORS), default=list(FS_COLORS))
        metric_filter = c2.multiselect("Metrics", METRICS, default=METRICS)
        view = m[m["Feature Set"].isin(fs_filter)]

        colcfg = {mt: st.column_config.ProgressColumn(mt, min_value=0, max_value=1, format="%.3f")
                  for mt in metric_filter}
        st.dataframe(view[["Feature Set", "Model"] + metric_filter].sort_values(
            "Accuracy", ascending=False) if "Accuracy" in metric_filter else
            view[["Feature Set", "Model"] + metric_filter],
            column_config=colcfg, width="stretch", hide_index=True)

        t1, t2, t3, t4, t5, t6 = st.tabs(["Metric bars", "Gain from SNA", "Radar", "ROC curves",
                                          "Confusion matrix", "Feature importance"])

        with t1:
            long = view.melt(id_vars=["Feature Set", "Model"], value_vars=metric_filter,
                             var_name="Metric", value_name="Score")
            fig = px.bar(long, x="Model", y="Score", color="Feature Set", barmode="group",
                         facet_col="Metric", color_discrete_map=FS_COLORS, text_auto=".2f")
            fig.update_yaxes(range=[0, 1.05])
            fig.update_xaxes(tickangle=30, title=None)
            fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
            fig.update_layout(height=450)
            st.plotly_chart(fig, width="stretch")

        with t2:
            pv = m.pivot(index="Model", columns="Feature Set", values=METRICS)
            gain = pd.DataFrame({mt: pv[(mt, "After-SNA")] - pv[(mt, "Before-SNA")] for mt in METRICS})
            gl = gain.reset_index().melt(id_vars="Model", var_name="Metric", value_name="Improvement")
            fig = px.bar(gl, x="Model", y="Improvement", color="Metric", barmode="group",
                         text_auto=".2f", title="Improvement after adding SNA features (After − Before)")
            st.plotly_chart(fig, width="stretch")
            st.caption("Positive = the SNA features helped. Precision can drop slightly while "
                       "recall jumps, because the baseline barely predicts links at all.")

        with t3:
            fig = go.Figure()
            for _, r in view.iterrows():
                vals = [r[mt] for mt in METRICS]
                fig.add_trace(go.Scatterpolar(
                    r=vals + vals[:1], theta=METRICS + METRICS[:1], name=f"{r['Model']} · {r['Feature Set']}",
                    line=dict(color=MODEL_COLORS[r["Model"]],
                              dash="dot" if r["Feature Set"] == "Before-SNA" else "solid"),
                    fill="toself" if r["Feature Set"] == "After-SNA" else None, opacity=0.6))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1])), height=520)
            st.plotly_chart(fig, width="stretch")

        with t4:
            roc = D["roc"][D["roc"]["Feature Set"].isin(fs_filter)]
            fig = go.Figure()
            for (fs_, mn), g in roc.groupby(["Feature Set", "Model"]):
                auc_v = m[(m["Feature Set"] == fs_) & (m["Model"] == mn)]["ROC-AUC"].iloc[0]
                fig.add_trace(go.Scatter(x=g.FPR, y=g.TPR, mode="lines",
                                         name=f"{mn} · {fs_} (AUC {auc_v:.3f})",
                                         line=dict(color=MODEL_COLORS[mn], width=3,
                                                   dash="dot" if fs_ == "Before-SNA" else "solid")))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                     line=dict(color="gray", dash="dash")))
            fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate", height=520)
            st.plotly_chart(fig, width="stretch")

        with t5:
            a, b = st.columns(2)
            cm_model = a.selectbox("Model", MODEL_NAMES, index=2, key="cm_m")
            cm_fs = b.selectbox("Feature set", list(FS_COLORS), index=1, key="cm_f")
            test = D["test"]
            pred = MODELS[f"{cm_fs}|{cm_model}"].predict(test[FEATURE_SETS[cm_fs]])
            cm = confusion_matrix(test["label"], pred)
            fig = px.imshow(cm, text_auto=True, x=["Predicted: no link", "Predicted: link"],
                            y=["Actual: no link", "Actual: link"], color_continuous_scale="Sunsetdark",
                            title=f"Confusion matrix · {cm_model} · {cm_fs}")
            fig.update_layout(height=450)
            st.plotly_chart(fig, width="stretch")

        with t6:
            fm = st.selectbox("Model", MODEL_NAMES, index=2, key="fi_m")
            imp = D["imp"]
            imp = imp[(imp["Feature Set"] == "After-SNA") & (imp["Model"] == fm)].sort_values("Importance")
            fig = px.bar(imp, x="Importance", y="Feature", orientation="h", color="Importance",
                         color_continuous_scale="Sunset", title=f"Feature importance · {fm} (After-SNA)")
            st.plotly_chart(fig, width="stretch")

    # ---------------------------------------------------------- recommendations
    with tab_rec:
        st.subheader("Who should this researcher talk to?")
        c1, c2, c3 = st.columns(3)
        who = c1.selectbox("Researcher", ids, format_func=rname, key="who")
        rec_model = c2.selectbox("ML model", MODEL_NAMES, index=2, key="rec_m")
        k = c3.slider("How many suggestions", 5, 20, 10)
        if st.button("Recommend contacts"):
            known = set(U.neighbors(who)) | {who}
            cands = [n for n in U.nodes() if n not in known]
            feats = pair_features(U, [(who, n) for n in cands])
            feats["probability"] = MODELS[f"After-SNA|{rec_model}"].predict_proba(
                feats[FEATURE_SETS["After-SNA"]])[:, 1]
            feats = feats.merge(nodes[["node", "department"]], left_on="v", right_on="node")
            top = feats.nlargest(k, "probability")[["v", "department", "probability",
                                                    "common_neighbors", "same_department"]]
            top["v"] = top["v"].map(rname)
            st.dataframe(top.rename(columns={"v": "Suggested researcher"}),
                         column_config={"probability": st.column_config.ProgressColumn(
                             "Link probability", min_value=0, max_value=1, format="%.2f")},
                         width="stretch", hide_index=True)
