import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="DAIA ML Simple", layout="wide")
st.title("DAIA ML — S1 → S2 (EST Casablanca)")

COLS_S1 = [
    "M111_POO", "M112_Maths_IA", "M113_Machine_Learning",
    "M114_Web_FullStack", "M115_Virtualisation", "M116_Agile_DevOps", "M117_Entreprenariat",
]
MODULES_S2 = {
    "M121": (0.45, 0.45, 0.10, "M112_Maths_IA", "M113_Machine_Learning", "M111_POO"),
    "M122": (0.55, 0.30, 0.15, "M114_Web_FullStack", "M111_POO", "M117_Entreprenariat"),
    "M123": (0.40, 0.35, 0.25, "M113_Machine_Learning", "M112_Maths_IA", "M114_Web_FullStack"),
    "M124": (0.40, 0.40, 0.20, "M115_Virtualisation", "M116_Agile_DevOps", "M114_Web_FullStack"),
}


@st.cache_data
def make_data(n=45, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Etudiant_ID": [f"ETU-{i+1:02d}" for i in range(n)],
        **{c: np.round(np.clip(rng.normal(12.5, 2.8, n), 4, 20), 2) for c in COLS_S1},
    })
    for m, (w1, w2, w3, c1, c2, c3) in MODULES_S2.items():
        note = w1 * df[c1] + w2 * df[c2] + w3 * df[c3] + rng.normal(0, 0.5, n)
        df[m] = np.round(np.clip(note, 0, 20), 2)
    return df


df = make_data()
tab1, tab2 = st.tabs(["Supervisé", "Non supervisé"])

with tab1:
    mod = st.selectbox("Module S2", list(MODULES_S2.keys()))
    X, y = df[COLS_S1], df[mod]
    yc = (y >= 10).astype(int)
    X_tr, X_te, y_tr, y_te, yc_tr, yc_te = train_test_split(X, y, yc, test_size=0.2, random_state=42)

    reg = LinearRegression().fit(X_tr, y_tr)
    clf = LogisticRegression(max_iter=1000).fit(X_tr, yc_tr)
    pred_te = np.clip(reg.predict(X_te), 0, 20)

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{mean_absolute_error(y_te, pred_te):.2f}")
    c2.metric("R²", f"{r2_score(y_te, pred_te):.2f}")
    c3.metric("Accuracy", f"{accuracy_score(yc_te, clf.predict(X_te))*100:.1f}%")

    out = pd.DataFrame({
        "Etudiant_ID": df["Etudiant_ID"],
        "Note_S2": y,
        "Pred_S2": np.round(np.clip(reg.predict(X), 0, 20), 2),
        "Statut_Predit": np.where(clf.predict(X) == 1, "Validé", "Non validé"),
    })
    st.dataframe(out, use_container_width=True, hide_index=True)

with tab2:
    k = st.slider("Clusters (KMeans)", 2, 5, 3)
    X_scaled = StandardScaler().fit_transform(df[COLS_S1])
    coords = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
    clusters = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled)
    anom = IsolationForest(contamination=0.1, random_state=42).fit_predict(X_scaled)

    view = pd.DataFrame({
        "Etudiant_ID": df["Etudiant_ID"],
        "PCA_1": np.round(coords[:, 0], 2),
        "PCA_2": np.round(coords[:, 1], 2),
        "Cluster": clusters.astype(str),
        "Profil": np.where(anom == -1, "Atypique", "Normal"),
    })
    st.scatter_chart(view, x="PCA_1", y="PCA_2", color="Cluster")
    st.dataframe(view, use_container_width=True, hide_index=True)
