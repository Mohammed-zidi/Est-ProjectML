import numpy as np
import pandas as pd
import streamlit as st

from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(
    page_title="DAIA ML — Supervisé & Non Supervisé (EST Casablanca)",
    layout="wide",
)

st.title("Prédiction & Analyse S1 → S2 (Bachelor DAIA — EST Casablanca)")
st.caption("45 étudiants | Benchmark Supervisé (Régression & Classification) + Non Supervisé")

COLS_S1 = [
    "M111_POO",
    "M112_Maths_IA",
    "M113_Machine_Learning",
    "M114_Web_FullStack",
    "M115_Virtualisation",
    "M116_Agile_DevOps",
    "M117_Entreprenariat",
]

MODULES_S2 = {
    "M121_Reseaux_Neurones_DL": "M121 — Réseaux de neurones et Apprentissage profond",
    "M122_UX_UI_Mobile": "M122 — UX/UI et Développement Mobile",
    "M123_NLP_IA_Generative": "M123 — NLP et IA Générative",
    "M124_Cloud_Securite": "M124 — Cloud et Sécurité",
}


@st.cache_data
def generer_donnees_daia(n: int = 45, seed: int = 42, sigma_bruit: float = 0.05) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Etudiant_ID": [f"ETU-{i+1:02d}" for i in range(n)],
        "M111_POO": np.round(np.clip(rng.normal(12.0, 3.0, n), 4, 20), 2),
        "M112_Maths_IA": np.round(np.clip(rng.normal(11.5, 3.2, n), 3, 20), 2),
        "M113_Machine_Learning": np.round(np.clip(rng.normal(12.2, 3.0, n), 4, 20), 2),
        "M114_Web_FullStack": np.round(np.clip(rng.normal(13.0, 2.8, n), 5, 20), 2),
        "M115_Virtualisation": np.round(np.clip(rng.normal(12.5, 2.7, n), 5, 20), 2),
        "M116_Agile_DevOps": np.round(np.clip(rng.normal(12.8, 2.6, n), 5, 20), 2),
        "M117_Entreprenariat": np.round(np.clip(rng.normal(13.5, 2.3, n), 6, 20), 2),
    })

    df["M121_Reseaux_Neurones_DL"] = np.round(
        np.clip(
            0.45 * df["M112_Maths_IA"]
            + 0.45 * df["M113_Machine_Learning"]
            + 0.10 * df["M111_POO"]
            + rng.normal(0, sigma_bruit, n),
            0,
            20,
        ),
        2,
    )
    df["M122_UX_UI_Mobile"] = np.round(
        np.clip(
            0.55 * df["M114_Web_FullStack"]
            + 0.30 * df["M111_POO"]
            + 0.15 * df["M117_Entreprenariat"]
            + rng.normal(0, sigma_bruit, n),
            0,
            20,
        ),
        2,
    )
    df["M123_NLP_IA_Generative"] = np.round(
        np.clip(
            0.40 * df["M113_Machine_Learning"]
            + 0.35 * df["M112_Maths_IA"]
            + 0.25 * df["M114_Web_FullStack"]
            + rng.normal(0, sigma_bruit, n),
            0,
            20,
        ),
        2,
    )
    df["M124_Cloud_Securite"] = np.round(
        np.clip(
            0.40 * df["M115_Virtualisation"]
            + 0.40 * df["M116_Agile_DevOps"]
            + 0.20 * df["M114_Web_FullStack"]
            + rng.normal(0, sigma_bruit, n),
            0,
            20,
        ),
        2,
    )
    return df


@st.cache_data
def calculer_benchmark_supervise(df: pd.DataFrame, cible_s2: str, test_size: float = 0.20):
    X = df[COLS_S1]
    y_reg = df[cible_s2]
    y_clf = (y_reg >= 10).astype(int)

    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X, y_reg, y_clf, test_size=test_size, random_state=42
    )

    reg_models = {
        "LinearRegression": LinearRegression(),
        "Ridge (alpha=1.0)": Ridge(alpha=1.0),
        "Lasso (alpha=0.1)": Lasso(alpha=0.1, max_iter=5000),
        "GradientBoostingReg": GradientBoostingRegressor(random_state=42),
        "RandomForestReg": RandomForestRegressor(n_estimators=200, random_state=42),
    }

    rows_reg = []
    preds_reg_all = {}
    for name, model in reg_models.items():
        model.fit(X_train, yr_train)
        pred_test = np.clip(model.predict(X_test), 0, 20)
        rows_reg.append({
            "Modèle": name,
            "MAE": round(float(mean_absolute_error(yr_test, pred_test)), 3),
            "R2": round(float(r2_score(yr_test, pred_test)), 3),
        })
        preds_reg_all[name] = np.round(np.clip(model.predict(X), 0, 20), 2)

    df_reg_scores = pd.DataFrame(rows_reg).sort_values("MAE").reset_index(drop=True)

    clf_models = {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, C=1.0)
        ),
        "RandomForestClf": RandomForestClassifier(n_estimators=200, random_state=42),
        "GradientBoostingClf": GradientBoostingClassifier(random_state=42),
        "SVC (RBF)": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
        ),
    }

    rows_clf = []
    preds_clf_all = {}
    probs_clf_all = {}
    for name, model in clf_models.items():
        model.fit(X_train, yc_train)
        pred_test = model.predict(X_test)
        rows_clf.append({
            "Modèle": name,
            "Accuracy": round(float(accuracy_score(yc_test, pred_test) * 100), 1),
            "F1": round(float(f1_score(yc_test, pred_test, zero_division=0)), 3),
        })
        preds_clf_all[name] = model.predict(X)
        if hasattr(model, "predict_proba"):
            probs_clf_all[name] = np.round(model.predict_proba(X)[:, 1] * 100, 1)

    df_clf_scores = pd.DataFrame(rows_clf).sort_values(
        ["Accuracy", "F1"], ascending=[False, False]
    ).reset_index(drop=True)

    return df_reg_scores, df_clf_scores, preds_reg_all, preds_clf_all, probs_clf_all, y_reg, y_clf


@st.cache_data
def calculer_non_supervise(
    df: pd.DataFrame,
    n_clusters: int = 3,
    eps_dbscan: float = 1.8,
    contamination: float = 0.1,
):
    X_s1 = df[COLS_S1].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_s1)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    svd = TruncatedSVD(n_components=2, random_state=42)
    X_svd = svd.fit_transform(X_scaled)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_kmeans = kmeans.fit_predict(X_scaled)

    agg = AgglomerativeClustering(n_clusters=n_clusters)
    labels_agg = agg.fit_predict(X_scaled)

    dbscan = DBSCAN(eps=eps_dbscan, min_samples=3)
    labels_dbscan = dbscan.fit_predict(X_scaled)

    iso = IsolationForest(contamination=contamination, random_state=42)
    anomalies_iso = iso.fit_predict(X_scaled)

    lof = LocalOutlierFactor(n_neighbors=8, contamination=contamination)
    anomalies_lof = lof.fit_predict(X_scaled)

    scores = {
        f"KMeans (k={n_clusters})": round(float(silhouette_score(X_scaled, labels_kmeans)), 3),
        f"Agglomerative (k={n_clusters})": round(float(silhouette_score(X_scaled, labels_agg)), 3),
    }

    df_unsup = pd.DataFrame({
        "Etudiant_ID": df["Etudiant_ID"],
        "PCA_1": np.round(X_pca[:, 0], 2),
        "PCA_2": np.round(X_pca[:, 1], 2),
        "SVD_1": np.round(X_svd[:, 0], 2),
        "SVD_2": np.round(X_svd[:, 1], 2),
        "Cluster_KMeans": labels_kmeans,
        "Cluster_Agg": labels_agg,
        "Cluster_DBSCAN": labels_dbscan,
        "Anomalie_IF": np.where(anomalies_iso == -1, "Atypique", "Normal"),
        "Anomalie_LOF": np.where(anomalies_lof == -1, "Atypique", "Normal"),
    })
    return scores, df_unsup


# Sidebar : paramètres globaux
st.sidebar.header("Paramètres des données")
seed = st.sidebar.number_input("Seed aléatoire", min_value=0, max_value=9999, value=42, step=1)
sigma_bruit = st.sidebar.slider(
    "Écart-type du bruit S2 (σ)",
    min_value=0.0,
    max_value=2.0,
    value=0.05,
    step=0.05,
    help="0.05 = quasi linéaire (R² ≈ 1.0) ; 1.2+ = plus réaliste avec dispersion.",
)

df = generer_donnees_daia(n=45, seed=int(seed), sigma_bruit=float(sigma_bruit))

tab_sup, tab_unsup = st.tabs(["Supervisé & Benchmark", "Non Supervisé"])

with tab_sup:
    st.subheader("1. Notes du Semestre 1 (45 étudiants)")
    st.dataframe(df[["Etudiant_ID"] + COLS_S1], use_container_width=True)

    st.subheader("2. Benchmark Supervisé")
    col_cible = st.selectbox(
        "Choisir le module cible du Semestre 2 :",
        options=list(MODULES_S2.keys()),
        format_func=lambda k: MODULES_S2[k],
    )

    (
        df_reg_scores,
        df_clf_scores,
        preds_reg_all,
        preds_clf_all,
        probs_clf_all,
        y_reg,
        y_clf,
    ) = calculer_benchmark_supervise(df, col_cible)

    best_reg = df_reg_scores.iloc[0]["Modèle"]
    best_clf = df_clf_scores.iloc[0]["Modèle"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Meilleur Régresseur", best_reg)
    m2.metric("MAE (test)", f"{df_reg_scores.iloc[0]['MAE']:.3f} / 20")
    m3.metric("R² (test)", f"{df_reg_scores.iloc[0]['R2']:.3f}")
    m4.metric(
        "Accuracy / F1 (test)",
        f"{df_clf_scores.iloc[0]['Accuracy']:.1f}% / {df_clf_scores.iloc[0]['F1']:.3f}",
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Régression (Note S2)**")
        st.dataframe(df_reg_scores, use_container_width=True, hide_index=True)
    with c_right:
        st.markdown("**Classification (Validé >= 10)**")
        st.dataframe(df_clf_scores, use_container_width=True, hide_index=True)

    st.subheader("3. Prédictions détaillées par étudiant")
    sel_reg = st.selectbox("Modèle régression à afficher", list(preds_reg_all.keys()), index=0)
    sel_clf = st.selectbox("Modèle classification à afficher", list(preds_clf_all.keys()), index=0)

    df_res = pd.DataFrame({
        "Etudiant_ID": df["Etudiant_ID"],
        "Note_S2": y_reg,
        f"Pred_{sel_reg}": preds_reg_all[sel_reg],
        "Valide_Reel": np.where(y_clf == 1, "Validé", "Non validé"),
        f"Pred_{sel_clf}": np.where(preds_clf_all[sel_clf] == 1, "Validé", "Non validé"),
    })
    if sel_clf in probs_clf_all:
        df_res["Prob_Valide_Pct"] = probs_clf_all[sel_clf]

    st.dataframe(df_res, use_container_width=True, hide_index=True)

    st.download_button(
        label="Télécharger les prédictions (CSV)",
        data=df_res.to_csv(index=False).encode("utf-8"),
        file_name=f"predictions_{col_cible.lower()}.csv",
        mime="text/csv",
    )

with tab_unsup:
    st.subheader("Clustering, Réduction 2D & Détection d'anomalies (S1 uniquement)")

    u1, u2, u3 = st.columns(3)
    k_clusters = u1.slider("Nombre de clusters (k)", 2, 6, 3)
    eps_dbscan = u2.slider("DBSCAN eps", 0.5, 4.0, 1.8, 0.1)
    contamination = u3.slider("Contamination (anomalies)", 0.05, 0.25, 0.10, 0.05)

    scores_unsup, df_unsup = calculer_non_supervise(
        df,
        n_clusters=int(k_clusters),
        eps_dbscan=float(eps_dbscan),
        contamination=float(contamination),
    )

    s_cols = st.columns(len(scores_unsup))
    for idx, (label, val) in enumerate(scores_unsup.items()):
        s_cols[idx].metric(f"Silhouette — {label}", f"{val:.3f}")

    espace_2d = st.radio("Espace de projection 2D", ["PCA", "SVD"], horizontal=True)
    col_cluster = st.selectbox(
        "Colorier par",
        ["Cluster_KMeans", "Cluster_Agg", "Cluster_DBSCAN", "Anomalie_IF", "Anomalie_LOF"],
    )

    x_col, y_col = ("PCA_1", "PCA_2") if espace_2d == "PCA" else ("SVD_1", "SVD_2")
    st.scatter_chart(df_unsup, x=x_col, y=y_col, color=col_cluster)

    st.dataframe(df_unsup, use_container_width=True, hide_index=True)

    st.download_button(
        label="Télécharger l'analyse non supervisée (CSV)",
        data=df_unsup.to_csv(index=False).encode("utf-8"),
        file_name="analyse_non_supervisee_s1.csv",
        mime="text/csv",
    )
