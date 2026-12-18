import json
import os
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             mean_absolute_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(page_title="DAIA — Prédiction S2", layout="wide")
st.title("Prédiction des résultats du Semestre 2 à partir du Semestre 1")
st.caption("Filière : Bachelor DAIA (Développement d'Applications et Intelligence Artificielle) — EST Casablanca  |  "
           "Apprentissage supervisé (LinearRegression et LogisticRegression, scikit-learn)")

# ============================================================
# STRUCTURE DES DONNÉES
# ============================================================
cols_s1 = [
    "M111_POO", "M112_Maths_IA", "M113_Machine_Learning",
    "M114_Web_FullStack", "M115_Virtualisation", "M116_Agile_DevOps", "M117_Entreprenariat",
]
modules_s2 = {
    "m121": ("M121 — Réseaux de neurones et Apprentissage profond", "M121_Reseaux_Neurones_DL"),
    "m122": ("M122 — UX/UI Design et Développement mobile", "M122_UX_UI_Mobile"),
    "m123": ("M123 — NLP et IA Générative", "M123_NLP_IA_Generative"),
    "m124": ("M124 — Cloud computing et Sécurité des applications", "M124_Cloud_Securite"),
}
FICHIER_PASSEE = "promo_passee.xlsx"      # S1 + S2 réels (année passée)
FICHIER_ACTUELLE = "promo_actuelle.xlsx"  # S1 seulement (cette année)

# ============================================================
# SIDEBAR : données (Excel du dossier par défaut, ou upload)
# ============================================================
st.sidebar.header("Données (Excel)")
st.sidebar.caption("Par défaut, l'app lit les fichiers d'exemple du projet. "
                   "Upload tes vrais fichiers pour les remplacer.")
up_passee = st.sidebar.file_uploader("Promo passée (S1 + S2) .xlsx", type="xlsx")
up_actuelle = st.sidebar.file_uploader("Promo actuelle (S1 seulement) .xlsx", type="xlsx")


def lire(upload, fichier_defaut):
    if upload is not None:
        return pd.read_excel(upload)
    if os.path.exists(fichier_defaut):
        return pd.read_excel(fichier_defaut)
    return None


passee = lire(up_passee, FICHIER_PASSEE)
actuelle = lire(up_actuelle, FICHIER_ACTUELLE)

if passee is None or actuelle is None:
    st.error(f"Fichiers introuvables. Mets `{FICHIER_PASSEE}` et `{FICHIER_ACTUELLE}` à côté de ce script, "
             "ou uploade-les dans la barre latérale.")
    st.stop()

manque_p = [c for c in ["Etudiant_ID"] + cols_s1 + [v[1] for v in modules_s2.values()] if c not in passee.columns]
manque_a = [c for c in ["Etudiant_ID"] + cols_s1 if c not in actuelle.columns]
if manque_p or manque_a:
    if manque_p:
        st.error(f"Colonnes manquantes dans la promo passée : {manque_p}")
    if manque_a:
        st.error(f"Colonnes manquantes dans la promo actuelle : {manque_a}")
    st.stop()

passee = passee.dropna(subset=cols_s1 + [v[1] for v in modules_s2.values()]).reset_index(drop=True)
actuelle = actuelle.dropna(subset=cols_s1).reset_index(drop=True)
if len(passee) < 20:
    st.error("Il faut au moins 20 étudiants dans la promo passée pour entraîner le modèle.")
    st.stop()

module = st.sidebar.selectbox("Module S2", list(modules_s2.keys()),
                              format_func=lambda k: modules_s2[k][0])
label, col_cible = modules_s2[module]

X = passee[cols_s1]
X_new = actuelle[cols_s1]
y_reg = passee[col_cible]
y_clf = (y_reg >= 10).astype(int)
if y_clf.nunique() < 2:
    st.error("Dans la promo passée, tous les étudiants ont le même statut (validé ou non) : "
             "impossible d'entraîner la classification.")
    st.stop()

tab0, tab1, tab2, tab3, tab4 = st.tabs(
    ["Présentation", "Prédiction S2", "Évaluation Train/Val/Test", "Comparaison de modèles", "Données"])

# ============================================================
# PRÉSENTATION
# ============================================================
with tab0:
    st.header("1. Logique métier et structure des données")
    st.markdown("""
L'objectif est de modéliser le lien entre les notes du **Semestre 1 (entrées X)** et les performances du **Semestre 2 (cibles y)** :

- **Régression (`LinearRegression`)** : prédire la note estimée sur 20 pour un module du Semestre 2, évaluée par **MAE** (erreur absolue moyenne) et **R²** (coefficient de détermination).
- **Classification (`LogisticRegression`)** : prédire si un module est **Validé** (`note >= 10/20`, classe 1) ou **Non validé** (`note < 10/20`, classe 0), avec la **probabilité de validation (%)**, évaluée par **Accuracy**.
""")
    st.header("2. Logique des données (année passée → cette année)")
    st.markdown(f"""
- **Promo passée** (`{FICHIER_PASSEE}`) : **{len(passee)} étudiants**, notes S1 (`M111` à `M117`) **et** notes S2 réelles (`M121` à `M124`). Elle sert à **entraîner** le modèle.
- **Promo actuelle** (`{FICHIER_ACTUELLE}`) : **{len(actuelle)} étudiants**, notes S1 seulement. Le modèle **prédit** leur S2.
- Les métriques (MAE, R², Accuracy) sont calculées sur des étudiants de l'année passée jamais vus à l'entraînement.
""")
    st.header("3. Entraînement et évaluation")
    st.markdown("""
Pour chaque module du Semestre 2 (`m121` à `m124`) :
1. Séparation **80 % entraînement / 20 % test** (`test_size=0.2, random_state=42`).
2. `LinearRegression` sur la note continue (/20) et `LogisticRegression` sur le statut binaire (`>= 10/20`).
3. Calcul de **MAE**, **R²** et **Accuracy** sur l'échantillon de test, puis prédictions et probabilités pour la promo actuelle.
""")
    st.header("4. Hyperparamètres")
    st.dataframe(pd.DataFrame([
        {"Algorithme": "LinearRegression", "Hyperparamètre": "fit_intercept", "Valeur": "True",
         "Rôle": "Calcule l'intercept (b) de la droite/hyperplan de régression"},
        {"Algorithme": "LogisticRegression", "Hyperparamètre": "max_iter", "Valeur": "1000",
         "Rôle": "Nombre max d'itérations pour la convergence de l'optimisation"},
        {"Algorithme": "LogisticRegression", "Hyperparamètre": "C", "Valeur": "1.0",
         "Rôle": "Inverse de la force de régularisation (évite le surapprentissage)"},
        {"Algorithme": "LogisticRegression", "Hyperparamètre": "solver", "Valeur": "lbfgs",
         "Rôle": "Algorithme numérique utilisé pour minimiser la fonction de coût"},
    ]), width="stretch", hide_index=True)
    st.header("5. Découpage Train / Validation / Test (60 % / 20 % / 20 %)")
    st.markdown("""
- **Train (60 %)** : entraînement des modèles.
- **Validation (20 %)** : vérification intermédiaire avant l'évaluation finale.
- **Test (20 %)** : évaluation finale sur des données jamais vues.
""")

# ============================================================
# PRÉDICTION S2 (supervisé : année passée -> promo actuelle)
# ============================================================
X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=42)
reg = LinearRegression().fit(X_train, yr_train)
clf = LogisticRegression(max_iter=1000).fit(X_train, yc_train)

with tab1:
    st.subheader(label)
    seuil = st.slider("Seuil de risque : probabilité de validation inférieure à (%)", 30, 90, 60)

    pred_test = np.clip(reg.predict(X_test), 0, 20)
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE (test, année passée)", f"{mean_absolute_error(yr_test, pred_test):.2f}")
    c2.metric("R² (test, année passée)", f"{r2_score(yr_test, pred_test):.2f}")
    c3.metric("Accuracy (test, année passée)", f"{accuracy_score(yc_test, clf.predict(X_test)) * 100:.1f}%")

    proba = clf.predict_proba(X_new)[:, 1] * 100
    res = pd.DataFrame({
        "Etudiant_ID": actuelle["Etudiant_ID"],
        "Note_S2_Predite": np.round(np.clip(reg.predict(X_new), 0, 20), 2),
        "Statut_Predit": np.where(clf.predict(X_new) == 1, "Validé", "Non validé"),
        "Probabilite_Valide_%": np.round(proba, 1),
        "A_Risque": np.where(proba < seuil, "Oui", "Non"),
    }).sort_values("Probabilite_Valide_%")

    k1, k2, k3 = st.columns(3)
    k1.metric("Étudiants (promo actuelle)", len(res))
    k2.metric("Prédits Non validés", int((res["Statut_Predit"] == "Non validé").sum()))
    k3.metric("Étudiants à risque", int((res["A_Risque"] == "Oui").sum()))
    st.dataframe(res, width="stretch", hide_index=True)

    # Export : tous les modules (JSON + Excel), même logique que le notebook
    payload = {"etudiants_s1": actuelle[["Etudiant_ID"] + cols_s1].to_dict(orient="records"), "modules": {}}
    excel_all = actuelle[["Etudiant_ID"]].copy()
    for key, (lbl, col) in modules_s2.items():
        yr, yc = passee[col], (passee[col] >= 10).astype(int)
        Xtr, Xte, yrtr, yrte, yctr, ycte = train_test_split(X, yr, yc, test_size=0.2, random_state=42)
        r = LinearRegression().fit(Xtr, yrtr)
        c = LogisticRegression(max_iter=1000).fit(Xtr, yctr)
        note = np.round(np.clip(r.predict(X_new), 0, 20), 2)
        stat = c.predict(X_new)
        pr = np.round(c.predict_proba(X_new)[:, 1] * 100, 1)
        payload["modules"][key] = {
            "label": lbl,
            "mae": round(float(mean_absolute_error(yrte, np.clip(r.predict(Xte), 0, 20))), 2),
            "r2": round(float(r2_score(yrte, np.clip(r.predict(Xte), 0, 20))), 2),
            "accuracy": round(float(accuracy_score(ycte, c.predict(Xte)) * 100), 1),
            "predictions": [
                {"Etudiant_ID": actuelle.iloc[i]["Etudiant_ID"], "Note_Predite": float(note[i]),
                 "Statut_Predit": "Validé" if stat[i] == 1 else "Non validé",
                 "Probabilite_Valide_Pct": float(pr[i])}
                for i in range(len(actuelle))
            ],
        }
        excel_all[f"{key.upper()}_Note_Predite"] = note
        excel_all[f"{key.upper()}_Statut"] = np.where(stat == 1, "Validé", "Non validé")
        excel_all[f"{key.upper()}_Proba_%"] = pr

    buf = BytesIO()
    excel_all.to_excel(buf, index=False)
    d1, d2 = st.columns(2)
    d1.download_button("Télécharger les prédictions S2 (Excel, tous modules)", buf.getvalue(),
                       "predictions_s2_promo_actuelle.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    d2.download_button("Télécharger predictions_s2.json", json.dumps(payload, ensure_ascii=False, indent=2),
                       "predictions_s2.json", "application/json")

    st.subheader("Résumé des 4 modules S2")
    st.dataframe(pd.DataFrame([
        {"Module": v["label"], "MAE": v["mae"], "R2": v["r2"], "Accuracy_%": v["accuracy"],
         "Moyenne prédite": round(float(np.mean([p["Note_Predite"] for p in v["predictions"]])), 2),
         "Prédits < 10": int(sum(p["Note_Predite"] < 10 for p in v["predictions"]))}
        for v in payload["modules"].values()
    ]), width="stretch", hide_index=True)

# ============================================================
# ÉVALUATION : Train 60 / Validation 20 / Test 20
# ============================================================
with tab2:
    st.subheader(f"Découpage 60 / 20 / 20 — {label}")
    X_temp, X_test_v, yr_temp, yr_test_v, yc_temp, yc_test_v = train_test_split(
        X, y_reg, y_clf, test_size=0.20, random_state=42)
    X_train_v, X_val_v, yr_train_v, yr_val_v, yc_train_v, yc_val_v = train_test_split(
        X_temp, yr_temp, yc_temp, test_size=0.25, random_state=42)

    reg_v2 = LinearRegression(fit_intercept=True).fit(X_train_v, yr_train_v)
    clf_v2 = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs").fit(X_train_v, yc_train_v)

    pv = np.clip(reg_v2.predict(X_val_v), 0, 20)
    pt = np.clip(reg_v2.predict(X_test_v), 0, 20)
    st.write(f"Tailles → Train : **{len(X_train_v)}** | Validation : **{len(X_val_v)}** | Test : **{len(X_test_v)}**")
    st.dataframe(pd.DataFrame({
        "": ["Validation", "Test"],
        "MAE": [round(mean_absolute_error(yr_val_v, pv), 2), round(mean_absolute_error(yr_test_v, pt), 2)],
        "Accuracy_%": [round(accuracy_score(yc_val_v, clf_v2.predict(X_val_v)) * 100, 1),
                       round(accuracy_score(yc_test_v, clf_v2.predict(X_test_v)) * 100, 1)],
    }), width="stretch", hide_index=True)

    st.subheader("Visualisation (échantillon test)")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].scatter(yr_test, np.clip(reg.predict(X_test), 0, 20), alpha=0.85)
    axes[0].plot([0, 20], [0, 20], "--", color="gray")
    axes[0].set_title(f"Note réelle vs prédite ({module.upper()})")
    axes[0].set_xlabel("Note réelle (/20)")
    axes[0].set_ylabel("Note prédite (/20)")
    axes[0].set_xlim(0, 20)
    axes[0].set_ylim(0, 20)
    ConfusionMatrixDisplay.from_predictions(
        yc_test, clf.predict(X_test), display_labels=["Non validé", "Validé"], ax=axes[1], colorbar=False)
    axes[1].set_title("Matrice de confusion")
    plt.tight_layout()
    st.pyplot(fig)

# ============================================================
# COMPARAISON DE MODÈLES
# ============================================================
with tab3:
    st.subheader(f"Comparaison de modèles — {label} (test set, année passée)")
    reg_models = {
        "LinearRegression": LinearRegression(),
        "Ridge (alpha=1.0)": Ridge(alpha=1.0),
        "Lasso (alpha=0.1)": Lasso(alpha=0.1, max_iter=5000),
        "RandomForestReg": RandomForestRegressor(n_estimators=200, random_state=42),
        "GradientBoostingReg": GradientBoostingRegressor(random_state=42),
    }
    rows = []
    for name, m in reg_models.items():
        m.fit(X_train, yr_train)
        p = np.clip(m.predict(X_test), 0, 20)
        rows.append({"Modèle": name, "MAE": round(mean_absolute_error(yr_test, p), 3),
                     "R2": round(r2_score(yr_test, p), 3)})
    st.write("**Régression (note S2)**")
    st.dataframe(pd.DataFrame(rows).sort_values("MAE"), width="stretch", hide_index=True)

    clf_models = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0)),
        "RandomForestClf": RandomForestClassifier(n_estimators=200, random_state=42),
        "GradientBoostingClf": GradientBoostingClassifier(random_state=42),
        "SVC (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
    }
    rows = []
    for name, m in clf_models.items():
        m.fit(X_train, yc_train)
        p = m.predict(X_test)
        rows.append({"Modèle": name, "Accuracy_%": round(accuracy_score(yc_test, p) * 100, 1),
                     "F1": round(f1_score(yc_test, p, zero_division=0), 3)})
    st.write("**Classification (Validé ≥ 10)**")
    st.dataframe(pd.DataFrame(rows).sort_values("Accuracy_%", ascending=False),
                 width="stretch", hide_index=True)

# ============================================================
# DONNÉES
# ============================================================
with tab4:
    st.write(f"Promo passée (S1 + S2) — {len(passee)} étudiants — sert à entraîner le modèle")
    st.dataframe(passee, width="stretch", hide_index=True)
    st.write(f"Promo actuelle (S1) — {len(actuelle)} étudiants — sert à prédire S2")
    st.dataframe(actuelle, width="stretch", hide_index=True)
