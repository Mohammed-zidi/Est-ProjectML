import json
import os
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             mean_absolute_error, r2_score)
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Prédiction S2 — DAIA", layout="wide")
st.title("Prédiction des résultats du Semestre 2 à partir du Semestre 1")
st.caption("Bachelor DAIA — EST Casablanca | LinearRegression et LogisticRegression (scikit-learn)")

# ------------------------------------------------------------
# Structure des données
# ------------------------------------------------------------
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
cols_s2 = [v[1] for v in modules_s2.values()]
FICHIER_PASSEE = "promo_passee.xlsx"
FICHIER_ACTUELLE = "promo_actuelle.xlsx"

# ------------------------------------------------------------
# Sidebar : fichiers Excel + choix du module
# ------------------------------------------------------------
st.sidebar.header("Données Excel")
st.sidebar.caption("Par défaut : fichiers d'exemple du projet. Upload tes fichiers pour les remplacer.")
up_passee = st.sidebar.file_uploader("Promo passée (S1 + S2)", type="xlsx")
up_actuelle = st.sidebar.file_uploader("Promo actuelle (S1 seulement)", type="xlsx")


def lire(upload, defaut):
    if upload is not None:
        return pd.read_excel(upload)
    if os.path.exists(defaut):
        return pd.read_excel(defaut)
    return None


passee = lire(up_passee, FICHIER_PASSEE)
actuelle = lire(up_actuelle, FICHIER_ACTUELLE)
if passee is None or actuelle is None:
    st.error(f"Fichiers introuvables : mets {FICHIER_PASSEE} et {FICHIER_ACTUELLE} à côté de ce script ou uploade-les.")
    st.stop()

manque_p = [c for c in ["Etudiant_ID"] + cols_s1 + cols_s2 if c not in passee.columns]
manque_a = [c for c in ["Etudiant_ID"] + cols_s1 if c not in actuelle.columns]
if manque_p or manque_a:
    st.error(f"Colonnes manquantes — promo passée : {manque_p} | promo actuelle : {manque_a}")
    st.stop()

passee = passee.dropna(subset=cols_s1 + cols_s2).reset_index(drop=True)
actuelle = actuelle.dropna(subset=cols_s1).reset_index(drop=True)
if len(passee) < 20:
    st.error("Il faut au moins 20 étudiants dans la promo passée.")
    st.stop()

MODULE = st.sidebar.selectbox("Module S2", list(modules_s2.keys()), format_func=lambda k: modules_s2[k][0])
label, cible_col = modules_s2[MODULE]

X = passee[cols_s1]          # entrées d'entraînement (année passée)
X_new = actuelle[cols_s1]    # entrées à prédire (cette année)
y_reg = passee[cible_col]
y_clf = (y_reg >= 10).astype(int)
if y_clf.nunique() < 2:
    st.error("Dans la promo passée, tous les étudiants ont le même statut (validé ou non) pour ce module : "
             "la classification est impossible.")
    st.stop()

st.write(f"**Promo passée :** {len(passee)} étudiants  |  **Promo actuelle :** {len(actuelle)} étudiants  |  **Module :** {label}")

# ------------------------------------------------------------
# 1. Résultats du modèle (80 % train / 20 % test)
# ------------------------------------------------------------
st.header("1. Qualité du modèle (test set, année passée)")
X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
    X, y_reg, y_clf, test_size=0.20, random_state=42)

reg = LinearRegression().fit(X_train, yr_train)
clf = LogisticRegression(max_iter=1000).fit(X_train, yc_train)
pred_reg_test = np.clip(reg.predict(X_test), 0, 20)
pred_clf_test = clf.predict(X_test)

c1, c2, c3, c4 = st.columns(4)
c1.metric("MAE", f"{mean_absolute_error(yr_test, pred_reg_test):.2f}")
c2.metric("R²", f"{r2_score(yr_test, pred_reg_test):.2f}")
c3.metric("Accuracy", f"{accuracy_score(yc_test, pred_clf_test) * 100:.1f}%")
c4.metric("F1", f"{f1_score(yc_test, pred_clf_test, zero_division=0):.2f}")
st.caption(f"Évalué sur {len(X_test)} étudiants de l'année passée jamais vus à l'entraînement.")

# ------------------------------------------------------------
# 2. Prédictions de la promo actuelle
# ------------------------------------------------------------
st.header("2. Prédictions S2 de la promo actuelle")
proba = clf.predict_proba(X_new)[:, 1] * 100
df_sup = pd.DataFrame({
    "Etudiant_ID": actuelle["Etudiant_ID"],
    "Note_S2_Predite": np.round(np.clip(reg.predict(X_new), 0, 20), 2),
    "Statut_Predit": np.where(clf.predict(X_new) == 1, "Validé", "Non validé"),
    "Proba_Valide_%": np.round(proba, 1),
}).sort_values("Proba_Valide_%").reset_index(drop=True)

k1, k2 = st.columns(2)
k1.metric("Prédits Validés", int((df_sup["Statut_Predit"] == "Validé").sum()))
k2.metric("Prédits Non validés", int((df_sup["Statut_Predit"] == "Non validé").sum()))
st.dataframe(df_sup, width="stretch", hide_index=True)
st.caption("Triés par probabilité de validation croissante : les étudiants à risque sont en premier.")

# ------------------------------------------------------------
# 3. Hyperparamètres + découpage Train / Validation / Test (60 / 20 / 20)
# ------------------------------------------------------------
st.header("3. Hyperparamètres et découpage 60 / 20 / 20")
X_temp, X_test_v, yr_temp, yr_test_v, yc_temp, yc_test_v = train_test_split(
    X, y_reg, y_clf, test_size=0.20, random_state=42)
X_train_v, X_val_v, yr_train_v, yr_val_v, yc_train_v, yc_val_v = train_test_split(
    X_temp, yr_temp, yc_temp, test_size=0.25, random_state=42)

reg_v2 = LinearRegression(fit_intercept=True).fit(X_train_v, yr_train_v)
clf_v2 = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs").fit(X_train_v, yc_train_v)
pred_val_r = np.clip(reg_v2.predict(X_val_v), 0, 20)
pred_test_r = np.clip(reg_v2.predict(X_test_v), 0, 20)

st.write(f"Tailles → Train : **{len(X_train_v)}** | Validation : **{len(X_val_v)}** | Test : **{len(X_test_v)}**")
st.dataframe(pd.DataFrame({
    "Échantillon": ["Validation", "Test"],
    "MAE": [round(mean_absolute_error(yr_val_v, pred_val_r), 2), round(mean_absolute_error(yr_test_v, pred_test_r), 2)],
    "Accuracy_%": [round(accuracy_score(yc_val_v, clf_v2.predict(X_val_v)) * 100, 1),
                   round(accuracy_score(yc_test_v, clf_v2.predict(X_test_v)) * 100, 1)],
}), width="stretch", hide_index=True)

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

# ------------------------------------------------------------
# 4. Visualisation
# ------------------------------------------------------------
st.header("4. Visualisation (échantillon test)")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].scatter(yr_test, pred_reg_test, alpha=0.85)
axes[0].plot([0, 20], [0, 20], "--", color="gray")
axes[0].set_title(f"Note réelle vs prédite ({MODULE.upper()})")
axes[0].set_xlabel("Note réelle (/20)")
axes[0].set_ylabel("Note prédite (/20)")
axes[0].set_xlim(0, 20)
axes[0].set_ylim(0, 20)
ConfusionMatrixDisplay.from_predictions(
    yc_test, pred_clf_test, display_labels=["Non validé", "Validé"], ax=axes[1], colorbar=False)
axes[1].set_title(f"Matrice de confusion ({MODULE.upper()})")
plt.tight_layout()
st.pyplot(fig)

# ------------------------------------------------------------
# 5. Résumé des 4 modules + téléchargements (predictions_s2.json / Excel)
# ------------------------------------------------------------
st.header("5. Résumé des 4 modules S2 et téléchargements")
n = len(actuelle)
payload = {"etudiants_s1": actuelle[["Etudiant_ID"] + cols_s1].to_dict(orient="records"), "modules": {}}
resultats = actuelle[["Etudiant_ID"]].copy()

for key, (lbl, col_cible) in modules_s2.items():
    yr = passee[col_cible]
    yc = (yr >= 10).astype(int)
    if yc.nunique() < 2:
        continue
    Xtr, Xte, yrtr, yrte, yctr, ycte = train_test_split(X, yr, yc, test_size=0.2, random_state=42)
    r = LinearRegression().fit(Xtr, yrtr)
    c = LogisticRegression(max_iter=1000).fit(Xtr, yctr)

    pred_te = np.clip(r.predict(Xte), 0, 20)
    note_pred = np.round(np.clip(r.predict(X_new), 0, 20), 2)
    statut_pred = c.predict(X_new)
    pr = np.round(c.predict_proba(X_new)[:, 1] * 100, 1)

    payload["modules"][key] = {
        "label": lbl,
        "mae": round(float(mean_absolute_error(yrte, pred_te)), 2),
        "r2": round(float(r2_score(yrte, pred_te)), 2),
        "accuracy": round(float(accuracy_score(ycte, c.predict(Xte)) * 100), 1),
        "predictions": [
            {"Etudiant_ID": actuelle.iloc[i]["Etudiant_ID"], "Note_Predite": float(note_pred[i]),
             "Statut_Predit": "Validé" if statut_pred[i] == 1 else "Non validé",
             "Probabilite_Valide_Pct": float(pr[i])}
            for i in range(n)
        ],
    }
    resultats[f"{key.upper()}_Note_Predite"] = note_pred
    resultats[f"{key.upper()}_Statut"] = np.where(statut_pred == 1, "Validé", "Non validé")
    resultats[f"{key.upper()}_Proba_%"] = pr

st.dataframe(pd.DataFrame([
    {"Module": k.upper(), "MAE": v["mae"], "R2": v["r2"], "Accuracy_%": v["accuracy"]}
    for k, v in payload["modules"].items()
]), width="stretch", hide_index=True)

buf = BytesIO()
resultats.to_excel(buf, index=False)
d1, d2 = st.columns(2)
d1.download_button("Télécharger predictions_s2_promo_actuelle.xlsx", buf.getvalue(),
                   "predictions_s2_promo_actuelle.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
d2.download_button("Télécharger predictions_s2.json", json.dumps(payload, ensure_ascii=False, indent=2),
                   "predictions_s2.json", "application/json")

with st.expander("Voir les données Excel utilisées"):
    st.write("Promo passée (S1 + S2) — sert à entraîner le modèle")
    st.dataframe(passee, width="stretch", hide_index=True)
    st.write("Promo actuelle (S1) — sert à prédire S2")
    st.dataframe(actuelle, width="stretch", hide_index=True)
