import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

np.random.seed(42)
n = 45

df = pd.DataFrame({
    "Etudiant_ID": [f"ETU-{i+1:02d}" for i in range(n)],
    "M111_POO": np.round(np.clip(np.random.normal(12.0, 3.0, n), 4, 20), 2),
    "M112_Maths_IA": np.round(np.clip(np.random.normal(11.5, 3.2, n), 3, 20), 2),
    "M113_Machine_Learning": np.round(np.clip(np.random.normal(12.2, 3.0, n), 4, 20), 2),
    "M114_Web_FullStack": np.round(np.clip(np.random.normal(13.0, 2.8, n), 5, 20), 2),
    "M115_Virtualisation": np.round(np.clip(np.random.normal(12.5, 2.7, n), 5, 20), 2),
    "M116_Agile_DevOps": np.round(np.clip(np.random.normal(12.8, 2.6, n), 5, 20), 2),
    "M117_Entreprenariat": np.round(np.clip(np.random.normal(13.5, 2.3, n), 6, 20), 2),
})

df["M121_Reseaux_Neurones_DL"] = np.round(np.clip(
    0.45 * df["M112_Maths_IA"] + 0.45 * df["M113_Machine_Learning"] + 0.10 * df["M111_POO"]
    + np.random.normal(0, 1.3, n), 0, 20
), 2)

df["M122_UX_UI_Mobile"] = np.round(np.clip(
    0.55 * df["M114_Web_FullStack"] + 0.30 * df["M111_POO"] + 0.15 * df["M117_Entreprenariat"]
    + np.random.normal(0, 1.2, n), 0, 20
), 2)

df["M123_NLP_IA_Generative"] = np.round(np.clip(
    0.40 * df["M113_Machine_Learning"] + 0.35 * df["M112_Maths_IA"] + 0.25 * df["M114_Web_FullStack"]
    + np.random.normal(0, 1.4, n), 0, 20
), 2)

df["M124_Cloud_Securite"] = np.round(np.clip(
    0.40 * df["M115_Virtualisation"] + 0.40 * df["M116_Agile_DevOps"] + 0.20 * df["M114_Web_FullStack"]
    + np.random.normal(0, 1.2, n), 0, 20
), 2)

cols_s1 = [
    "M111_POO", "M112_Maths_IA", "M113_Machine_Learning",
    "M114_Web_FullStack", "M115_Virtualisation", "M116_Agile_DevOps", "M117_Entreprenariat"
]

modules_s2 = {
    "m121": ("M121 — Réseaux de neurones et Apprentissage profond", "M121_Reseaux_Neurones_DL"),
    "m122": ("M122 — UX/UI Design et Développement mobile", "M122_UX_UI_Mobile"),
    "m123": ("M123 — NLP et IA Générative", "M123_NLP_IA_Generative"),
    "m124": ("M124 — Cloud computing et Sécurité des applications", "M124_Cloud_Securite"),
}

X = df[cols_s1]
payload = {
    "etudiants_s1": df[["Etudiant_ID"] + cols_s1].to_dict(orient="records"),
    "modules": {}
}

for key, (label, col_cible) in modules_s2.items():
    y_reg = df[col_cible]
    y_clf = (df[col_cible] >= 10).astype(int)

    X_train, X_test, y_train_reg, y_test_reg, y_train_clf, y_test_clf = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42
    )

    reg = LinearRegression().fit(X_train, y_train_reg)
    clf = LogisticRegression(max_iter=1000).fit(X_train, y_train_clf)

    pred_test_reg = np.clip(reg.predict(X_test), 0, 20)
    pred_test_clf = clf.predict(X_test)

    note_pred_all = np.round(np.clip(reg.predict(X), 0, 20), 2)
    statut_pred_all = clf.predict(X)
    proba_all = np.round(clf.predict_proba(X)[:, 1] * 100, 1)

    lignes = []
    for i in range(n):
        note_reelle = float(df.loc[i, col_cible])
        lignes.append({
            "Etudiant_ID": df.loc[i, "Etudiant_ID"],
            "Note_Reelle": round(note_reelle, 2),
            "Note_Predite": float(note_pred_all[i]),
            "Statut_Reel": "Validé" if note_reelle >= 10 else "Non validé",
            "Statut_Predit": "Validé" if statut_pred_all[i] == 1 else "Non validé",
            "Probabilite_Valide_Pct": float(proba_all[i]),
        })

    payload["modules"][key] = {
        "label": label,
        "mae": round(float(mean_absolute_error(y_test_reg, pred_test_reg)), 2),
        "r2": round(float(r2_score(y_test_reg, pred_test_reg)), 2),
        "accuracy": round(float(accuracy_score(y_test_clf, pred_test_clf) * 100), 1),
        "predictions": lignes,
    }

with open("predictions_s2.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)

print("Fichier predictions_s2.json généré.")
