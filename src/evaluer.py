"""Mesure la qualité sur les 120 réponses de démonstration, codées à la main."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from sentiment import classer
from texte import normaliser
from themes import modele_appris, par_lexique

CV = StratifiedKFold(5, shuffle=True, random_state=42)


def s(vrai, predit):
    return {"exactitude": round(accuracy_score(vrai, predit), 3), "f1_macro": round(f1_score(vrai, predit, average="macro"), 3)}


def main():
    d = pd.read_csv("donnees/reponses_demo.csv")
    m = joblib.load("modele_sentiment.joblib")
    etiq, p = classer(m, d.reponse)
    brut = np.where(p > 0.5, "positif", "negatif")
    sur = np.array(etiq) != "incertain"
    local = make_pipeline(TfidfVectorizer(preprocessor=normaliser, ngram_range=(1, 2), sublinear_tf=True),
                          LogisticRegression(C=10, max_iter=2000))
    res = {
        "reponses": len(d),
        "sentiment": {
            "modele_films_applique_tel_quel": s(d.sentiment, brut),
            "modele_films_hors_incertains": {**s(d.sentiment[sur], brut[sur]), "part_classee": round(float(sur.mean()), 3)},
            "modele_local_validation_croisee": s(d.sentiment, cross_val_predict(local, d.reponse, d.sentiment, cv=CV)),
        },
        "theme": {
            "lexique": s(d.theme, d.reponse.map(par_lexique)),
            "modele_appris_validation_croisee": s(d.theme, cross_val_predict(modele_appris(), d.reponse, d.theme, cv=CV)),
        },
    }
    Path("resultats/evaluation_demo.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    faux = d[(brut != d.sentiment)].assign(p=p[brut != d.sentiment].round(2))
    print(faux[["reponse", "sentiment", "p"]].head(12).to_string())


if __name__ == "__main__":
    main()
