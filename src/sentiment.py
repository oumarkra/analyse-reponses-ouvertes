"""Modèle de sentiment en français, appris sur 160 000 avis réels (Allociné)."""
import argparse
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from texte import normaliser


def lire(chemin):
    lignes = [json.loads(l) for l in open(chemin, encoding="utf-8")]
    return [l["review"] for l in lignes], [l["polarity"] for l in lignes]


def construire():
    return make_pipeline(
        TfidfVectorizer(preprocessor=normaliser, ngram_range=(1, 2), min_df=5, max_df=0.9, sublinear_tf=True, max_features=300_000),
        LogisticRegression(C=5, max_iter=300, solver="liblinear"))


def classer(modele, textes, marge=0.10):
    """« incertain » quand la probabilité est trop proche de 0,5 : ces réponses sont à relire."""
    p = modele.predict_proba(list(textes))[:, 1]
    return ["incertain" if abs(v - 0.5) < marge else ("positif" if v > 0.5 else "negatif") for v in p], p


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("dossier", help="dossier contenant train.jsonl et test.jsonl")
    a.add_argument("--modele", default="modele_sentiment.joblib")
    a = a.parse_args()
    x, y = lire(Path(a.dossier) / "train.jsonl")
    m = construire().fit(x, y)
    xt, yt = lire(Path(a.dossier) / "test.jsonl")
    p = m.predict(xt)
    res = {"avis_apprentissage": len(x), "avis_test": len(xt), "exactitude": round(accuracy_score(yt, p), 4),
           "f1": round(f1_score(yt, p), 4)}
    joblib.dump(m, a.modele, compress=3)
    Path("resultats/sentiment_allocine.json").write_text(json.dumps(res, indent=2))
    print(res)
