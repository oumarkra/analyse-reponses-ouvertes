"""Transforme un fichier de réponses ouvertes en synthèse par thème, avec verbatims."""
import argparse
from pathlib import Path

import joblib
import matplotlib
import pandas as pd

from sentiment import classer
from texte import masquer
from themes import LEXIQUE, par_lexique

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NOMS = {"eau": "Eau et assainissement", "sante": "Santé", "ecole": "École et formation", "routes": "Routes et transport",
        "revenus": "Revenus et activités", "gouvernance": "Gouvernance du projet", "autre": "Autre"}
COULEURS = {"negatif": "#c8553d", "incertain": "#cfd4da", "positif": "#2f7f6f"}


def analyser(df, colonne, modele):
    d = df[[colonne]].rename(columns={colonne: "reponse"}).dropna()
    d["reponse"] = d.reponse.astype(str).str.strip()
    d = d[d.reponse != ""].copy()
    d["reponse"] = d.reponse.map(masquer)
    d["theme"] = d.reponse.map(par_lexique)
    d["sentiment"], d["probabilite_positif"] = classer(modele, d.reponse)
    return d.round({"probabilite_positif": 3})


def tableau(d):
    t = pd.crosstab(d.theme, d.sentiment).reindex(index=[*LEXIQUE, "autre"], columns=list(COULEURS), fill_value=0)
    t["total"] = t.sum(axis=1)
    return t[t.total > 0].sort_values("total", ascending=False)


def ecrire(d, sortie):
    sortie.mkdir(parents=True, exist_ok=True)
    t = tableau(d)
    n = len(d)
    lignes = ["# Synthèse des réponses ouvertes", "",
              f"{n} réponses analysées, dont {(d.sentiment == 'incertain').sum()} au sentiment incertain et "
              f"{(d.theme == 'autre').sum()} sans thème reconnu. Ces réponses sont à relire à la main.", "",
              "| Thème | Réponses | Négatif | Incertain | Positif |", "|---|---:|---:|---:|---:|"]
    lignes += [f"| {NOMS[i]} | {r.total} | {r.negatif} | {r.incertain} | {r.positif} |" for i, r in t.iterrows()]
    lignes += ["", "## Verbatims les plus nets par thème", ""]
    for th in t.index:
        g = d[d.theme == th].sort_values("probabilite_positif")
        lignes.append(f"### {NOMS[th]}")
        for sens, choix in (("negatif", g.head(1)), ("positif", g.tail(1))):
            for r in choix[choix.sentiment == sens].reponse:
                lignes.append(f"- *{'Négatif' if sens == 'negatif' else 'Positif'}* : « {r} »")
        lignes.append("")
    (sortie / "synthese.md").write_text("\n".join(lignes), encoding="utf-8")
    d.to_csv(sortie / "reponses_codees.csv", index=False, encoding="utf-8-sig")

    v, gauche = t[::-1], 0
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(v) + 1.4))
    for c, coul in COULEURS.items():
        ax.barh([NOMS[i] for i in v.index], v[c], left=gauche, color=coul, label={"negatif": "Négatif", "positif": "Positif"}.get(c, "Incertain"))
        gauche = gauche + v[c]
    ax.set_xlabel("Nombre de réponses")
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(sortie / "themes_sentiment.png", dpi=150)
    return t


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fichier", help="CSV ou Excel exporté de Kobo")
    p.add_argument("--colonne", required=True, help="colonne contenant les réponses ouvertes")
    p.add_argument("--modele", default="modele_sentiment.joblib")
    p.add_argument("--sortie", default="resultats")
    a = p.parse_args()
    lire = pd.read_excel if a.fichier.lower().endswith(("xlsx", "xls")) else pd.read_csv
    print(ecrire(analyser(lire(a.fichier), a.colonne, joblib.load(a.modele)), Path(a.sortie)))
