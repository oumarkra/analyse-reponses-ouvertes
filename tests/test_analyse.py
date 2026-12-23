import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from rapport import analyser, ecrire, tableau  # noqa: E402
from sentiment import classer, construire  # noqa: E402
from texte import masquer, mots, normaliser  # noqa: E402
from themes import par_lexique  # noqa: E402


class FauxModele:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, x):
        import numpy as np
        return np.array([[1 - self.p[i % len(self.p)], self.p[i % len(self.p)]] for i in range(len(x))])


def test_masque_les_donnees_personnelles():
    t = masquer("Appelez-moi au 07 08 09 10 11 ou +225 0708091011, awa@exemple.ci")
    assert "07" not in t and "@" not in t
    assert t.count("[téléphone]") == 2


def test_garde_les_petits_nombres():
    assert masquer("Il y a 100 élèves depuis 2024") == "Il y a 100 élèves depuis 2024"


def test_normalisation():
    assert normaliser("  L’Élève  a réussi ") == "l'eleve a reussi"
    assert mots("Les enseignants") == mots("enseignant")


def test_themes():
    assert par_lexique("La pompe du forage est cassée") == "eau"
    assert par_lexique("Le prix du cacao est trop bas") == "revenus"
    assert par_lexique("Rien à signaler") == "autre"


def test_zone_incertaine():
    assert classer(FauxModele([0.05, 0.5, 0.95]), ["a", "b", "c"])[0] == ["negatif", "incertain", "positif"]


def test_rapport_complet(tmp_path):
    df = pd.DataFrame({"q": ["Le forage est en panne", None, "  ", "La route est belle, 0708091011", "Rien"]})
    d = analyser(df, "q", FauxModele([0.05, 0.95, 0.5]))
    assert len(d) == 3 and tableau(d).total.sum() == 3
    ecrire(d, tmp_path)
    texte = (tmp_path / "synthese.md").read_text(encoding="utf-8")
    assert "3 réponses analysées" in texte and "0708091011" not in texte


def test_le_modele_apprend():
    x = ["film excellent et superbe"] * 10 + ["film nul et ennuyeux"] * 10
    m = construire().set_params(tfidfvectorizer__min_df=1, tfidfvectorizer__max_df=1.0).fit(x, [1] * 10 + [0] * 10)
    assert list(m.predict(["superbe", "ennuyeux"])) == [1, 0]
