"""Deux façons d'attribuer un thème : un lexique métier et un modèle appris."""
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from texte import mots, racine

LEXIQUE = {
    "eau": "eau forage pompe puits borne robinet latrine marigot assainissement hygiene seau",
    "sante": "sante medicament infirmier infirmiere docteur medecin maternite vaccin hopital dispensaire moustiquaire "
             "paludisme soin consultation ambulance maladie grossesse nutrition",
    "ecole": "ecole classe eleve enseignant maitre cantine scolaire scolarite college lycee livre alphabetisation examen bourse",
    "routes": "route piste pont transport bitumage goudron camion voirie carrefour vehicule moto trajet",
    "revenus": "revenu cacao semence credit engrais recolte emploi commerce marche vendre prime epargne elevage argent prix "
               "rendement metier salaire",
    "gouvernance": "comite reunion beneficiaire plainte chef transparence compte decision consulter participation promesse "
                   "cotisation responsable",
}
_RACINES = {t: {racine(m) for m in l.split()} for t, l in LEXIQUE.items()}


def par_lexique(texte: str) -> str:
    """Thème dont le plus de mots apparaissent ; « autre » si aucun ne correspond."""
    compte = Counter({t: sum(m in r for m in mots(texte)) for t, r in _RACINES.items()})
    theme, n = compte.most_common(1)[0]
    return theme if n else "autre"


def modele_appris():
    """Classification à partir d'exemples déjà codés à la main."""
    return make_pipeline(TfidfVectorizer(tokenizer=mots, token_pattern=None, lowercase=False, sublinear_tf=True),
                         LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))
