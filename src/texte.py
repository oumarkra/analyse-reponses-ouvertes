"""Nettoyage du texte et protection des données personnelles."""
import re
import unicodedata

MOTS_VIDES = set("""a ai ainsi alors au aucun aux avec avoir bien c ca car ce ces cet cette chaque comme d dans de depuis des
deux devant donc du elle elles en encore est et etait etaient ete etre eu eux fait faire il ils j je jusqu l la le les leur
leurs lui m ma maintenant mais me meme mes moi moins mon n ne nos notre nous on ont ou par parce pas pendant personne plus
pour pouvoir presque qu quand que qui rien s sa sans se ses si son sont sur ta te tout toute toutes tous toujours tres trop
tu un une va vers vient viennent vous y""".split())

COURRIEL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
TELEPHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\d{2}[ .-]?){3,5}\d{0,2}(?!\w)")


def masquer(texte: str) -> str:
    """Masque les courriels et les numéros de téléphone. Les noms de personnes ne sont pas détectés."""
    texte = COURRIEL.sub("[courriel]", texte)
    return TELEPHONE.sub(lambda m: "[téléphone]" if len(re.sub(r"\D", "", m.group())) >= 8 else m.group(), texte)


def normaliser(texte: str) -> str:
    """Minuscules, sans accents, espaces réguliers."""
    t = unicodedata.normalize("NFKD", texte.lower())
    t = "".join(c for c in t if not unicodedata.combining(c)).replace("’", "'").replace("œ", "oe")
    return re.sub(r"\s+", " ", t).strip()


def mots(texte: str) -> list[str]:
    """Mots utiles pour les thèmes, ramenés à une racine approximative."""
    bruts = re.findall(r"[a-z]{3,}", normaliser(texte).replace("'", " "))
    return [racine(m) for m in bruts if m not in MOTS_VIDES]


def racine(mot: str) -> str:
    for fin in ("ements", "ement", "ations", "ation", "ees", "es", "s", "x", "ee", "e"):
        if mot.endswith(fin) and len(mot) - len(fin) >= 4:
            return mot[: -len(fin)]
    return mot
