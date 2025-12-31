import spacy
from langdetect import detect_langs, LangDetectException

class SelectionModelSpacy:
    """
    Sélectionne et charge automatiquement un modèle spaCy
    en fonction de la langue détectée dans le texte.
    """
    def __init__(self, seuil_confiance: float = 0.7, langue_def: str = "fr"):
        self.seuil_confiance = seuil_confiance
        self.langue_def = langue_def
        self.model_list = {
            'fr': 'fr_core_news_lg',
            'en': 'en_core_web_lg',
        }
        # Cache pour éviter de recharger les modèles
        self._cache_models = {}

    def detecter_langue(self, texte: str, top_n: int = 3):
        """
        Retourne une liste [(lang, probabilité), ...].
        """
        try:
            resultats = detect_langs(texte)
            langues_proba = [(lang.lang, lang.prob) for lang in resultats[:top_n]]
            return langues_proba
        except LangDetectException:
            return [(self.langue_def, 1.0)]

    def choisir_modele(self, texte: str, afficher_details: bool = False) -> str:
        """
        Choisit le nom du modèle spaCy à charger en fonction de la langue principale.
        """
        langues_detectees = self.detecter_langue(texte)
        langue_principale, proba_principale = max(langues_detectees, key=lambda x: x[1])
        
        if afficher_details:
            print(f"Langues détectées : {langues_detectees}")
            print(f"Langue principale : {langue_principale} (p={proba_principale:.2f})")
        
        if langue_principale in self.model_list and proba_principale >= self.seuil_confiance:
            modele = self.model_list[langue_principale]
        else:
            modele = self.model_list.get(self.langue_def, 'fr_core_news_lg')
        
        return modele

    def charger_modele(self, texte: str, afficher_details: bool = False):
        """
        Charge et retourne le pipeline spaCy adapté au texte (avec cache).
        """
        modele = self.choisir_modele(texte, afficher_details=afficher_details)
        
        # Utiliser le cache si le modèle est déjà chargé
        if modele not in self._cache_models:
            if afficher_details:
                print(f"Chargement du modèle {modele}...")
            self._cache_models[modele] = spacy.load(modele)
        else:
            if afficher_details:
                print(f"Modèle {modele} déjà en cache")
        
        return self._cache_models[modele]


def annoter_texte(texte: str):
    """
    Fonction utilitaire : détecte la langue, charge le bon modèle
    et retourne l'objet Doc spaCy.
    """
    selector = SelectionModelSpacy()
    nlp = selector.charger_modele(texte, afficher_details=True)
    doc = nlp(texte)
    return doc


if __name__ == "__main__":
    texte_court = "Bonjour, je m'appelle Alice et je vis à Paris."
    doc = annoter_texte(texte_court)
    print("Tokens :", [t.text for t in doc])
    print("Entités :", [(ent.text, ent.label_) for ent in doc.ents])
