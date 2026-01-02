import spacy
from pathlib import Path
from langdetect import detect_langs, LangDetectException

from spacy.tokens import Token

# Stocke le lemme "contextuel" (CamemBERT) sur les tokens du doc NER
Token.set_extension("ctx_lemma", default=None, force=True)


class SelectionModelSpacy:
    """
    Sélectionne et charge automatiquement un modèle spaCy en fonction de la langue détectée.
    Ajoute optionnellement un EntityRuler (gazetteer) via patterns.jsonl.
    """

    def __init__(self, seuil_confiance: float = 0.7, langue_def: str = "fr"):
        self.seuil_confiance = seuil_confiance
        self.langue_def = langue_def
        self.model_list = {
            "fr": "fr_core_news_lg",
            "en": "en_core_web_lg",
        }
        self._cache_models = {}
        self._cache_trf = {}

    def detecter_langue(self, texte: str, top_n: int = 3):
        try:
            resultats = detect_langs(texte)
            return [(lang.lang, lang.prob) for lang in resultats[:top_n]]
        except LangDetectException:
            return [(self.langue_def, 1.0)]

    def choisir_modele(self, texte: str, afficher_details: bool = False) -> str:
        langues_detectees = self.detecter_langue(texte)
        langue_principale, proba_principale = max(langues_detectees, key=lambda x: x[1])

        if afficher_details:
            print(f"Langues détectées : {langues_detectees}")
            print(f"Langue principale : {langue_principale} (p={proba_principale:.2f})")

        if langue_principale in self.model_list and proba_principale >= self.seuil_confiance:
            return self.model_list[langue_principale]

        return self.model_list.get(self.langue_def, "fr_core_news_lg")

    def _ajouter_entity_ruler(self, nlp, patterns_path: str | None):
        if "entity_ruler" in nlp.pipe_names:
            return nlp

        if "ner" in nlp.pipe_names:
            ruler = nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})
        else:
            ruler = nlp.add_pipe("entity_ruler", config={"overwrite_ents": True})

        if patterns_path:
            p = Path(patterns_path)
            if p.exists():
                ruler.from_disk(p)

        return nlp

    def charger_modele(
        self,
        texte: str,
        afficher_details: bool = False,
        patterns_path: str | None = "patterns.jsonl",
    ):
        modele = self.choisir_modele(texte, afficher_details=afficher_details)

        if modele not in self._cache_models:
            if afficher_details:
                print(f"Chargement du modèle {modele}...")

            nlp = spacy.load(modele)
            nlp = self._ajouter_entity_ruler(nlp, patterns_path=patterns_path)

            if afficher_details:
                print("Pipes:", nlp.pipe_names)

            self._cache_models[modele] = nlp
        else:
            if afficher_details:
                print(f"Modèle {modele} déjà en cache")

        return self._cache_models[modele]

    def charger_modele_trf_fr(self, afficher_details: bool = False):
        """
        Charge fr_dep_news_trf (CamemBERT) uniquement.
        """
        name = "fr_dep_news_trf"
        if name not in self._cache_trf:
            if afficher_details:
                print(f"Chargement du modèle {name} (transformer)...")
            self._cache_trf[name] = spacy.load(name)
        return self._cache_trf[name]


def annoter_texte(texte: str, patterns_path: str | None = "patterns.jsonl"):
    selector = SelectionModelSpacy()
    nlp_ner = selector.charger_modele(texte, afficher_details=True, patterns_path=patterns_path)
    doc_ner = nlp_ner(texte)

    # Ajout lemmes contextuels FR via CamemBERT (alignement par offsets exacts)
    # Si le modèle n'est pas dispo (non installé), on n'échoue pas: on laisse ctx_lemma=None
    try:
        if nlp_ner.meta.get("lang") == "fr":
            nlp_trf = selector.charger_modele_trf_fr(afficher_details=True)
            doc_trf = nlp_trf(texte)

            trf_by_span = {(t.idx, t.idx + len(t)): t.lemma_ for t in doc_trf}
            for t in doc_ner:
                t._.ctx_lemma = trf_by_span.get((t.idx, t.idx + len(t)))
    except Exception:
        pass

    return doc_ner


if __name__ == "__main__":
    texte_court = "Karim Benali vit à Bordeaux."
    doc = annoter_texte(texte_court)

    print("\n--- DEBUG LEMMES (vit) ---")
    for t in doc:
        if t.text.lower() == "vit":
            print("TEXT:", t.text, "| SPACY:", t.lemma_, "| CTX:", getattr(t._, "ctx_lemma", None))
