# but d'utliser du Ml pour transformer du texte brut en rdf

#on va utiliser spacy pour transformer notre texte bruit pour les convertir
import spacy
from langdetect import detect, detect_langs, LangDetectException  # on bessoin decter la langues pour utiliser le bon model de spacy

# on prendera que français pour le choix du model
texte_court = "Bonjour"
langues = detect_langs(texte_court)
print(langues)
# derteminer la bonne langue qui est utiliser dans le texte brut

class SelectionModelSpacy:
    def __init__(self,seuil_confiance=0.7, langue_def="fr"):
        self.seuil_confiance = seuil_confiance
        self.langue_def = langue_def
        self.model_list=  {'fr': 'fr_core_news_lg', 'en': 'en_core_web_lg', 'de': 'de_core_news_lg', 'es': 'es_core_news_lg', 'it': 'it_core_news_lg', 'pt': 'pt_core_news_lg', 'nl': 'nl_core_news_lg', 'el': 'el_core_news_lg', 'zh': 'zh_core_web_lg', 'ja': 'ja_core_news_lg', 'ko': 'ko_core_news_lg', 'da': 'da_core_news_lg', 'fi': 'fi_core_news_lg', 'nb': 'nb_core_news_lg', 'sv': 'sv_core_news_lg', 'pl': 'pl_core_news_lg', 'ru': 'ru_core_news_lg', 'uk': 'uk_core_news_lg', 'hr': 'hr_core_news_lg', 'mk': 'mk_core_news_lg', 'ca': 'ca_core_news_lg', 'ro': 'ro_core_news_lg', 'lt': 'lt_core_news_lg'}

        def detecter_langue(self, texte, top_n =3):
            try:
                 resultats = detect_langs(texte)
                 langues_proba = [(lang.lang, lang.prob) for lang in resultats[:top_n]]
                 return langues_proba
            except LangDetectException:
                 return [(self.langue_defaut, 1.0)]
        def choisi_langue(self, texte, afficher_details=True):
            langues_detecter = detecter_langue(texte)
            langue_principale, proba_principale = max(langues_detecter, key=lambda x: x[1])
            cles = self.model_list.keys()
            if langue_principale in cles and proba_principale >= self.seuil_confiance:
                model =self.model_list.get(langue_principale)
            else :
                model = 'fr_core_news_lg'

            return model

        def charger_model(self, texte):
            mod = choisi_langue(texte)
            charge= spacy.load(mod)

