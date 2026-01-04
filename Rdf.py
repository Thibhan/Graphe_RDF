"""
Module d'extraction de triplets RDF à partir de documents spaCy.
Extrait les entités, relations SVO, rôles, localisations et construit un graphe de connaissances.
"""

from __future__ import annotations
import re
import logging
from typing import Dict, List, Tuple, Optional, Set, Union
from collections import defaultdict

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from spacy.tokens import Token, Span, Doc

# Configuration du logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


def lemma_pref(tok: Token) -> str:
    """
    Retourne le lemme préféré d'un token.
    Priorité : lemme contextuel (CamemBERT) > lemme spaCy standard.
    """
    ctx = getattr(tok._, "ctx_lemma", None)
    if ctx:
        return str(ctx).strip()
    return str(tok.lemma_).strip()


def ressemble_a_valeur_ou_code(x: str) -> bool:
    """
    Détecte si une chaîne ressemble à une valeur numérique, un code ou une mesure médicale.
    
    Attention : Cette fonction est simpliste et peut rejeter des entités valides comme "COVID-19".
    TODO: Améliorer avec des patterns plus précis ou une liste blanche.
    """
    x = (x or "").strip()
    
    # Rejeter si moins de 3 caractères
    if len(x) <= 2:
        return True
    
    # Rejeter si contient un chiffre ET correspond à un pattern de mesure
    if any(c.isdigit() for c in x):
        # Vérifier si c'est une mesure médicale
        if re.search(r"\b\d+\s*(mg|ml|mmol|ng|%|°c|l/min)\b", x.lower()):
            return True
        # Si c'est juste un chiffre isolé
        if re.match(r"^\d+$", x):
            return True
    
    return False


class ExtracteurTripletsRDF:
    """
    Extracteur de triplets RDF à partir d'un document spaCy annoté.
    
    Fonctionnalités :
    - Extraction d'entités typées (PER, LOC, ORG, etc.)
    - Extraction de relations SVO (sujet-verbe-objet)
    - Extraction de rôles et professions
    - Extraction de localisations géographiques
    - Normalisation et résolution de coréférences
    """
    
    # Constantes de configuration
    INSTITUTIONS = ["faculté", "université", "hôpital", "école", "institut", "centre", "clinique"]
    VERBES_A_IGNORER = {
        
    }
    BRUIT_MED_OBJ = {"valeurs", "mesures", "taux", "niveau", "dose", "posologie"}
    BRUIT_OBJ = {"Grâce", "Selon", "Suite", "Après"}
    MARQUEURS_DISCOURS = ("grâce à ", "suite à ", "en raison de ")
    
    # Exemples pour vecteurs de professions/nationalités
    PROFESSIONS_EXEMPLES = [
        "ministre", "président", "directeur", "diplomate", "ambassadeur",
        "scientifique", "chercheur", "professeur", "ingénieur", "médecin",
        "avocat", "artiste", "musicien", "designer", "entrepreneur",
        "représentant", "ambassadrice", "chercheuse", "directrice",
    ]
    NATIONALITES_EXEMPLES = [
        "français", "allemand", "américain", "chinois", "japonais",
        "indien", "brésilien", "marocain", "nigérian", "danois",
        "française", "allemande", "américaine", "chinoise", "japonaise",
        "indienne", "brésilienne", "marocaine", "nigériane", "danoise",
        "algérien", "algérienne", "sénégalais", "sénégalaise",
    ]
    
    def __init__(self, doc: Doc):
        """
        Initialise l'extracteur avec un document spaCy annoté.
        
        Args:
            doc: Document spaCy avec entités NER et annotations syntaxiques
        """
        self.doc = doc
        self.entites = list(doc.ents)
        
        # Nettoyage et réclassification des entités NER
        self._nettoyer_entites_ner()
        
        self.person_entities = [e for e in self.entites if e.label_ in ("PER", "PERSON")]
        
        # Vecteurs moyens pour similarité cosine
        self.vecteurs_professions: Optional[np.ndarray] = None
        self.vecteurs_nationalites: Optional[np.ndarray] = None
        self._initialiser_references_vecteurs()
        
        # Entités RDF enrichies (NER + sujets/objets SVO)
        self.entites_rdf: Optional[List[Span]] = None
    
    # ==================== NETTOYAGE ET NORMALISATION ====================
    
    def _nettoyer_entites_ner(self) -> None:
        """
        Nettoie et réclassifie les entités NER :
        1. Étend les entités se terminant par "de" (ex: "faculté de médecine de" → "faculté de médecine de Lyon")
        2. Réclassifie les institutions (faculté, hôpital) de LOC → ORG
        """
        nouvelles_entites = []
        
        for ent in self.entites:
            texte = ent.text.rstrip()
            
            # Extension si l'entité se termine par "de"
            if texte.endswith(" de"):
                i = ent.end
                fin = ent.end
                
                # Avancer tant qu'on trouve des noms/propn/adj
                while i < len(self.doc) and self.doc[i].pos_ in {"NOUN", "PROPN", "ADJ"}:
                    fin = i + 1
                    i += 1
                
                # Créer une nouvelle entité étendue
                if fin > ent.end:
                    texte_complet = self.doc[ent.start:fin].text.lower()
                    
                    # Réclassifier si c'est une institution
                    nouveau_label = ent.label_
                    if any(mot in texte_complet for mot in self.INSTITUTIONS):
                        nouveau_label = "ORG"
                        logger.debug(f"Réclassification : '{texte_complet}' LOC → ORG")
                    
                    nouvelle_ent = Span(self.doc, ent.start, fin, label=nouveau_label)
                    nouvelles_entites.append(nouvelle_ent)
                else:
                    nouvelles_entites.append(ent)
            else:
                # Réclassifier les institutions existantes (ex: "hôpital Saint-Charles")
                if ent.label_ == "LOC" and any(mot in ent.text.lower() for mot in self.INSTITUTIONS):
                    logger.debug(f"Réclassification : '{ent.text}' LOC → ORG")
                    nouvelles_entites.append(Span(self.doc, ent.start, ent.end, label="ORG"))
                else:
                    nouvelles_entites.append(ent)
        
        self.entites = nouvelles_entites
        logger.info(f"Nettoyage entités : {len(self.entites)} entités après traitement")
    
    def _initialiser_references_vecteurs(self) -> None:
        """
        Initialise les vecteurs moyens pour la détection de professions et nationalités.
        Utilise les vecteurs word2vec de spaCy.
        """
        prof_vectors = [
            self.doc.vocab.get_vector(p)
            for p in self.PROFESSIONS_EXEMPLES
            if self.doc.vocab.has_vector(p)
        ]
        nat_vectors = [
            self.doc.vocab.get_vector(n)
            for n in self.NATIONALITES_EXEMPLES
            if self.doc.vocab.has_vector(n)
        ]
        
        if prof_vectors:
            self.vecteurs_professions = np.mean(prof_vectors, axis=0)
            logger.debug(f"Vecteurs professions initialisés ({len(prof_vectors)} exemples)")
        else:
            logger.warning("Aucun vecteur de profession disponible")
        
        if nat_vectors:
            self.vecteurs_nationalites = np.mean(nat_vectors, axis=0)
            logger.debug(f"Vecteurs nationalités initialisés ({len(nat_vectors)} exemples)")
        else:
            logger.warning("Aucun vecteur de nationalité disponible")
    
    # ==================== EXPANSION DE MENTIONS ====================
    
    def _est_sous_partie_de(self, petit: Span, grand: Span) -> bool:
        """
        Vérifie si le texte de 'petit' est strictement inclus dans 'grand'.
        
        Args:
            petit: Span potentiellement inclus
            grand: Span englobant
            
        Returns:
            True si petit est une sous-chaîne stricte de grand
        """
        if petit is None or grand is None:
            return False
        if not hasattr(petit, "text") or not hasattr(grand, "text"):
            return False
        
        pt = petit.text.strip()
        gt = grand.text.strip()
        
        if not pt or not gt or pt == gt:
            return False
        
        return pt in gt
    
    def _expand_n_de_gn(self, span_or_token: Union[Token, Span]) -> Span:
        """
        Étend un nom en incluant TOUS les compléments 'de ...' successifs (N/ADJ/PROPN).
        Utilise une exploration récursive de l'arbre des dépendances (nmod).
        
        Exemples :
            - "chef de service" → "chef de service"
            - "faculté de médecine de Lyon" → "faculté de médecine de Lyon"
            - "unité de soins intensifs" → "unité de soins intensifs"
        
        Args:
            span_or_token: Token ou Span à étendre
            
        Returns:
            Span étendu incluant tous les compléments "de X"
        """
        doc = self.doc
        
        # Tête nominale
        if hasattr(span_or_token, "root"):
            head = span_or_token.root
        elif hasattr(span_or_token, "i"):
            head = span_or_token
        else:
            return span_or_token
        
        if head.pos_ != "NOUN":
            return span_or_token
        
        # Inclure déterminant avant le head (ex: "le chef")
        start = head.i
        if head.i > 0 and doc[head.i - 1].pos_ == "DET":
            start = head.i - 1
        
        # Fonction récursive pour descendre dans les nmod
        def explorer_nmod(token: Token, fin_actuelle: int) -> int:
            """Explore récursivement tous les nmod d'un token."""
            for child in token.children:
                if child.dep_ == "nmod" and child.pos_ in {"NOUN", "PROPN"}:
                    # Vérifier qu'il y a bien un "de" attaché
                    a_de = any(
                        c.dep_ == "case" and c.text.lower() == "de"
                        for c in child.children
                    )
                    if not a_de:
                        continue
                    
                    # Inclure ce nmod
                    fin_actuelle = max(fin_actuelle, child.i + 1)
                    
                    # Inclure les adjectifs/noms qui suivent directement
                    i = child.i + 1
                    while i < len(doc) and doc[i].pos_ in {"NOUN", "ADJ"}:
                        fin_actuelle = max(fin_actuelle, i + 1)
                        i += 1
                    
                    # RÉCURSION : explorer les nmod de ce child
                    fin_actuelle = explorer_nmod(child, fin_actuelle)
            
            return fin_actuelle
        
        # Partir du head et explorer tous ses nmod récursivement
        end = head.i + 1
        end = explorer_nmod(head, end)
        
        return doc[start:end]
    
    # ==================== RÉSOLUTION DE CORÉFÉRENCES ====================
    
    def _resoudre_pronom_singulier(self, token_pron: Token) -> Optional[Token]:
        """
        Résout un pronom singulier (il, elle, lui) vers l'entité personne la plus proche.
        
        Args:
            token_pron: Token du pronom
            
        Returns:
            Root de l'entité personne référencée, ou None si non trouvé
            
        TODO: Vérifier le genre (masculin/féminin) pour améliorer la précision
        """
        for ent in reversed(self.person_entities):
            # Chercher dans une fenêtre de 140 tokens avant le pronom
            if ent.end <= token_pron.i and (token_pron.i - ent.end) <= 140:
                logger.debug(f"Résolution pronom '{token_pron.text}' → '{ent.text}'")
                return ent.root
        
        logger.debug(f"Pronom '{token_pron.text}' non résolu")
        return None
    
    def _resoudre_pronom_pluriel(self, token_pron: Token) -> List[Token]:
        """
        Résout un pronom pluriel (ils, elles, eux) vers les 2 dernières entités personnes.
        
        Args:
            token_pron: Token du pronom
            
        Returns:
            Liste des roots des entités personnes référencées
            
        TODO: Gérer les cas avec plus de 2 personnes mentionnées
        """
        low = token_pron.text.lower()
        if low not in {"ils", "elles", "eux"}:
            return []
        
        # Prendre toutes les personnes avant le pronom
        candidats = [ent for ent in self.person_entities if ent.end <= token_pron.i]
        if not candidats:
            return []
        
        # Prendre les 2 dernières
        candidats = candidats[-2:]
        logger.debug(f"Résolution pronom pluriel '{token_pron.text}' → {[e.text for e in candidats]}")
        return [ent.root for ent in candidats]
    
    def _expand_mention(self, token: Token) -> Union[Token, List[Token], None]:
        """
        Étend une mention de token vers l'entité complète ou résout les pronoms.
        
        Args:
            token: Token à étendre
            
        Returns:
            - Token ou Span de l'entité complète
            - Liste de tokens si pronom pluriel résolu
            - None si pas d'expansion possible
        """
        # Vérifier si le token fait partie d'une entité NER
        for ent in self.entites:
            if ent.start <= token.i < ent.end:
                return token
        
        low = token.text.lower()
        
        # Résolution pronoms singuliers
        if token.pos_ == "PRON" and low in {"il", "elle", "lui"}:
            return self._resoudre_pronom_singulier(token)
        
        # Résolution pronoms pluriels
        if token.pos_ == "PRON" and low in {"ils", "elles", "eux"}:
            candidats = self._resoudre_pronom_pluriel(token)
            if candidats:
                return candidats
        
        # Noms et noms propres : retourner tel quel
        if token.pos_ in ("PROPN", "NOUN"):
            return token
        
        return None
    
    def _dedup(self, mentions: List) -> List:
        """
        Déduplique une liste de mentions basée sur leur position dans le document.
        
        Args:
            mentions: Liste de tokens/spans
            
        Returns:
            Liste dédupliquée
        """
        seen = set()
        out = []
        for m in mentions:
            k = getattr(m, "i", None)
            if k is None:
                k = str(m)
            if k in seen:
                continue
            seen.add(k)
            out.append(m)
        return out
    
    # ==================== EXPANSION NOUN CHUNKS ====================
    
    def _expand_with_noun_chunk(self, obj: Union[Token, Span]) -> Union[Token, Span]:
        """
        Étend un token vers son noun chunk complet ou son entité NER englobante.
        
        Args:
            obj: Token ou Span à étendre
            
        Returns:
            Span étendu (noun chunk ou entité NER) ou token original
        """
        # Si c'est déjà un Span, le retourner tel quel
        if hasattr(obj, "start") and hasattr(obj, "end") and hasattr(obj, "root"):
            return obj
        
        if not hasattr(obj, "i"):
            return obj
        
        token = obj
        
        # Vérifier si le token fait partie d'une entité NER
        for ent in self.entites:
            if ent.start <= token.i < ent.end:
                return ent
        
        # Sinon, chercher le noun chunk
        try:
            for chunk in token.doc.noun_chunks:
                if chunk.start <= token.i < chunk.end:
                    return chunk
        except Exception as e:
            logger.warning(f"Erreur lors de l'extraction du noun chunk : {e}")
        
        return token
    
    def _span_tokens(self, span_or_token: Union[Token, Span]) -> Optional[Span]:
        """
        Convertit un token ou span en Span spaCy.
        
        Args:
            span_or_token: Token ou Span
            
        Returns:
            Span spaCy ou None si conversion impossible
        """
        if hasattr(span_or_token, "start") and hasattr(span_or_token, "end"):
            return self.doc[span_or_token.start:span_or_token.end]
        if hasattr(span_or_token, "i"):
            i = span_or_token.i
            return self.doc[i:i + 1]
        return None
    
    def _objet_depuis_selon(self, span_or_token: Union[Token, Span]) -> bool:
        """
        Vérifie si un objet est dominé par la préposition 'selon' dans l'arbre syntaxique.
        Utilisé pour filtrer les objets citant une source (ex: "Selon le rapport...").
        
        Args:
            span_or_token: Token ou Span à vérifier
            
        Returns:
            True si l'objet est dominé par 'selon'
        """
        span = self._span_tokens(span_or_token)
        if span is None or len(span) == 0:
            return False
        
        head = span.root
        cur = head
        
        # Remonter dans l'arbre syntaxique (max 10 niveaux)
        for _ in range(10):
            if cur.dep_ == "ROOT":
                break
            if cur.text.lower() == "selon" and cur.pos_ == "ADP":
                return True
            cur = cur.head
        
        return False
    
    # ==================== COLLECTE SUJETS/OBJETS ====================
    
    def _collect_sujets(self, verbe: Token) -> List[Union[Token, Span]]:
        """
        Collecte tous les sujets d'un verbe (nsubj, nsubj:pass, etc.).
        
        Args:
            verbe: Token du verbe
            
        Returns:
            Liste des sujets (tokens ou spans)
        """
        sujets = []
        
        for child in verbe.children:
            if "subj" in child.dep_:
                # Vérifier si le sujet fait partie d'une entité NER complète
                ent_complete = None
                for ent in self.entites:
                    if ent.start <= child.i < ent.end:
                        ent_complete = ent
                        break
                
                if ent_complete is not None:
                    sujets.append(ent_complete)
                else:
                    m = self._expand_mention(child)
                    if m is not None:
                        if isinstance(m, list):
                            sujets.extend(m)
                        else:
                            sujets.append(m)
        
        return self._dedup(sujets)
    
    def _collect_objets(self, verbe: Token) -> List[Union[Token, Span]]:
        """
        Collecte tous les objets d'un verbe (obj, iobj, obl:agent, obl:arg, etc.).
        
        Args:
            verbe: Token du verbe
            
        Returns:
            Liste des objets (tokens ou spans)
        """
        objets = []
        
        # Objets directs et indirects
        for child in verbe.children:
            if child.dep_ in ("obj", "iobj"):
                ent_complete = None
                for ent in self.entites:
                    if ent.start <= child.i < ent.end:
                        ent_complete = ent
                        break
                
                if ent_complete is not None:
                    objets.append(ent_complete)
                else:
                    m = self._expand_mention(child)
                    if m is not None:
                        if isinstance(m, list):
                            objets.extend(m)
                        else:
                            objets.append(m)
        
        # Agent passif (obl:agent)
        for t in verbe.doc:
            if t.head == verbe and t.dep_ == "obl:agent":
                m = self._expand_with_noun_chunk(t)
                if m is not None:
                    if isinstance(m, list):
                        objets.extend(m)
                    else:
                        objets.append(m)
        
        # Compléments obliques (obl:arg, obl:mod)
        PREP_A_IGNORER = ("selon",)
        for child in verbe.children:
            if child.dep_.startswith("obl") or child.dep_ == "prep":
                low = child.text.lower()
                if low in PREP_A_IGNORER:
                    continue
                
                # Chercher un nom/propn dans le subtree
                for t in child.subtree:
                    if t == child:
                        continue
                    if t.pos_ in ("PROPN", "NOUN"):
                        ent_complete = None
                        for ent in self.entites:
                            if ent.start <= t.i < ent.end:
                                ent_complete = ent
                                break
                        
                        if ent_complete is not None:
                            objets.append(ent_complete)
                        else:
                            m = self._expand_mention(t)
                            if m is not None:
                                if isinstance(m, list):
                                    objets.extend(m)
                                else:
                                    objets.append(m)
                        break
        
        return self._dedup(objets)
    
    # ==================== ENTITÉS ====================
    
    def extraire_toutes_entites_typees(self) -> Dict[str, List[str]]:
        """
        Extrait toutes les entités NER typées.
        
        Returns:
            Dictionnaire {type: [liste d'entités]}
        """
        entites_par_type = defaultdict(set)
        for ent in self.entites:
            entites_par_type[ent.label_].add(ent.text)
        return {k: sorted(list(v)) for k, v in entites_par_type.items()}
    
    def _construire_entites_rdf_depuis_relations(self, relations_svo: List[Tuple]) -> List[Span]:
        """
        Construit la liste des entités RDF enrichies (NER + sujets/objets SVO).
        
        Args:
            relations_svo: Liste des triplets (sujet, verbe, objet)
            
        Returns:
            Liste des entités RDF (Spans)
        """
        entites_rdf = list(self.entites)
        spans_vus = set((e.start, e.end) for e in entites_rdf)
        
        for s, v, o in relations_svo:
            for span in (s, o):
                if hasattr(span, "start") and hasattr(span, "end"):
                    key = (span.start, span.end)
                    if key not in spans_vus:
                        entites_rdf.append(span)
                        spans_vus.add(key)
        
        return entites_rdf
    
    def extraire_entites_rdf(self) -> Dict[str, List[str]]:
        """
        Extrait les entités RDF enrichies (NER + entités issues des relations SVO).
        
        Returns:
            Dictionnaire {type: [liste d'entités]}
        """
        if self.entites_rdf is None:
            return self.extraire_toutes_entites_typees()
        
        entites_par_type = defaultdict(set)
        
        # Entités NER
        for ent in self.entites:
            entites_par_type[ent.label_].add(ent.text)
        
        # Entités issues des relations SVO (typées comme "Thing")
        for span in self.entites_rdf:
            if span in self.entites:
                continue
            entites_par_type["Thing"].add(span.text)
        
        return {k: sorted(list(v)) for k, v in entites_par_type.items()}
    
    def normaliser_entites_ml(self) -> Dict[str, str]:
        """
        Normalise les entités personnes (ex: "Jean" → "Jean Dupont").
        
        Returns:
            Dictionnaire de mapping {nom_court: nom_complet}
        """
        personnes = [ent for ent in self.entites if ent.label_ in ("PER", "PERSON")]
        mapping: Dict[str, str] = {}
        
        for i, p1 in enumerate(personnes):
            for p2 in personnes[i + 1:]:
                if p1.text == p2.text:
                    continue
                if p1.text in p2.text:
                    mapping[p1.text] = p2.text
                elif p2.text in p1.text:
                    mapping[p2.text] = p1.text
        
        return mapping
    
    # ==================== LOCALISATIONS ====================
    
    def extraire_localisations_ml(self) -> Dict[str, List[str]]:
        """
        Extrait les localisations géographiques associées aux personnes.
        Utilise une fenêtre de contexte de ±1 phrase.
        
        CORRECTION : Extrait uniquement les vraies villes (pas les institutions comme "faculté de médecine de Lyon").
        
        Returns:
            Dictionnaire {nom_personne: [liste de lieux]}
        """
        locs = defaultdict(set)
        sents = list(self.doc.sents)
        sent_index = {sent: i for i, sent in enumerate(sents)}
        
        # Construire les lieux par phrase
        lieux_par_phrase = []
        for sent in sents:
            lieux = []
            for e in self.entites:
                if e.label_ in ("LOC", "GPE") and e.start >= sent.start and e.end <= sent.end:
                    # Si c'est une institution, extraire juste la ville (dernier PROPN)
                    if any(mot in e.text.lower() for mot in self.INSTITUTIONS):
                        for tok in reversed(list(e)):
                            if tok.pos_ == "PROPN":
                                lieux.append(tok.text)
                                logger.debug(f"Localisation institution : '{e.text}' → '{tok.text}'")
                                break
                    else:
                        lieux.append(e.text)
            lieux_par_phrase.append(lieux)
        
        WINDOW = 1
        
        for ent in self.entites:
            if ent.label_ not in ("PER", "PERSON"):
                continue
            
            sent = ent.sent
            i = sent_index.get(sent, None)
            if i is None:
                continue
            
            # Chercher dans une fenêtre de ±WINDOW phrases
            for j in range(max(0, i - WINDOW), min(len(sents), i + WINDOW + 1)):
                for l in lieux_par_phrase[j]:
                    locs[ent.text].add(l)
        
        return {k: sorted(list(v)) for k, v in locs.items()}
    
    # ==================== RÔLES ET PROFESSIONS ====================
    
    def _cos(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """
        Calcule la similarité cosine entre deux vecteurs.
        
        Args:
            v1, v2: Vecteurs numpy
            
        Returns:
            Similarité cosine (entre 0 et 1)
        """
        try:
            return float(cosine_similarity([v1], [v2])[0][0])
        except Exception as e:
            logger.warning(f"Erreur calcul cosine : {e}")
            return 0.0
    
    def extraire_roles_professions(self) -> Dict[str, List[str]]:
        """
        Extrait les rôles, professions et nationalités des personnes.
        Utilise :
        - Patterns regex pour détecter les professions/nationalités après le nom
        - Patterns syntaxiques (rejoindre équipe, travailler chez)
        - Similarité cosine avec vecteurs de référence
        
        Returns:
            Dictionnaire {nom_personne: [liste de rôles]}
        """
        out = defaultdict(set)
        emploi_patterns = defaultdict(set)
        
        for ent in self.entites:
            if ent.label_ not in ("PER", "PERSON"):
                continue
            
            sent = ent.sent
            tokens_sent = list(sent)
            sent_text = sent.text.lower()
            ent_text = ent.text
            
            # === PATTERNS REGEX ===
            if ent_text in sent.text:
                idx = sent.text.index(ent_text)
                after_name = sent.text[idx + len(ent_text):].lower()
                
                # Professions
                professions = r"(ingénieur|directeur|directrice|chercheuse?|scientifique|professeur|médecin|avocat|ministre)"
                prof_match = re.search(professions, after_name)
                if prof_match:
                    out[ent_text].add(prof_match.group(1))
                    logger.debug(f"Profession détectée : {ent_text} → {prof_match.group(1)}")
                
                # Nationalités
                nationalites = r"(franco-algérien(?:ne)?|sénégalais(?:e)?|français(?:e)?|américain(?:e)?|italien(?:ne)?)"
                nat_match = re.search(nationalites, after_name)
                if nat_match:
                    out[ent_text].add(f"nationalité:{nat_match.group(1)}")
                    logger.debug(f"Nationalité détectée : {ent_text} → {nat_match.group(1)}")
            
            # === PATTERNS SYNTAXIQUES ===
            
            # Pattern "rejoindre l'équipe de X"
            if "rejoint" in sent_text or "rejoindre" in sent_text:
                if "équipe" in sent_text or "team" in sent_text:
                    for org_ent in sent.ents:
                        if org_ent.label_ == "ORG" and org_ent != ent:
                            emploi_patterns[ent.text].add(f"memberOf:{org_ent.text}")
                            logger.debug(f"Membre de : {ent_text} → {org_ent.text}")
            
            # Pattern "travailler à/chez X"
            if "travaille" in sent_text or "travailler" in sent_text:
                for org_ent in sent.ents:
                    if org_ent.label_ == "ORG" and org_ent != ent:
                        emploi_patterns[ent.text].add(f"worksFor:{org_ent.text}")
                        logger.debug(f"Travaille pour : {ent_text} → {org_ent.text}")
            
            # Pattern "chez/à + ORG"
            for tok in tokens_sent:
                if tok.text.lower() in ("chez", "à"):
                    # Chercher une ORG dans les 5 tokens suivants
                    for i in range(tok.i + 1, min(tok.i + 5, len(tokens_sent))):
                        candidate = tokens_sent[i - sent.start]
                        for org_ent in sent.ents:
                            if org_ent.label_ == "ORG" and org_ent.start == candidate.i:
                                emploi_patterns[ent.text].add(f"worksFor:{org_ent.text}")
                                logger.debug(f"Travaille à : {ent_text} → {org_ent.text}")
                                break
            
            # === SIMILARITÉ VECTORIELLE ===
            
            for tok in sent:
                # Ignorer les tokens après la personne ou trop loin
                if tok.i >= ent.start:
                    continue
                if abs(tok.i - ent.start) > 10:
                    continue
                
                # Professions (noms)
                if tok.pos_ == "NOUN" and tok.has_vector and self.vecteurs_professions is not None:
                    sim = self._cos(tok.vector, self.vecteurs_professions)
                    if sim > 0.45:
                        out[ent_text].add(tok.text.lower())
                        logger.debug(f"Profession par vecteur : {ent_text} → {tok.text} (sim={sim:.2f})")
                
                # Nationalités (adjectifs)
                if tok.pos_ == "ADJ" and tok.has_vector and self.vecteurs_nationalites is not None:
                    sim = self._cos(tok.vector, self.vecteurs_nationalites)
                    if sim > 0.50:
                        out[ent_text].add(f"nationalité:{tok.text.lower()}")
                        logger.debug(f"Nationalité par vecteur : {ent_text} → {tok.text} (sim={sim:.2f})")
        
        # Fusionner les patterns d'emploi
        for person, relations in emploi_patterns.items():
            out[person].update(relations)
        
        return {k: sorted(list(v)) for k, v in out.items()}
    
    # ==================== EXTRACTION SVO ====================
    
    def extraire_relations_svo_ml(self) -> List[Tuple[Union[Token, Span], Token, Union[Token, Span]]]:
        """
        Extrait les relations sujet-verbe-objet (SVO) du document.

        Fonctionnalités :
        - Détection des verbes et auxiliaires
        - Expansion des sujets/objets vers entités complètes
        - Résolution des pronoms
        - Gestion du passif (inversion sujet/agent)
        - Filtrage du bruit (valeurs numériques, marqueurs de discours, etc.)

        Returns:
            Liste de triplets (sujet, verbe, objet)
        """
        relations: List[Tuple[Union[Token, Span], Token, Union[Token, Span]]] = []
        relations_vues: Set[Tuple[str, str, str]] = set()

        def flatten_mentions(mentions: List) -> List:
            """Aplatit les listes de mentions (gère les pronoms pluriels)."""
            out = []
            for m in mentions:
                if isinstance(m, list):
                    out.extend(m)
                else:
                    out.append(m)
            return out

        logger.info("=== Début extraction SVO ===")
        for sent in self.doc.sents:
            logger.debug(f"PHRASE: {sent.text}")

            # 1) Trouver tous les verbes "candidats"
            verbes = []
            for tok in sent:
                if tok.pos_ not in ("VERB", "AUX"):
                    continue

                vlemma = lemma_pref(tok).lower()

                # Verbes à ignorer (très génériques ou auxiliaires vides)
                if vlemma in self.VERBES_A_IGNORER:
                    # On garde quand même si c'est la tête d'une expression plus riche
                    has_lexical_child = any(
                        child.pos_ in ("VERB", "ADJ")
                        and child.dep_ in ("xcomp", "ccomp", "ROOT", "conj")
                        for child in tok.children
                    )
                    if has_lexical_child:
                        logger.debug(f"  VERBE auxiliaire ignoré: {tok.text} ({vlemma})")
                        continue
                    logger.debug(f"  VERBE vide gardé comme tête: {tok.text} ({vlemma})")

                logger.debug(f"  VERBE candidat: {tok.text} (lemma={vlemma})")
                verbes.append(tok)

            # 2) Pour chaque verbe, trouver sujets et objets
            for verbe in verbes:
                vlemma = lemma_pref(verbe).lower()

                # a) Sujets
                sujets = self._collect_sujets(verbe)
                if not sujets:
                    continue

                # b) Objets directs / compléments
                objets = self._collect_objets(verbe)
                logger.debug(
                     "  SUJETS bruts: " + ", ".join(getattr(s, "text", str(s)) for s in sujets) or "∅"
                )
                logger.debug(
                    "  OBJETS bruts: " + ", ".join(getattr(o, "text", str(o)) for o in objets) or "∅"
                )

                # Agent passif (obl:agent)
                agent_passif = None
                for t in sent:
                    if t.head == verbe and t.dep_ == "obl:agent":
                        agent_span = self._expand_with_noun_chunk(t)
                        agent_span = self._expand_n_de_gn(agent_span)
                        logger.debug(
                            f"  Agent passif brut: {t.text} → {getattr(agent_span, 'text', str(agent_span))}"
                        )
                        agent_passif = agent_span
                        break

                if agent_passif is not None:
                    logger.debug(
                        f"  Agent passif détecté: {getattr(agent_passif, 'text', str(agent_passif))}"
                    )

                # Retirer les objets qui sont des sous-parties de l'agent passif
                if agent_passif is not None:
                    nouveaux_objets = []
                    for o in objets:
                        if self._est_sous_partie_de(o, agent_passif):
                            logger.debug(
                                f"    Objet retiré (sous-partie de l'agent): "
                                f"{getattr(o, 'text', str(o))}"
                            )
                            continue
                        nouveaux_objets.append(o)
                    objets = nouveaux_objets
                else:
                    logger.debug("  Pas d'agent passif détecté")

                if not objets:
                    continue

                # Expansion sujets / objets
                sujets_ext = []
                for s in sujets:
                    if hasattr(s, "i"):
                        s2 = self._expand_with_noun_chunk(s)
                        s2 = self._expand_n_de_gn(s2)
                        logger.debug(
                            f"  SUJET expand: '{getattr(s, 'text', str(s))}' → '{getattr(s2, 'text', str(s2))}'"
                        )
                        sujets_ext.append(s2)
                    else:
                        sujets_ext.append(s)
                sujets = self._dedup(sujets_ext)
                logger.debug(
                    "  SUJETS après expand: "
                    + ", ".join(getattr(s, "text", str(s)) for s in sujets)
                )

                # Remonter les objets vers entités NER si possible
                objets_filtres = []
                for o in objets:
                    ent_complete = None
                    for ent in self.entites:
                        if hasattr(o, "i") and ent.start <= o.i < ent.end:
                            ent_complete = ent
                            break
                    if ent_complete is not None:
                        logger.debug(
                            f"  OBJET remonté vers entité: "
                            f"{getattr(o, 'text', str(o))} → {ent_complete.text}"
                        )
                        objets_filtres.append(ent_complete.root)
                    else:
                        objets_filtres.append(o)
                objets = objets_filtres
                logger.debug(
                    "  OBJETS après remontée entités: "
                    + ", ".join(getattr(o, "text", str(o)) for o in objets)
                )

                # Expansion objets
                objets_ext = []
                for o in objets:
                    if hasattr(o, "i"):
                        o2 = self._expand_with_noun_chunk(o)
                        o2 = self._expand_n_de_gn(o2)
                        logger.debug(
                            f"  OBJET expand: '{getattr(o, 'text', str(o))}' → '{getattr(o2, 'text', str(o2))}'"
                        )
                        objets_ext.append(o2)
                    else:
                        objets_ext.append(o)
                objets = self._dedup(objets_ext)
                logger.debug(
                    "  OBJETS après expand: "
                    + ", ".join(getattr(o, "text", str(o)) for o in objets)
                )

                # Inversion passif : nsubj:pass + agent → sujet logique
                if agent_passif is not None:
                    nouveaux_sujets = []
                    nouveaux_objets = []
                    for s in sujets:
                        stoken = s.root if hasattr(s, "root") else s
                        if getattr(stoken, "dep_", "") == "nsubj:pass":
                            logger.debug(
                                f"  Inversion passif: sujet='{getattr(s, 'text', str(s))}', "
                                f"agent='{getattr(agent_passif, 'text', str(agent_passif))}'"
                            )
                            nouveaux_sujets.append(agent_passif)
                            nouveaux_objets.append(s)
                        else:
                            nouveaux_sujets.append(s)
                    if nouveaux_objets:
                        objets.extend(nouveaux_objets)
                    sujets = self._dedup(nouveaux_sujets)

                # Construction des triplets
                for s in sujets:
                    for o in objets:
                        if s is None or o is None:
                            logger.debug("  Skip: sujet ou objet None")
                            continue

                        stxt = getattr(s, "text", str(s)).strip()
                        otxt = getattr(o, "text", str(o)).strip()

                        # Filtre 1 : valeurs / codes
                        if ressemble_a_valeur_ou_code(stxt) or ressemble_a_valeur_ou_code(otxt):
                            logger.debug("  Rejet: valeur/code détecté")
                            continue

                        # Filtre 2 : objet dominé par 'selon'
                        if self.objet_de_puis_selon(o):
                            logger.debug("  Rejet: objet dominé par 'selon'")
                            continue

                        cle = (stxt, vlemma, otxt)
                        if cle in relations_vues:
                            continue
                        relations_vues.add(cle)

                        logger.debug(f"  Triplet AJOUT: ({stxt}, {vlemma}, {otxt})")
                        relations.append((s, verbe, o))

        logger.info(f"=== Fin extraction SVO | {len(relations)} relations ===")
        return relations



# ==================== FONCTION PRINCIPALE ====================

def extraire_triplets_complets(doc: Doc) -> Dict[str, any]:
    """
    Fonction principale d'extraction de triplets RDF à partir d'un document spaCy.
    
    Args:
        doc: Document spaCy annoté avec NER et dépendances syntaxiques
        
    Returns:
        Dictionnaire contenant :
        - relations_svo : Liste des triplets (sujet, verbe, objet)
        - roles : Rôles et professions des personnes
        - localisations : Localisations géographiques des personnes
        - entites_typees : Entités NER + entités issues des relations
        - normalisation_personnes : Mapping des noms courts vers noms complets
    """
    try:
        ext = ExtracteurTripletsRDF(doc)
        
        # Extraction des relations SVO (doit être fait en premier pour construire entites_rdf)
        relations = ext.extraire_relations_svo_ml()
        
        return {
            "relations_svo": relations,
            "roles": ext.extraire_roles_professions(),
            "localisations": ext.extraire_localisations_ml(),
            "entites_typees": ext.extraire_entites_rdf(),
            "normalisation_personnes": ext.normaliser_entites_ml(),
        }
    
    except Exception as e:
        logger.error(f"Erreur lors de l'extraction des triplets : {e}", exc_info=True)
        raise



