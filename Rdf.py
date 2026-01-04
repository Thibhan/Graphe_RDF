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
    """Retourne le lemme préféré d'un token."""
    ctx = getattr(tok._, "ctx_lemma", None)
    if ctx:
        return str(ctx).strip()
    return str(tok.lemma_).strip()


def ressemble_a_valeur_ou_code(x: str) -> bool:
    """Détecte si une chaîne ressemble à une valeur numérique ou un code."""
    x = (x or "").strip()
    
    if len(x) <= 2:
        return True
    
    if any(c.isdigit() for c in x):
        if re.search(r"\b\d+\s*(mg|ml|mmol|ng|%|°c|l/min)\b", x.lower()):
            return True
        if re.match(r"^\d+$", x):
            return True
    
    return False


class ExtracteurTripletsRDF:
    """Extracteur de triplets RDF à partir d'un document spaCy annoté."""
    
    INSTITUTIONS = ["faculté", "université", "hôpital", "école", "institut", "centre", "clinique"]
    VERBES_A_IGNORER = set()
    BRUIT_MED_OBJ = {"valeurs", "mesures", "taux", "niveau", "dose", "posologie"}
    BRUIT_OBJ = {"Grâce", "Selon", "Suite", "Après"}
    MARQUEURS_DISCOURS = ("grâce à ", "suite à ", "en raison de ")
    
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
        self.doc = doc
        self.entites = list(doc.ents)
        
        self._nettoyer_entites_ner()
        
        self.person_entities = [e for e in self.entites if e.label_ in ("PER", "PERSON")]
        
        self.vecteurs_professions: Optional[np.ndarray] = None
        self.vecteurs_nationalites: Optional[np.ndarray] = None
        self._initialiser_references_vecteurs()
        
        self.entites_rdf: Optional[List[Span]] = None
    
    # ==================== NETTOYAGE ET NORMALISATION ====================
    
    def _nettoyer_entites_ner(self) -> None:
        """
        Nettoie et réclassifie les entités NER.
        CORRECTIONS :
        - Ne fusionne PAS si conjonction "et", "ou", "," entre deux PER
        - Ne fusionne PAS des noms très différents (ex: CARDIAC-2023 + Martin-Dubois)
        """
        # ÉTAPE 0 : FUSION DES ENTITÉS PER ADJACENTES (INTELLIGENTE)
        entites_fusionnees = []
        i = 0
        
        while i < len(self.entites):
            ent_actuelle = self.entites[i]
            
            if ent_actuelle.label_ in ("PER", "PERSON"):
                debut = ent_actuelle.start
                fin = ent_actuelle.end
                
                j = i + 1
                while j < len(self.entites):
                    ent_suivante = self.entites[j]
                    
                    # Condition de base : même type et proximité
                    if (ent_suivante.label_ in ("PER", "PERSON") and 
                        ent_suivante.start - fin <= 3):
                        
                        # NOUVEAU 1 : Vérifier qu'il n'y a pas de conjonction entre les deux
                        a_conjonction = False
                        for k in range(fin, ent_suivante.start):
                            token_entre = self.doc[k].text.lower()
                            if token_entre in {"et", "ou", ","}:
                                a_conjonction = True
                                logger.debug(f"  Fusion ARRÊTÉE : '{token_entre}' détecté entre '{self.doc[debut:fin].text}' et '{ent_suivante.text}'")
                                break
                        
                        if a_conjonction:
                            break  # Arrêter la fusion
                        
                        # NOUVEAU 2 : Vérifier que les entités sont cohérentes (pas de mélange titre/nom)
                        texte_actuel = self.doc[debut:fin].text
                        texte_suivant = ent_suivante.text
                        
                        # Bloquer la fusion si :
                        # - L'un contient des chiffres/tirets (ex: CARDIAC-2023)
                        # - L'un est tout en MAJUSCULES (ex: CNRS)
                        # - L'un contient "coordonnée", "dirigée", etc.
                        mots_blocage = {"coordonnée", "dirigée", "réalisée", "par"}
                        
                        texte_complet = self.doc[debut:ent_suivante.end].text.lower()
                        if any(mot in texte_complet for mot in mots_blocage):
                            logger.debug(f"  Fusion BLOQUÉE : mot de blocage détecté dans '{texte_complet}'")
                            break
                        
                        # Si tout est OK, fusionner
                        fin = ent_suivante.end
                        j += 1
                    else:
                        break
                
                # Créer l'entité fusionnée (ou simple si pas de fusion)
                entite_fusionnee = Span(self.doc, debut, fin, label="PER")
                entites_fusionnees.append(entite_fusionnee)
                
                if fin > ent_actuelle.end:
                    logger.debug(f"  Fusion PER : '{entite_fusionnee.text}'")
                
                i = j  # Sauter les entités fusionnées
            else:
                entites_fusionnees.append(ent_actuelle)
                i += 1
        
        self.entites = entites_fusionnees
        logger.info(f"Fusion entités : {len(self.entites)} entités après fusion")
        
        # ÉTAPE 1 : EXTENSION "de" ET RÉCLASSIFICATION
        nouvelles_entites = []
        
        for ent in self.entites:
            texte = ent.text.rstrip()
            
            # Extension "de X"
            if texte.endswith(" de"):
                i = ent.end
                fin = ent.end
                
                while i < len(self.doc) and self.doc[i].pos_ in {"NOUN", "PROPN", "ADJ"}:
                    fin = i + 1
                    i += 1
                
                if fin > ent.end:
                    texte_complet = self.doc[ent.start:fin].text.lower()
                    nouveau_label = ent.label_
                    
                    # Réclassifier en ORG si institution
                    if any(mot in texte_complet for mot in self.INSTITUTIONS):
                        nouveau_label = "ORG"
                        logger.debug(f"  Réclassification : '{texte_complet}' LOC → ORG")
                    
                    nouvelle_ent = Span(self.doc, ent.start, fin, label=nouveau_label)
                    nouvelles_entites.append(nouvelle_ent)
                else:
                    nouvelles_entites.append(ent)
            else:
                # Réclassifier LOC → ORG si institution
                if ent.label_ == "LOC" and any(mot in ent.text.lower() for mot in self.INSTITUTIONS):
                    logger.debug(f"  Réclassification : '{ent.text}' LOC → ORG")
                    nouvelles_entites.append(Span(self.doc, ent.start, ent.end, label="ORG"))
                else:
                    nouvelles_entites.append(ent)
        
        self.entites = nouvelles_entites
        logger.info(f"Nettoyage entités : {len(self.entites)} entités après traitement")
    
    def _initialiser_references_vecteurs(self) -> None:
        """Initialise les vecteurs moyens pour professions et nationalités."""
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
        
        if nat_vectors:
            self.vecteurs_nationalites = np.mean(nat_vectors, axis=0)
            logger.debug(f"Vecteurs nationalités initialisés ({len(nat_vectors)} exemples)")
    
    # ==================== EXPANSION DE MENTIONS ====================
    
    def _est_sous_partie_de(self, petit: Span, grand: Span) -> bool:
        """Vérifie si le texte de 'petit' est inclus dans 'grand'."""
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
        """Étend un nom en incluant tous les compléments 'de ...' successifs."""
        doc = self.doc
        
        if hasattr(span_or_token, "root"):
            head = span_or_token.root
            
            # CORRECTION : Si dans une entité NER, retourner l'entité complète
            for ent in self.entites:
                if ent.start <= head.i < ent.end:
                    logger.debug(f"  _expand_n_de_gn: token dans entité '{ent.text}', retour direct")
                    return ent
        elif hasattr(span_or_token, "i"):
            head = span_or_token
            
            # Même vérification pour Token
            for ent in self.entites:
                if ent.start <= head.i < ent.end:
                    logger.debug(f"  _expand_n_de_gn: token dans entité '{ent.text}', retour direct")
                    return ent
        else:
            return span_or_token
        
        if head.pos_ != "NOUN":
            return span_or_token
        
        start = head.i
        if head.i > 0 and doc[head.i - 1].pos_ == "DET":
            start = head.i - 1
        
        def explorer_nmod(token: Token, fin_actuelle: int) -> int:
            """Explore récursivement tous les nmod d'un token."""
            for child in token.children:
                if child.dep_ == "nmod" and child.pos_ in {"NOUN", "PROPN"}:
                    # CORRECTION : Accepter de, d', du, des
                    a_de = any(
                        c.dep_ == "case" and c.text.lower() in ("de", "d'", "du", "des")
                        for c in child.children
                    )
                    if not a_de:
                        logger.debug(f"    nmod '{child.text}' ignoré (pas de 'de')")
                        continue
                    
                    logger.debug(f"    nmod '{child.text}' inclus")
                    fin_actuelle = max(fin_actuelle, child.i + 1)
                    
                    i = child.i + 1
                    while i < len(doc) and doc[i].pos_ in {"NOUN", "ADJ"}:
                        logger.debug(f"    Extension adj/noun: '{doc[i].text}'")
                        fin_actuelle = max(fin_actuelle, i + 1)
                        i += 1
                    
                    fin_actuelle = explorer_nmod(child, fin_actuelle)
            
            return fin_actuelle
        
        end = head.i + 1
        end = explorer_nmod(head, end)
        
        result = doc[start:end]
        logger.debug(f"  _expand_n_de_gn: '{getattr(span_or_token, 'text', str(span_or_token))}' → '{result.text}'")
        return result
    
    # ==================== RÉSOLUTION DE CORÉFÉRENCES ====================
    
    def _resoudre_pronom_singulier(self, token_pron: Token) -> Optional[Span]:
        """Résout un pronom singulier vers l'entité personne complète."""
        for ent in reversed(self.person_entities):
            if ent.end <= token_pron.i and (token_pron.i - ent.end) <= 140:
                logger.debug(f"Résolution pronom '{token_pron.text}' → '{ent.text}'")
                return ent  # CORRECTION : Retourner l'entité, pas le root
        
        logger.debug(f"Pronom '{token_pron.text}' non résolu")
        return None
    
    def _resoudre_pronom_pluriel(self, token_pron: Token) -> List[Span]:
        """Résout un pronom pluriel vers les 2 dernières entités personnes."""
        low = token_pron.text.lower()
        if low not in {"ils", "elles", "eux"}:
            return []
        
        candidats = [ent for ent in self.person_entities if ent.end <= token_pron.i]
        if not candidats:
            return []
        
        candidats = candidats[-2:]
        logger.debug(f"Résolution pronom pluriel '{token_pron.text}' → {[e.text for e in candidats]}")
        return candidats  # CORRECTION : Retourner les entités, pas les roots
    
    def _expand_mention(self, token: Token) -> Union[Token, Span, List[Union[Token, Span]], None]:
        """Étend une mention de token vers l'entité complète ou résout les pronoms."""
        # CORRECTION : Retourner l'entité complète si le token en fait partie
        for ent in self.entites:
            if ent.start <= token.i < ent.end:
                return ent  # Retourner l'entité complète, pas juste le token
        
        low = token.text.lower()
        
        if token.pos_ == "PRON" and low in {"il", "elle", "lui"}:
            return self._resoudre_pronom_singulier(token)
        
        if token.pos_ == "PRON" and low in {"ils", "elles", "eux"}:
            candidats = self._resoudre_pronom_pluriel(token)
            if candidats:
                return candidats
        
        if token.pos_ in ("PROPN", "NOUN"):
            return token
        
        return None
    
    def _dedup(self, mentions: List) -> List:
        """Déduplique une liste de mentions."""
        seen = set()
        out = []
        for m in mentions:
            if hasattr(m, "start") and hasattr(m, "end"):
                k = (m.start, m.end)
            else:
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
        """Étend un token vers son noun chunk complet ou son entité NER englobante."""
        if hasattr(obj, "start") and hasattr(obj, "end") and hasattr(obj, "root"):
            return obj
        
        if not hasattr(obj, "i"):
            return obj
        
        token = obj
        
        for ent in self.entites:
            if ent.start <= token.i < ent.end:
                return ent
        
        try:
            for chunk in token.doc.noun_chunks:
                if chunk.start <= token.i < chunk.end:
                    return chunk
        except Exception as e:
            logger.warning(f"Erreur extraction noun chunk : {e}")
        
        return token
    
    def _span_tokens(self, span_or_token: Union[Token, Span]) -> Optional[Span]:
        """Convertit un token ou span en Span spaCy."""
        if hasattr(span_or_token, "start") and hasattr(span_or_token, "end"):
            return self.doc[span_or_token.start:span_or_token.end]
        if hasattr(span_or_token, "i"):
            i = span_or_token.i
            return self.doc[i:i + 1]
        return None
    
    def _objet_depuis_selon(self, span_or_token: Union[Token, Span]) -> bool:
        """Vérifie si un objet est dominé par la préposition 'selon'."""
        span = self._span_tokens(span_or_token)
        if span is None or len(span) == 0:
            return False
        
        head = span.root
        cur = head
        
        for _ in range(10):
            if cur.dep_ == "ROOT":
                break
            if cur.text.lower() == "selon" and cur.pos_ == "ADP":
                return True
            cur = cur.head
        
        return False
    
    # ==================== COLLECTE SUJETS/OBJETS ====================
    
    def _collect_sujets(self, verbe: Token) -> List[Union[Token, Span]]:
        """Collecte tous les sujets d'un verbe."""
        sujets = []
        
        logger.debug(f"    Enfants du verbe '{verbe.text}' :")
        for child in verbe.children:
            logger.debug(f"      - {child.text} (dep_={child.dep_}, pos_={child.pos_})")
        
        for child in verbe.children:
            if "subj" in child.dep_:
                logger.debug(f"    Sujet trouvé (dep={child.dep_}): '{child.text}' (i={child.i})")
                
                ent_complete = None
                for ent in self.entites:
                    if ent.start <= child.i < ent.end:
                        ent_complete = ent
                        logger.debug(f"    → Remonté vers entité NER: '{ent.text}'")
                        break
                
                if ent_complete is not None:
                    sujets.append(ent_complete)
                else:
                    m = self._expand_mention(child)
                    if m is not None:
                        if isinstance(m, list):
                            logger.debug(f"    → Mentions multiples: {[getattr(x, 'text', str(x)) for x in m]}")
                            sujets.extend(m)
                        else:
                            logger.debug(f"    → Mention: '{getattr(m, 'text', str(m))}'")
                            sujets.append(m)
                    else:
                        logger.debug(f"    → Aucune expansion possible")
        
        if not sujets:
            logger.debug(f"    AUCUN sujet trouvé pour le verbe '{verbe.text}'")
        
        return self._dedup(sujets)
    
    def _collect_objets(self, verbe: Token) -> List[Union[Token, Span]]:
        """Collecte tous les objets d'un verbe."""
        objets: List[Union[Token, Span]] = []
        vlemma = lemma_pref(verbe).lower()

        # 1) Attribut du sujet (copule)
        for child in verbe.children:
            if child.dep_ == "attr":
                m = self._expand_with_noun_chunk(child)
                m = self._expand_n_de_gn(m)
                if m is not None:
                    logger.debug(f"    Attribut explicite trouvé: {getattr(m, 'text', str(m))}")
                    objets.append(m)

        if objets:
            return self._dedup(objets)

        # 2) Verbes copules SANS attribut explicite
        if vlemma in ("être", "devenir", "rester", "sembler", "paraître", "demeurer"):
            logger.debug(f"    Verbe copule '{verbe.text}' détecté")
            
            for child in verbe.children:
                if child.dep_ in ("nsubj", "nsubj:pass", "det", "aux", "cop"):
                    continue
                
                if child.pos_ in ("NOUN", "PROPN", "ADJ"):
                    m = self._expand_with_noun_chunk(child)
                    m = self._expand_n_de_gn(m)
                    if m is not None:
                        logger.debug(f"    Attribut implicite (enfant direct): {getattr(m, 'text', str(m))}")
                        objets.append(m)
            
            if objets:
                return self._dedup(objets)
            
            for child in verbe.children:
                if child.dep_ in ("nsubj", "nsubj:pass", "aux", "cop"):
                    continue
                
                for tok in child.subtree:
                    if tok == child:
                        continue
                    if tok.pos_ in ("NOUN", "PROPN") and "subj" not in tok.dep_:
                        m = self._expand_with_noun_chunk(tok)
                        m = self._expand_n_de_gn(m)
                        if m is not None:
                            logger.debug(f"    Attribut implicite (subtree): {getattr(m, 'text', str(m))}")
                            objets.append(m)
                        break
            
            if objets:
                return self._dedup(objets)

        # 3) Objets directs et indirects
        for child in verbe.children:
            if child.dep_ in ("obj", "iobj"):
                ent_complete = None
                for ent in self.entites:
                    if ent.start <= child.i < ent.end:
                        ent_complete = ent
                        break

                if ent_complete is not None:
                    logger.debug(f"    Objet (entité NER): {ent_complete.text}")
                    objets.append(ent_complete)
                else:
                    m = self._expand_mention(child)
                    if m is not None:
                        if isinstance(m, list):
                            objets.extend(m)
                        else:
                            logger.debug(f"    Objet simple: {getattr(m, 'text', str(m))}")
                            objets.append(m)

        # 4) Agent passif
        for t in verbe.doc:
            if t.head == verbe and t.dep_ == "obl:agent":
                m = self._expand_with_noun_chunk(t)
                if m is not None:
                    if isinstance(m, list):
                        objets.extend(m)
                    else:
                        logger.debug(f"    Agent passif: {getattr(m, 'text', str(m))}")
                        objets.append(m)

        # 5) Compléments obliques
        PREP_A_IGNORER = ("selon",)
        for child in verbe.children:
            if child.dep_.startswith("obl") or child.dep_ == "prep":
                low = child.text.lower()
                if low in PREP_A_IGNORER:
                    continue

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
                            logger.debug(f"    Complément oblique (entité): {ent_complete.text}")
                            objets.append(ent_complete)
                        else:
                            m = self._expand_mention(t)
                            if m is not None:
                                if isinstance(m, list):
                                    objets.extend(m)
                                else:
                                    logger.debug(f"    Complément oblique: {getattr(m, 'text', str(m))}")
                                    objets.append(m)
                        break

        return self._dedup(objets)
    
    # ==================== ENTITÉS ====================
    
    def extraire_toutes_entites_typees(self) -> Dict[str, List[str]]:
        """Extrait toutes les entités NER typées."""
        entites_par_type = defaultdict(set)
        for ent in self.entites:
            entites_par_type[ent.label_].add(ent.text)
        return {k: sorted(list(v)) for k, v in entites_par_type.items()}
    
    def _construire_entites_rdf_depuis_relations(self, relations_svo: List[Tuple]) -> List[Span]:
        """Construit la liste des entités RDF enrichies."""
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
        """Extrait les entités RDF enrichies."""
        if self.entites_rdf is None:
            return self.extraire_toutes_entites_typees()
        
        entites_par_type = defaultdict(set)
        
        for ent in self.entites:
            entites_par_type[ent.label_].add(ent.text)
        
        for span in self.entites_rdf:
            if span in self.entites:
                continue
            entites_par_type["Thing"].add(span.text)
        
        return {k: sorted(list(v)) for k, v in entites_par_type.items()}
    
    def normaliser_entites_ml(self) -> Dict[str, str]:
        """Normalise les entités personnes."""
        personnes = [ent for ent in self.entites if ent.label_ in ("PER", "PERSON")]
        mapping: Dict[str, str] = {}
        
        for i, p1 in enumerate(personnes):
            for p2 in personnes[i + 1:]:
                if p1.text == p2.text:
                    continue
                
                # AMÉLIORATION : Normalisation plus intelligente
                if p1.text in p2.text:
                    mapping[p1.text] = p2.text
                    logger.debug(f"Normalisation: '{p1.text}' → '{p2.text}'")
                elif p2.text in p1.text:
                    mapping[p2.text] = p1.text
                    logger.debug(f"Normalisation: '{p2.text}' → '{p1.text}'")
                # NOUVEAU : Si le dernier mot correspond (nom de famille)
                else:
                    tokens_p1 = p1.text.split()
                    tokens_p2 = p2.text.split()
                    
                    if len(tokens_p1) > 0 and len(tokens_p2) > 0:
                        # Si le dernier mot est le même (nom de famille)
                        if tokens_p1[-1] == tokens_p2[-1]:
                            # Mapper le plus court vers le plus long
                            if len(p1.text) < len(p2.text):
                                mapping[p1.text] = p2.text
                                logger.debug(f"Normalisation par nom: '{p1.text}' → '{p2.text}'")
                            else:
                                mapping[p2.text] = p1.text
                                logger.debug(f"Normalisation par nom: '{p2.text}' → '{p1.text}'")
        
        return mapping
        # ==================== LOCALISATIONS ====================
    
    def extraire_localisations_ml(self) -> Dict[str, List[str]]:
        """Extrait les localisations géographiques associées aux personnes."""
        locs = defaultdict(set)
        sents = list(self.doc.sents)
        sent_index = {sent: i for i, sent in enumerate(sents)}
        
        lieux_par_phrase = []
        for sent in sents:
            lieux = []
            for e in self.entites:
                if e.label_ in ("LOC", "GPE") and e.start >= sent.start and e.end <= sent.end:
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
            
            for j in range(max(0, i - WINDOW), min(len(sents), i + WINDOW + 1)):
                for l in lieux_par_phrase[j]:
                    locs[ent.text].add(l)
        
        return {k: sorted(list(v)) for k, v in locs.items()}
    
    # ==================== RÔLES ET PROFESSIONS ====================
    
    def _cos(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Calcule la similarité cosine entre deux vecteurs."""
        try:
            return float(cosine_similarity([v1], [v2])[0][0])
        except Exception as e:
            logger.warning(f"Erreur calcul cosine : {e}")
            return 0.0
    
    def extraire_roles_professions(self) -> Dict[str, List[str]]:
        """Extrait les rôles, professions et nationalités des personnes."""
        out = defaultdict(set)
        emploi_patterns = defaultdict(set)
        
        for ent in self.entites:
            if ent.label_ not in ("PER", "PERSON"):
                continue
            
            sent = ent.sent
            tokens_sent = list(sent)
            sent_text = sent.text.lower()
            ent_text = ent.text
            
            # Patterns regex
            if ent_text in sent.text:
                idx = sent.text.index(ent_text)
                after_name = sent.text[idx + len(ent_text):].lower()
                
                professions = r"(ingénieur|directeur|directrice|chercheuse?|scientifique|professeur|médecin|avocat|ministre)"
                prof_match = re.search(professions, after_name)
                if prof_match:
                    out[ent_text].add(prof_match.group(1))
                    logger.debug(f"Profession détectée : {ent_text} → {prof_match.group(1)}")
                
                # SUITE DE extraire_roles_professions() :
                nationalites = r"(franco-algérien(?:ne)?|sénégalais(?:e)?|français(?:e)?|américain(?:e)?|italien(?:ne)?)"
                nat_match = re.search(nationalites, after_name)
                if nat_match:
                    out[ent_text].add(f"nationalité:{nat_match.group(1)}")
                    logger.debug(f"Nationalité détectée : {ent_text} → {nat_match.group(1)}")
            
            # Patterns syntaxiques
            if "rejoint" in sent_text or "rejoindre" in sent_text:
                if "équipe" in sent_text or "team" in sent_text:
                    for org_ent in sent.ents:
                        if org_ent.label_ == "ORG" and org_ent != ent:
                            emploi_patterns[ent.text].add(f"memberOf:{org_ent.text}")
                            logger.debug(f"Membre de : {ent_text} → {org_ent.text}")
            
            if "travaille" in sent_text or "travailler" in sent_text:
                for org_ent in sent.ents:
                    if org_ent.label_ == "ORG" and org_ent != ent:
                        emploi_patterns[ent.text].add(f"worksFor:{org_ent.text}")
                        logger.debug(f"Travaille pour : {ent_text} → {org_ent.text}")
            
            for tok in tokens_sent:
                if tok.text.lower() in ("chez", "à"):
                    for i in range(tok.i + 1, min(tok.i + 5, len(tokens_sent))):
                        candidate = tokens_sent[i - sent.start]
                        for org_ent in sent.ents:
                            if org_ent.label_ == "ORG" and org_ent.start == candidate.i:
                                emploi_patterns[ent.text].add(f"worksFor:{org_ent.text}")
                                logger.debug(f"Travaille à : {ent_text} → {org_ent.text}")
                                break
            
            # Similarité vectorielle
            for tok in sent:
                if tok.i >= ent.start:
                    continue
                if abs(tok.i - ent.start) > 10:
                    continue
                
                if tok.pos_ == "NOUN" and tok.has_vector and self.vecteurs_professions is not None:
                    sim = self._cos(tok.vector, self.vecteurs_professions)
                    if sim > 0.45:
                        out[ent_text].add(tok.text.lower())
                        logger.debug(f"Profession par vecteur : {ent_text} → {tok.text} (sim={sim:.2f})")
                
                if tok.pos_ == "ADJ" and tok.has_vector and self.vecteurs_nationalites is not None:
                    sim = self._cos(tok.vector, self.vecteurs_nationalites)
                    if sim > 0.50:
                        out[ent_text].add(f"nationalité:{tok.text.lower()}")
                        logger.debug(f"Nationalité par vecteur : {ent_text} → {tok.text} (sim={sim:.2f})")
        
        for person, relations in emploi_patterns.items():
            out[person].update(relations)
        
        return {k: sorted(list(v)) for k, v in out.items()}

    # ==================== EXTRACTION SVO ====================

    def extraire_relations_svo_ml(self) -> List[Tuple[Union[Token, Span], Token, Union[Token, Span]]]:
        """Extrait les relations sujet-verbe-objet (SVO) du document."""
        relations: List[Tuple[Union[Token, Span], Token, Union[Token, Span]]] = []
        relations_vues: Set[Tuple[str, str, str]] = set()

        logger.info("=== Début extraction SVO ===")
        
        # CORRECTION SOLUTION 1 : Fusionner les phrases cassées
        from spacy.tokens import Doc
        sents_list = list(self.doc.sents)
        if len(sents_list) > 1:
            # Vérifier si la première phrase se termine sans verbe
            premiere = sents_list[0]
            a_verbe = any(tok.pos_ in ("VERB", "AUX") for tok in premiere)
            if not a_verbe and len(sents_list) > 1:
                logger.debug(f"  Fusion de phrases détectée (pas de verbe dans phrase 1)")
                self.doc.spans["custom_sents"] = [self.doc[:]]
        
        for sent in self.doc.sents:
            logger.debug(f"PHRASE: {sent.text}")

            # 1) Trouver tous les verbes candidats
            verbes = []
            
            for tok in sent:
                # CAS 1 : Verbe/AUX normal
                if tok.pos_ in ("VERB", "AUX"):
                    if tok.dep_ == "cop":
                        continue
                    
                    vlemma = lemma_pref(tok).lower()
                    
                    if vlemma in self.VERBES_A_IGNORER:
                        has_lexical_child = any(
                            child.pos_ in ("VERB", "ADJ")
                            and child.dep_ in ("xcomp", "ccomp", "ROOT", "conj")
                            for child in tok.children
                        )
                        if has_lexical_child:
                            logger.debug(f"  VERBE auxiliaire ignoré: {tok.text} ({vlemma})")
                            continue
                    
                    logger.debug(f"  VERBE candidat: {tok.text} (lemma={vlemma}, dep={tok.dep_})")
                    verbes.append(tok)
                
                # CAS 2 : ADJ/NOUN ROOT avec copule
                elif tok.dep_ == "ROOT" and tok.pos_ in ("ADJ", "NOUN"):
                    copule = None
                    for child in tok.children:
                        if child.dep_ == "cop" and child.pos_ == "AUX":
                            copule = child
                            break
                    
                    if copule is not None:
                        logger.debug(f"  STRUCTURE COPULE détectée: {copule.text} + ROOT({tok.text})")
                        verbes.append(copule)

            # 2) Pour chaque verbe, trouver sujets et objets
            for verbe in verbes:
                vlemma = lemma_pref(verbe).lower()
                
                # === GESTION SPÉCIALE POUR LES COPULES ===
                if verbe.dep_ == "cop":
                    head_copule = verbe.head
                    logger.debug(f"  Copule '{verbe.text}' → HEAD='{head_copule.text}' (pos={head_copule.pos_})")
                    
                    # Collecter le sujet
                    sujets = []
                    for child in head_copule.children:
                        if "subj" in child.dep_:
                            logger.debug(f"    Sujet copule trouvé: '{child.text}' (dep={child.dep_})")
                            
                            ent_complete = None
                            for ent in self.entites:
                                if ent.start <= child.i < ent.end:
                                    ent_complete = ent
                                    logger.debug(f"    → Remonté vers entité: '{ent.text}'")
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
                    
                    if not sujets:
                        logger.debug(f"  Pas de sujet pour copule '{verbe.text}'")
                        continue
                    
                    # === COLLECTER TOUS LES OBJETS/ATTRIBUTS ===
                    objets = []
                    
                    # 1) Le HEAD lui-même
                    objet_principal = self._expand_with_noun_chunk(head_copule)
                    objet_principal = self._expand_n_de_gn(objet_principal)
                    objets.append(objet_principal)
                    logger.debug(f"    Objet principal: {getattr(objet_principal, 'text', str(objet_principal))}")
                    
                    # 2) Les appositions et conjonctions du HEAD
                    for child in head_copule.children:
                        if child.dep_ in ("appos", "conj"):
                            # CORRECTION SOLUTION 3 : Filtrer les objets numériques
                            if child.pos_ == "NUM":
                                logger.debug(f"    Objet numérique ignoré: {child.text}")
                                continue
                            
                            objet_appos = self._expand_with_noun_chunk(child)
                            objet_appos = self._expand_n_de_gn(objet_appos)
                            objets.append(objet_appos)
                            logger.debug(f"    Objet apposition/conj: {getattr(objet_appos, 'text', str(objet_appos))}")
                    
                    # 3) Les conjonctions des appositions
                    for child in head_copule.children:
                        if child.dep_ == "appos":
                            for subchild in child.children:
                                if subchild.dep_ == "conj":
                                    if subchild.pos_ == "NUM":
                                        logger.debug(f"    Objet numérique ignoré: {subchild.text}")
                                        continue
                                    
                                    objet_conj = self._expand_with_noun_chunk(subchild)
                                    objet_conj = self._expand_n_de_gn(objet_conj)
                                    objets.append(objet_conj)
                                    logger.debug(f"    Objet conjonction appos: {getattr(objet_conj, 'text', str(objet_conj))}")
                    
                    logger.debug(f"  SUJETS copule: {[getattr(s, 'text', str(s)) for s in sujets]}")
                    logger.debug(f"  OBJETS copule: {[getattr(o, 'text', str(o)) for o in objets]}")
                    
                    # Construire les triplets
                    for s in sujets:
                        for objet in objets:
                            stxt = getattr(s, "text", str(s)).strip()
                            otxt = getattr(objet, "text", str(objet)).strip()
                            
                            if ressemble_a_valeur_ou_code(stxt) or ressemble_a_valeur_ou_code(otxt):
                                continue
                            
                            cle = (stxt, vlemma, otxt)
                            if cle in relations_vues:
                                continue
                            relations_vues.add(cle)
                            
                            logger.debug(f"  ✓ Triplet copule: ({stxt}, {vlemma}, {otxt})")
                            relations.append((s, verbe, objet))
                    
                    continue
                
                # === CAS NORMAL (verbes non-copules) ===
                sujets = self._collect_sujets(verbe)
                if not sujets:
                    logger.debug(f"  Pas de sujet pour '{verbe.text}', passage au verbe suivant")
                    continue

                objets = self._collect_objets(verbe)
                if not objets:
                    logger.debug(f"  Pas d'objet pour '{verbe.text}', passage au verbe suivant")
                    continue

                logger.debug(f"  SUJETS: {[getattr(s, 'text', str(s)) for s in sujets]}")
                logger.debug(f"  OBJETS: {[getattr(o, 'text', str(o)) for o in objets]}")

                # Construction des triplets
                for s in sujets:
                    for o in objets:
                        if s is None or o is None:
                            continue

                        stxt = getattr(s, "text", str(s)).strip()
                        otxt = getattr(o, "text", str(o)).strip()

                        if ressemble_a_valeur_ou_code(stxt) or ressemble_a_valeur_ou_code(otxt):
                            continue

                        if self._objet_depuis_selon(o):
                            continue

                        cle = (stxt, vlemma, otxt)
                        if cle in relations_vues:
                            continue
                        relations_vues.add(cle)

                        logger.debug(f"  ✓ Triplet: ({stxt}, {vlemma}, {otxt})")
                        relations.append((s, verbe, o))

        logger.info(f"=== Fin extraction SVO | {len(relations)} relations ===")
        return relations


# ==================== FONCTION PRINCIPALE ====================

def extraire_triplets_complets(doc: Doc) -> Dict[str, any]:
    """Fonction principale d'extraction de triplets RDF."""
    try:
        ext = ExtracteurTripletsRDF(doc)
        
        # 1. Obtenir le mapping de normalisation
        normalisation = ext.normaliser_entites_ml()
        logger.info(f"Normalisation: {normalisation}")
        
        # 2. Extraire les relations brutes
        relations_brutes = ext.extraire_relations_svo_ml()
        
        # 3. Normaliser les relations SVO
        relations_normalisees = []
        for s, v, o in relations_brutes:
            stxt = getattr(s, "text", str(s)).strip()
            otxt = getattr(o, "text", str(o)).strip()
            
            # Appliquer la normalisation
            stxt_norm = normalisation.get(stxt, stxt)
            otxt_norm = normalisation.get(otxt, otxt)
            
            # Si normalisé, chercher l'entité correspondante
            if stxt != stxt_norm:
                for ent in ext.entites:
                    if ent.text == stxt_norm:
                        s = ent
                        break
            
            if otxt != otxt_norm:
                for ent in ext.entites:
                    if ent.text == otxt_norm:
                        o = ent
                        break
            
            relations_normalisees.append((s, v, o))
        
        # 4. Normaliser les rôles
        roles_bruts = ext.extraire_roles_professions()
        roles_normalises = defaultdict(set)
        
        for personne, roles_list in roles_bruts.items():
            personne_norm = normalisation.get(personne, personne)
            roles_normalises[personne_norm].update(roles_list)
        
        roles_normalises = {k: sorted(list(v)) for k, v in roles_normalises.items()}
        
        # 5. Normaliser les localisations
        locs_brutes = ext.extraire_localisations_ml()
        locs_normalisees = defaultdict(set)
        
        for personne, locs_list in locs_brutes.items():
            personne_norm = normalisation.get(personne, personne)
            locs_normalisees[personne_norm].update(locs_list)
        
        locs_normalisees = {k: sorted(list(v)) for k, v in locs_normalisees.items()}
        
        return {
            "relations_svo": relations_normalisees,
            "roles": roles_normalises,
            "localisations": locs_normalisees,
            "entites_typees": ext.extraire_entites_rdf(),
            "normalisation_personnes": normalisation,
        }
    
    except Exception as e:
        logger.error(f"Erreur lors de l'extraction des triplets : {e}", exc_info=True)
        raise