"""
extraction.py - VERSION DYNAMIQUE CORRIGÉE
Extraction intelligente sans listes de mots-clés fixes
"""
from typing import List, Tuple, Dict, Optional
from collections import defaultdict
from spacy.matcher import DependencyMatcher


class ExtracteurTripletsRDF:
    """
    Extraction dynamique basée sur l'analyse syntaxique.
    """
    
    def __init__(self, doc):
        self.doc = doc
        self.entites = list(doc.ents)
        self.chunks = list(doc.noun_chunks)
        self.nlp = doc.vocab.lang  # Récupérer le modèle
    
    def extraire_roles_professions(self) -> Dict[str, List[str]]:
        """
        DYNAMIQUE : Extrait les rôles en analysant la structure syntaxique.
        Principe : un rôle est un NOUN qui modifie (amod, nmod, appos) une PERSON.
        """
        roles = defaultdict(list)
        
        # Méthode 1 : Via les relations de dépendances
        for ent in self.entites:
            if ent.label_ not in ("PER", "PERSON"):
                continue
            
            personne = ent.text
            root = ent.root  # Token principal de l'entité
            
            # Remonter l'arbre pour trouver des modificateurs
            # Pattern: "le ministre Jean Dupont" → ministre modifie Jean
            for token in self.doc:
                # Si ce token modifie notre personne et c'est un nom
                if token.head == root and token.pos_ == "NOUN":
                    roles[personne].append(token.text)
                
                # Pattern inverse: personne modifie un rôle
                # "Jean Dupont, ministre de..." → Jean est appos de ministre
                if root.head == token and token.pos_ == "NOUN":
                    roles[personne].append(token.text)
            
            # Regarder les enfants du token racine
            for child in root.children:
                if child.pos_ == "NOUN" and child.dep_ in ("appos", "nmod", "amod"):
                    roles[personne].append(child.text)
            
            # Regarder le parent et ses autres enfants
            if root.head.pos_ == "NOUN":
                # Vérifier que ce n'est pas juste un nom commun banal
                if self._est_probable_role(root.head):
                    roles[personne].append(root.head.text)
        
        # Méthode 2 : Patterns dans le même chunk
        for chunk in self.chunks:
            # Trouver les PERSON dans ce chunk
            personnes_chunk = [ent for ent in self.entites 
                             if ent.label_ in ("PER", "PERSON") 
                             and ent.start >= chunk.start 
                             and ent.end <= chunk.end]
            
            if personnes_chunk:
                # Extraire tous les NOUN avant la personne
                for pers in personnes_chunk:
                    noms_avant = [t for t in chunk 
                                 if t.i < pers.start 
                                 and t.pos_ == "NOUN"
                                 and self._est_probable_role(t)]
                    
                    for nom in noms_avant:
                        roles[pers.text].append(nom.text)
        
        # Méthode 3 : Nationalités via ADJ
        for ent in self.entites:
            if ent.label_ not in ("PER", "PERSON"):
                continue
            
            personne = ent.text
            
            # Chercher les adjectifs qui modifient cette personne
            for token in self.doc[max(0, ent.start-5):min(len(self.doc), ent.end+2)]:
                if token.pos_ == "ADJ" and self._est_nationalite(token):
                    roles[personne].append(f"nationalité:{token.text}")
        
        return dict(roles)
    
    def _est_probable_role(self, token) -> bool:
        """
        Détermine si un NOUN est probablement un rôle/profession.
        Heuristiques linguistiques dynamiques.
        """
        # 1. Pas de déterminant possessif (mon, ton, son...)
        if any(child.dep_ == "det" and child.pos_ == "DET" 
               and child.text.lower() in ("mon", "ton", "son", "ma", "ta", "sa") 
               for child in token.children):
            return False
        
        # 2. A un déterminant défini/indéfini (le, la, un, une)
        has_det = any(child.dep_ == "det" for child in token.children)
        
        # 3. N'est pas au pluriel générique sans déterminant
        is_plural_generic = token.morph.get("Number") == ["Plur"] and not has_det
        
        # 4. Vérifier les suffixes typiques de professions/rôles
        suffixes_roles = ["eur", "euse", "ien", "ienne", "ier", "ière", 
                         "ant", "ante", "iste", "aire", "teur", "trice"]
        has_role_suffix = any(token.text.lower().endswith(suf) for suf in suffixes_roles)
        
        return (has_det or has_role_suffix) and not is_plural_generic
    
    def _est_nationalite(self, token) -> bool:
        """
        Détecte si un adjectif est une nationalité.
        Pattern : commence par une majuscule en français (ex: "Français", "Japonaise")
        """
        # En français, les nationalités adjectifs gardent souvent la majuscule
        return token.text[0].isupper() if token.text else False
    
    def extraire_relations_svo_dynamique(self) -> List[Tuple]:
        """
        DYNAMIQUE : Utilise DependencyMatcher pour patterns complexes.
        """
        relations = []
        
        # Pattern classique SVO
        for sent in self.doc.sents:
            for token in sent:
                if token.pos_ != "VERB":
                    continue
                
                verbe = token
                sujets = []
                objets = []
                
                # Analyser tous les enfants et petits-enfants
                for child in verbe.children:
                    # Sujets
                    if "subj" in child.dep_:  # nsubj, nsubj:pass, csubj
                        sujets.append(self._expand_to_full_entity(child))
                    
                    # Objets directs
                    elif "obj" in child.dep_:  # obj, dobj, iobj
                        objets.append(self._expand_to_full_entity(child))
                    
                    # Compléments prépositionnels
                    elif child.dep_ in ("obl", "prep"):
                        # Descendre dans les preps
                        for prep_child in child.subtree:
                            if prep_child.pos_ in ("NOUN", "PROPN") and prep_child != child:
                                objets.append(self._expand_to_full_entity(prep_child))
                
                # Créer les triplets
                for s in sujets:
                    for o in objets:
                        if s and o and s != o:
                            relations.append((s, verbe, o))
        
        return relations
    
    def _expand_to_full_entity(self, token):
        """
        Étend un token à son entité complète ou son chunk complet.
        """
        # Chercher si fait partie d'une entité nommée
        for ent in self.entites:
            if ent.start <= token.i < ent.end:
                return ent.root
        
        # Sinon, retourner le token lui-même
        return token
    
    def extraire_contexte_verbe_entite(self) -> Dict[str, List[Tuple[str, str]]]:
        """
        NOUVEAU : Extrait les verbes associés à chaque entité (actif/passif).
        Retourne: {"EntityName": [(verbe, role="sujet"|"objet"), ...]}
        """
        entite_verbes = defaultdict(list)
        
        for ent in self.entites:
            if ent.label_ not in ("PER", "PERSON", "ORG", "GPE", "LOC"):
                continue
            
            entity_name = ent.text
            root = ent.root
            
            # Vérifier si cette entité est sujet d'un verbe
            if "subj" in root.dep_:
                verbe = root.head
                if verbe.pos_ == "VERB":
                    entite_verbes[entity_name].append((verbe.lemma_, "sujet"))
            
            # Vérifier si cette entité est objet d'un verbe
            if "obj" in root.dep_ or root.dep_ == "obl":
                verbe = root.head
                if verbe.pos_ == "VERB":
                    entite_verbes[entity_name].append((verbe.lemma_, "objet"))
            
            # Vérifier dans les compléments prépositionnels
            current = root
            while current.head != current:
                if current.head.pos_ == "VERB":
                    entite_verbes[entity_name].append((current.head.lemma_, "complement"))
                    break
                current = current.head
        
        return dict(entite_verbes)
    
    def extraire_localisations_personnes(self) -> Dict[str, List[str]]:
        """
        DYNAMIQUE : Détecte les lieux liés aux personnes via analyse syntaxique.
        """
        localisations = defaultdict(set)
        
        for sent in self.doc.sents:
            personnes = [e for e in sent.ents if e.label_ in ("PER", "PERSON")]
            lieux = [e for e in sent.ents if e.label_ in ("LOC", "GPE")]
            
            if not personnes or not lieux:
                continue
            
            # Pour chaque personne, trouver les verbes qui la lient
            for pers in personnes:
                verbes_pers = self._trouver_verbes_lies(pers.root)
                
                for lieu in lieux:
                    verbes_lieu = self._trouver_verbes_lies(lieu.root)
                    
                    # Si partagent un verbe commun → relation probable
                    verbes_communs = verbes_pers & verbes_lieu
                    if verbes_communs:
                        localisations[pers.text].add(lieu.text)
                    # Ou si très proches dans la phrase (< 10 tokens)
                    elif abs(pers.root.i - lieu.root.i) < 10:
                        localisations[pers.text].add(lieu.text)
        
        return {k: list(v) for k, v in localisations.items()}
    
    def _trouver_verbes_lies(self, token) -> set:
        """
        Trouve tous les verbes liés à un token dans l'arbre de dépendances.
        """
        verbes = set()
        
        # Remonter vers le verbe parent
        current = token
        depth = 0
        while current.head != current and depth < 5:
            if current.head.pos_ == "VERB":
                verbes.add(current.head)
            current = current.head
            depth += 1
        
        # Vérifier les enfants si c'est un verbe
        if token.pos_ == "VERB":
            verbes.add(token)
        
        return verbes
    
    # ⚠️ CORRECTION : Ces méthodes DOIVENT être dans la classe (même indentation que les autres)
    def extraire_toutes_entites_typees(self) -> Dict[str, List[str]]:
        """Regroupe toutes les entités par type."""
        entites_par_type = defaultdict(list)
        for ent in self.entites:
            entites_par_type[ent.label_].append(ent.text)
        return dict(entites_par_type)
    
    def normaliser_entites_personnes(self) -> Dict[str, str]:
        """Normalise les variantes d'une même personne."""
        personnes = [ent for ent in self.entites if ent.label_ in ("PER", "PERSON")]
        mapping = {}
        for i, pers1 in enumerate(personnes):
            nom1 = pers1.text
            for pers2 in personnes[i+1:]:
                nom2 = pers2.text
                if nom1 in nom2:
                    mapping[nom1] = nom2
                elif nom2 in nom1:
                    mapping[nom2] = nom1
        return mapping


# ⚠️ Cette fonction est EN DEHORS de la classe (indentation zéro)
def extraire_triplets_complets(doc):
    """
    Point d'entrée avec toutes les méthodes dynamiques.
    """
    extracteur = ExtracteurTripletsRDF(doc)
    
    return {
        "relations_svo": extracteur.extraire_relations_svo_dynamique(),
        "roles": extracteur.extraire_roles_professions(),
        "localisations": extracteur.extraire_localisations_personnes(),
        "entites_typees": extracteur.extraire_toutes_entites_typees(),
        "normalisation_personnes": extracteur.normaliser_entites_personnes(),
        "contexte_verbes": extracteur.extraire_contexte_verbe_entite()
    }
