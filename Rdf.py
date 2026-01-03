from __future__ import annotations

import re
from typing import Dict, List, Tuple
from collections import defaultdict

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def lemma_pref(tok) -> str:
    ctx = getattr(tok._, "ctx_lemma", None)
    if ctx:
        return str(ctx).strip()
    return str(tok.lemma_).strip()


def ressemble_a_valeur_ou_code(x: str) -> bool:
    x = (x or "").strip()
    if any(c.isdigit() for c in x):
        return True
    if len(x) <= 2:
        return True
    if re.search(r"(mg|ml|mmol|ng|%|°c|l/min)", x.lower()):
        return True
    return False


class ExtracteurTripletsRDF_ML:
    """
    Extraction depuis Doc spaCy :
    - entités typées (doc.ents)
    - localisations PER/LOC dans une même phrase
    - relations SVO
    - rôles/nationalités via patterns + vecteurs
    """

    def __init__(self, doc):
        self.doc = doc
        self.entites = list(doc.ents)
        self.person_entities = [e for e in self.entites if e.label_ in ("PER", "PERSON")]
        self.VECTEURS_PROFESSIONS = None
        self.VECTEURS_NATIONALITES = None
        self._initialiser_references()

    # ------------------------- Références vecteurs -------------------------

    def _initialiser_references(self):
        professions_exemples = [
            "ministre", "président", "directeur", "diplomate", "ambassadeur",
            "scientifique", "chercheur", "professeur", "ingénieur", "médecin",
            "avocat", "artiste", "musicien", "designer", "entrepreneur",
            "représentant", "ambassadrice", "chercheuse", "directrice",
        ]

        nationalites_exemples = [
            "français", "allemand", "américain", "chinois", "japonais",
            "indien", "brésilien", "marocain", "nigérian", "danois",
            "française", "allemande", "américaine", "chinoise", "japonaise",
            "indienne", "brésilienne", "marocaine", "nigériane", "danoise",
            "algérien", "algérienne", "sénégalais", "sénégalaise",
        ]

        prof_vectors = [
            self.doc.vocab.get_vector(p)
            for p in professions_exemples
            if self.doc.vocab.has_vector(p)
        ]
        nat_vectors = [
            self.doc.vocab.get_vector(n)
            for n in nationalites_exemples
            if self.doc.vocab.has_vector(n)
        ]

        if prof_vectors:
            self.VECTEURS_PROFESSIONS = np.mean(prof_vectors, axis=0)
        if nat_vectors:
            self.VECTEURS_NATIONALITES = np.mean(nat_vectors, axis=0)

    # ------------------------- Helpers pronoms -------------------------

    def _resoudre_pronom_singulier(self, token_pron):
        for ent in reversed(self.person_entities):
            if ent.end <= token_pron.i and (token_pron.i - ent.end) <= 140:
                return ent.root
        return None

    def _expand_mention(self, token):
        for ent in self.entites:
            if ent.start <= token.i < ent.end:
                return token
        low = token.text.lower()
        if token.pos_ == "PRON" and low in ("il", "elle", "lui"):
            return self._resoudre_pronom_singulier(token)
        if token.pos_ in ("PROPN", "NOUN"):
            return token
        return None

    def _dedup(self, mentions):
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

    # ------------------------- SVO helpers -------------------------

    def _collect_sujets(self, verbe):
        sujets = []
        for child in verbe.children:
            if "subj" in child.dep_:
                m = self._expand_mention(child)
                if m is not None:
                    sujets.append(m)
        return self._dedup(sujets)

    def _collect_objets(self, verbe):
        objets = []
        # objets directs/indirects
        for child in verbe.children:
            if child.dep_ in ("obj", "iobj"):
                m = self._expand_mention(child)
                if m is not None:
                    objets.append(m)

        # compléments prépositionnels
        PREP_A_IGNORER = ("à", "au", "aux", "en", "dans", "sur", "sous",
                          "chez", "via", "par", "pour", "pendant")
        for child in verbe.children:
            if child.dep_.startswith("obl") or child.dep_ == "prep":
                if child.text.lower() in PREP_A_IGNORER:
                    continue
                for t in child.subtree:
                    if t == child:
                        continue
                    if t.pos_ in ("PROPN", "NOUN"):
                        m = self._expand_mention(t)
                        if m is not None:
                            objets.append(m)
                        break
        return self._dedup(objets)

    # ------------------------- Entités -------------------------

    def extraire_toutes_entites_typees(self) -> Dict[str, List[str]]:
        entites_par_type = defaultdict(set)
        for ent in self.entites:
            entites_par_type[ent.label_].add(ent.text)
        return {k: sorted(list(v)) for k, v in entites_par_type.items()}

    def normaliser_entites_ml(self) -> Dict[str, str]:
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

    # ------------------------- Localisations -------------------------

    def extraire_localisations_ml(self) -> Dict[str, List[str]]:
        locs = defaultdict(set)
        for sent in self.doc.sents:
            personnes = [e for e in sent.ents if e.label_ in ("PER", "PERSON")]
            lieux = [e for e in sent.ents if e.label_ in ("LOC", "GPE")]
            if not personnes or not lieux:
                continue
            for p in personnes:
                for l in lieux:
                    locs[p.text].add(l.text)
        return {k: sorted(list(v)) for k, v in locs.items()}

    # ------------------------- Rôles / professions -------------------------

    def _cos(self, v1, v2) -> float:
        return float(cosine_similarity([v1], [v2])[0][0])

    def extraire_roles_professions(self) -> Dict[str, List[str]]:
        out = defaultdict(set)
        emploi_patterns = defaultdict(set)

        for ent in self.entites:
            if ent.label_ not in ("PER", "PERSON"):
                continue

            sent = ent.sent
            tokens_sent = list(sent)
            sent_text = sent.text.lower()
            ent_text = ent.text

            # pattern "X, [profession] ... "
            if ent_text in sent.text:
                idx = sent.text.index(ent_text)
                after_name = sent.text[idx + len(ent_text):].lower()
                professions = r"(ingénieur|directeur|chercheuse?|scientifique|professeur|médecin|avocat)"
                nationalites = r"(franco-algérien(?:ne)?|sénégalais(?:e)?|français(?:e)?|américain(?:e)?)"

                prof_match = re.search(professions, after_name)
                if prof_match:
                    out[ent_text].add(prof_match.group(1))

                nat_match = re.search(nationalites, after_name)
                if nat_match:
                    out[ent_text].add(f"nationalité:{nat_match.group(1)}")

            # rejoint l'équipe
            if "rejoint" in sent_text or "rejoindre" in sent_text:
                if "équipe" in sent_text or "team" in sent_text:
                    for org_ent in sent.ents:
                        if org_ent.label_ == "ORG" and org_ent != ent:
                            emploi_patterns[ent.text].add(f"memberOf:{org_ent.text}")

            # travaille chez/à
            if "travaille" in sent_text or "travailler" in sent_text:
                for org_ent in sent.ents:
                    if org_ent.label_ == "ORG" and org_ent != ent:
                        emploi_patterns[ent.text].add(f"worksFor:{org_ent.text}")

            # "[profession] chez [Organisation]"
            for tok in tokens_sent:
                if tok.text.lower() in ("chez", "à"):
                    for i in range(tok.i + 1, min(tok.i + 5, len(tokens_sent))):
                        candidate = tokens_sent[i - sent.start]
                        for org_ent in sent.ents:
                            if org_ent.label_ == "ORG" and org_ent.start == candidate.i:
                                emploi_patterns[ent.text].add(f"worksFor:{org_ent.text}")
                                break

            # extraction par vecteurs
            for tok in sent:
                if tok.i >= ent.start:
                    continue
                if abs(tok.i - ent.start) > 10:
                    continue

                if tok.pos_ == "NOUN" and tok.has_vector and self.VECTEURS_PROFESSIONS is not None:
                    try:
                        if self._cos(tok.vector, self.VECTEURS_PROFESSIONS) > 0.45:
                            out[ent.text].add(tok.text.lower())
                    except Exception:
                        pass

                if tok.pos_ == "ADJ" and tok.has_vector and self.VECTEURS_NATIONALITES is not None:
                    try:
                        if self._cos(tok.vector, self.VECTEURS_NATIONALITES) > 0.50:
                            out[ent.text].add(f"nationalité:{tok.text.lower()}")
                    except Exception:
                        pass

        for person, relations in emploi_patterns.items():
            out[person].update(relations)

        return {k: sorted(list(v)) for k, v in out.items()}

    # ------------------------- SVO -------------------------

    def extraire_relations_svo_ml(self) -> List[Tuple]:
        relations: List[Tuple] = []
        relations_vues = set()

        verbes_a_ignorer = {
            "être", "avoir", "faire", "dire", "aller", "venir",
            "concerner", "mentionner", "signaler", "considérer",
        }

        bruit_med_obj = {"valeurs", "mesures", "taux", "niveau", "dose", "posologie"}

        for sent in self.doc.sents:
            for tok in sent:
                if tok.pos_ != "VERB":
                    continue
                vlemma = lemma_pref(tok).lower()
                if vlemma in verbes_a_ignorer:
                    continue

                sujets = self._collect_sujets(tok)
                objets = self._collect_objets(tok)

                for s in sujets:
                    for o in objets:
                        if s is None or o is None:
                            continue
                        if getattr(s, "i", None) == getattr(o, "i", None):
                            continue

                        s_txt = getattr(s, "text", str(s)).strip()
                        o_txt = getattr(o, "text", str(o)).strip()

                        if ressemble_a_valeur_ou_code(s_txt) or ressemble_a_valeur_ou_code(o_txt):
                            continue
                        if o_txt.lower() in bruit_med_obj:
                            continue

                        if vlemma in ("rendre", "rend"):
                            o_is_place = any(
                                e.text == o_txt and e.label_ in ("LOC", "GPE")
                                for e in self.entites
                            )
                            if not o_is_place:
                                continue

                        key = (s_txt, vlemma, o_txt)
                        if key in relations_vues:
                            continue
                        relations_vues.add(key)
                        relations.append((s, tok, o))

        return relations


def extraire_triplets_complets(doc):
    ext = ExtracteurTripletsRDF_ML(doc)
    return {
        "relations_svo": ext.extraire_relations_svo_ml(),
        "roles": ext.extraire_roles_professions(),
        "localisations": ext.extraire_localisations_ml(),
        "entites_typees": ext.extraire_toutes_entites_typees(),
        "normalisation_personnes": ext.normaliser_entites_ml(),
    }
