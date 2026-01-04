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
    - localisations PER/LOC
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

    def _resoudre_pronom_pluriel(self, token_pron):
        low = token_pron.text.lower()
        if low not in {"ils", "elles", "eux"}:
            return []
        candidats = [ent for ent in self.person_entities if ent.end <= token_pron.i]
        if not candidats:
            return []
        candidats = candidats[-2:]  # les 2 dernières personnes
        return [ent.root for ent in candidats]

    def _expand_mention(self, token):
        # Si déjà dans une entité nommée
        for ent in self.entites:
            if ent.start <= token.i < ent.end:
                return token

        low = token.text.lower()

        # Pronoms singuliers
        if token.pos_ == "PRON" and low in {"il", "elle", "lui"}:
            return self._resoudre_pronom_singulier(token)

        # Pronoms pluriels
        if token.pos_ == "PRON" and low in {"ils", "elles", "eux"}:
            candidats = self._resoudre_pronom_pluriel(token)
            if candidats:
                return candidats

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

    # ------------------------- Noun chunks / quantifieurs -------------------------

    def _expand_with_noun_chunk(self, obj):
        """
        Si obj est un token nominal non couvert par une entité,
        remonter au chunk nominal complet si possible.
        """
        # Span (entité ou chunk) -> on garde
        if hasattr(obj, "start") and hasattr(obj, "end") and hasattr(obj, "root"):
            return obj

        if not hasattr(obj, "i"):
            return obj

        token = obj

        # Ne pas re-wrap si déjà dans une entité nommée
        for ent in self.entites:
            if ent.start <= token.i < ent.end:
                return ent

        # Chercher un noun_chunk qui contient ce token
        try:
            for chunk in token.doc.noun_chunks:
                if chunk.start <= token.i < chunk.end:
                    return chunk
        except Exception:
            pass

        return token

    def _expand_quantifieur(self, span_or_token):
        """
        Si l'objet est un quantifieur du type 'le nombre', 'le taux', etc.,
        on étend jusqu'au 'de X' qui suit pour avoir
        'le nombre de réhospitalisations' plutôt que juste 'le nombre'.
        """
        doc = self.doc

        if hasattr(span_or_token, "start") and hasattr(span_or_token, "end"):
            start = span_or_token.start
            end = span_or_token.end
        else:
            if not hasattr(span_or_token, "i"):
                return span_or_token
            start = span_or_token.i
            end = span_or_token.i + 1

        root = doc[start:end]
        root_text = root.text.lower().strip()
        QUANTIF = {"le nombre", "nombre", "le taux", "taux", "la quantité", "quantité"}

        if root_text not in QUANTIF:
            return span_or_token

        i = end
        # Chercher 'de/du/des ...' puis noms/adjectifs
        while i < len(doc) and doc[i].text.lower() in {"de", "des", "du"}:
            i += 1
            # Skipper déterminants / prépositions supplémentaires
            while i < len(doc) and doc[i].pos_ in {"DET", "ADP"}:
                i += 1
            # Prendre les noms / adjacents
            while i < len(doc) and doc[i].pos_ in {"NOUN", "PROPN", "ADJ"}:
                i += 1

        return doc[start:i]

    # ------------------------- SVO helpers -------------------------

    def _collect_sujets(self, verbe):
        sujets = []
        for child in verbe.children:
            if "subj" in child.dep_:
                # remonter au span d'entité si possible (pour éviter "service" seul)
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

    def _collect_objets(self, verbe):
        objets = []

        # objets directs/indirects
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

        # compléments prépositionnels (prépositions à ignorer)
        PREP_A_IGNORER = (
            "à", "au", "aux", "en", "dans", "sur", "sous",
            "chez", "via", "par", "pour", "pendant",
        )
        for child in verbe.children:
            if child.dep_.startswith("obl") or child.dep_ == "prep":
                if child.text.lower() in PREP_A_IGNORER:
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
        """
        Associe chaque personne aux lieux proches dans le texte,
        en regardant dans une fenêtre de phrases autour de la phrase
        où la personne apparaît.
        """
        locs = defaultdict(set)
        sents = list(self.doc.sents)
        sent_index = {sent: i for i, sent in enumerate(sents)}

        lieux_par_phrase = []
        for sent in sents:
            lieux = [e for e in sent.ents if e.label_ in ("LOC", "GPE")]
            lieux_par_phrase.append(lieux)

        WINDOW = 1  # ±1 phrase

        for ent in self.entites:
            if ent.label_ not in ("PER", "PERSON"):
                continue
            sent = ent.sent
            i = sent_index.get(sent, None)
            if i is None:
                continue
            for j in range(max(0, i - WINDOW), min(len(sents), i + WINDOW + 1)):
                for l in lieux_par_phrase[j]:
                    locs[ent.text].add(l.text)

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

            # pattern "X, [profession] ..."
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

            # "[profession] chez/à [Organisation]"
            for tok in tokens_sent:
                if tok.text.lower() in ("chez", "à"):
                    for i in range(tok.i + 1, min(tok.i + 5, len(tokens_sent))):
                        candidate = tokens_sent[i - sent.start]
                        for org_ent in sent.ents:
                            if org_ent.label_ == "ORG" and org_ent.start == candidate.i:
                                emploi_patterns[ent.text].add(f"worksFor:{org_ent.text}")
                                break

            # extraction par vecteurs (proche de professions / nationalités)
            for tok in sent:
                if tok.i >= ent.start:
                    continue
                if abs(tok.i - ent.start) > 10:
                    continue
                if tok.pos_ == "NOUN" and tok.has_vector and self.VECTEURS_PROFESSIONS is not None:
                    try:
                        if self._cos(tok.vector, self.VECTEURS_PROFESSIONS) > 0.45:
                            out[ent_text].add(tok.text.lower())
                    except Exception:
                        pass
                if tok.pos_ == "ADJ" and tok.has_vector and self.VECTEURS_NATIONALITES is not None:
                    try:
                        if self._cos(tok.vector, self.VECTEURS_NATIONALITES) > 0.50:
                            out[ent_text].add(f"nationalité:{tok.text.lower()}")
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
        bruit_obj = {"Grâce", "Selon", "Suite", "Après"}
        MARQUEURS_DISCOURS = ("grâce à ", "suite à ", "en raison de ")

        def _flatten_mentions(mentions):
            out = []
            for m in mentions:
                if isinstance(m, list):
                    out.extend(m)
                else:
                    out.append(m)
            return out

        for sent in self.doc.sents:
            for tok in sent:
                if tok.pos_ != "VERB":
                    continue

                vlemma = lemma_pref(tok).lower()
                if vlemma in verbes_a_ignorer:
                    continue

                sujets = _flatten_mentions(self._collect_sujets(tok))
                objets = _flatten_mentions(self._collect_objets(tok))

                # Enrichir sujets/objets avec noun chunks
                sujets_ext = []
                for s in sujets:
                    if hasattr(s, "i"):
                        sujets_ext.append(self._expand_with_noun_chunk(s))
                    else:
                        sujets_ext.append(s)
                sujets = self._dedup(sujets_ext)

                objets_ext = []
                for o in objets:
                    if hasattr(o, "i"):
                        o2 = self._expand_with_noun_chunk(o)
                        o2 = self._expand_quantifieur(o2)
                        objets_ext.append(o2)
                    else:
                        objets_ext.append(o)
                objets = self._dedup(objets_ext)

                # Remonter les objets vers les entités complètes quand c’est des sous-tokens
                objets_filtres = []
                for o in objets:
                    ent_complete = None
                    for ent in self.entites:
                        if hasattr(o, "i") and ent.start <= o.i < ent.end:
                            ent_complete = ent
                            break
                    if ent_complete is not None:
                        objets_filtres.append(ent_complete.root)
                    else:
                        objets_filtres.append(o)
                objets = objets_filtres

                for s in sujets:
                    for o in objets:
                        if s is None or o is None:
                            continue

                        s_txt = getattr(s, "text", str(s)).strip()
                        o_txt = getattr(o, "text", str(o)).strip()

                        if s_txt == o_txt:
                            continue

                        if ressemble_a_valeur_ou_code(s_txt) or ressemble_a_valeur_ou_code(o_txt):
                            continue
                        if o_txt.lower() in bruit_med_obj:
                            continue

                        # bruit discursif (cause, discours) qu'on ne veut pas comme objet
                        o_lower = o_txt.lower()
                        if o_txt in bruit_obj or any(o_lower.startswith(m) for m in MARQUEURS_DISCOURS):
                            continue

                        # Filtre spécifique pour "rendre" qui attend un lieu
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
