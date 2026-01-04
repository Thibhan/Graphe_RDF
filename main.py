from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict

from rdflib import Graph, Literal, Namespace
from rdflib.namespace import RDF, RDFS

from Transform_Text_Bruit import annoter_texte
from Rdf import extraire_triplets_complets
from vis import visualiser_rdf_graphviz

EX = Namespace("http://projetextract.org/")
SCHEMA = Namespace("http://schema.org/")

def log(msg: str) -> None:
    print(f"[MAIN] {msg}")

def nettoyer_nom(nom: str) -> str:
    s = (nom or "").strip()
    s = s.replace("'", "").replace("’", "")
    s = s.replace(" ", "_").replace("-", "_")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^A-Za-z0-9_]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s if s else "Inconnu"

def nettoyer_texte_pour_spacy(texte: str) -> str:
    t = texte.replace("\r\n", "\n")
    t = t.replace("\n\n", " ")
    t = t.replace("\n", " ")
    t = " ".join(t.split())
    return t

def meilleur_texte_mention(token_or_text) -> str:
    """
    Retourne un texte de mention le plus informatif possible :
    - si string : retourne la chaîne nettoyée
    - si Token/Span : remonte à l'entité nommée englobante si elle existe,
      sinon retourne le texte du token/span.
    AUCUNE logique métier ou dictionnaire spécifique ici.
    """
    # Cas déjà texte
    if isinstance(token_or_text, str):
        return token_or_text.strip()

    tok = token_or_text

    # Essayer de récupérer l'entité nommée complète
    try:
        doc = tok.doc
        for ent in doc.ents:
            if ent.start <= tok.i < ent.end:
                return ent.text.strip()
    except Exception:
        pass

    # Fallback : texte brut du token/span
    return getattr(tok, "text", str(tok)).strip()

def normaliser_mention_personne(m: str) -> str:
    m = (m or "").strip()
    m = m.strip("\"'«»()[]{}")
    m = re.sub(r"^[,;:.!?]+", "", m)
    m = re.sub(r"[,;:.!?]+$", "", m)
    m = " ".join(m.split())
    return m

def est_verbe_ou_adjectif(text: str, doc) -> bool:
    """
    Détecte si un texte est un verbe/adjectif isolé (pas une entité).
    Logique générique, sans mots métiers.
    """
    text_lower = text.lower().strip()

    # Si le texte correspond exactement à une entité → ne PAS le traiter comme verbe
    for ent in doc.ents:
        if ent.text.strip().lower() == text_lower:
            return False

    # Verbes vides très fréquents qu'on ne veut pas transformer en concepts
    verbes_ignores = {
        "être", "avoir", "faire", "dire", "aller", "venir",
        "concerner", "mentionner", "signaler", "considérer",
    }

    if text_lower in verbes_ignores:
        return True

    # Chercher un token isolé correspondant dans le doc
    for token in doc:
        if token.text.lower() == text_lower:
            if token.ent_type_ != "":
                return False
            if token.pos_ in ("VERB", "AUX", "ADJ"):
                return True

    return False

# =====================================================================
# Construction du graphe RDF générique
# =====================================================================

def construire_graphe_rdf_generique(triplets_extraits, doc):
    g = Graph()
    g.bind("ex", EX)
    g.bind("schema", SCHEMA)
    g.bind("rdfs", RDFS)

    person_uris: Dict[str, Any] = {}
    lieu_uris: Dict[str, Any] = {}
    org_uris: Dict[str, Any] = {}
    concept_uris: Dict[str, Any] = {}

    normalisation = triplets_extraits.get("normalisation_personnes", {})
    entites = triplets_extraits["entites_typees"]
    roles = triplets_extraits["roles"]

    # 1) PERSONNES
    personnes = entites.get("PERSON", []) + entites.get("PER", [])
    for nom in set(personnes):
        nom_propre = nom.strip()
        nom_final = normalisation.get(nom_propre, nom_propre)
        uri = EX[nettoyer_nom(nom_final)]
        person_uris[nom_propre] = uri
        person_uris[nom_final] = uri
        g.add((uri, RDF.type, SCHEMA.Person))
        g.add((uri, SCHEMA.name, Literal(nom_final)))

    for nom in set(personnes):
        nom_propre = nom.strip()
        nom_final = normalisation.get(nom_propre, nom_propre)
        personuri = person_uris.get(nom_final) or person_uris.get(nom_propre)
        if personuri is None:
            continue
        for role in roles.get(nom_final, []) + roles.get(nom_propre, []):
            if role.startswith("worksFor:") or role.startswith("memberOf:"):
                orgname = role.split(":", 1)[1].strip()
                orguri = org_uris.get(orgname)
                if orguri is None:
                    orguri = EX[nettoyer_nom(orgname)]
                    org_uris[orgname] = orguri
                    g.add((orguri, RDF.type, SCHEMA.Organization))
                    g.add((orguri, SCHEMA.name, Literal(orgname)))
                prop = SCHEMA.memberOf if role.startswith("memberOf") else SCHEMA.worksFor
                g.add((personuri, prop, orguri))
            elif role.startswith("nationalité:"):
                countryname = role.split(":", 1)[1].capitalize()
                countryuri = EX[nettoyer_nom("Pays" + countryname)]
                g.add((countryuri, RDF.type, SCHEMA.Country))
                g.add((countryuri, SCHEMA.name, Literal(countryname)))
                g.add((personuri, SCHEMA.nationality, countryuri))
            else:
                g.add((personuri, SCHEMA.jobTitle, Literal(role)))

    # 2) LIEUX / PAYS
    lieux = entites.get("LOC", []) + entites.get("GPE", [])
    pays_connus = {
        "france", "allemagne", "italie", "espagne", "belgique",
        "portugal", "pays-bas", "luxembourg", "royaume-uni",
    }

    for nom in set(lieux):
        nom_propre = nom.strip()
        est_pays = nom_propre.lower() in pays_connus
        uri = EX[nettoyer_nom(nom_propre)]
        lieu_uris[nom_propre] = uri
        if est_pays:
            g.add((uri, RDF.type, SCHEMA.Country))
        else:
            g.add((uri, RDF.type, SCHEMA.Place))
        g.add((uri, SCHEMA.name, Literal(nom_propre)))

    # 3) ORG
    for nomorg in set(entites.get("ORG", [])):
        nom_propre = nomorg.strip()
        uri = EX[nettoyer_nom(nom_propre)]
        org_uris[nom_propre] = uri
        g.add((uri, RDF.type, SCHEMA.Organization))
        g.add((uri, SCHEMA.name, Literal(nom_propre)))

    # 3 bis) autres entités -> Thing
    for label, valeurs in entites.items():
        if label in ("PERSON", "PER", "ORG", "LOC", "GPE"):
            continue
        for nomautre in valeurs:
            nom_propre = nomautre.strip()
            if nom_propre in concept_uris:
                continue
            uri = EX[nettoyer_nom(nom_propre)]
            concept_uris[nom_propre] = uri
            g.add((uri, RDF.type, SCHEMA.Thing))
            g.add((uri, SCHEMA.name, Literal(nom_propre)))

    # 3 ter) LOCALISATIONS -> schema:location
    localisations = triplets_extraits.get("localisations", {})
    for nom_personne, lieux_pers in localisations.items():
        personuri = person_uris.get(nom_personne)
        if personuri is None:
            continue
        for nom_lieu in lieux_pers:
            placeuri = lieu_uris.get(nom_lieu)
            if placeuri is None:
                continue
            g.add((personuri, SCHEMA.location, placeuri))

    # 4) RELATIONS SVO -> propriétés RDF
    verbes_declares = set()

    for sujet_tok, verbe_tok, objet_tok in triplets_extraits["relations_svo"]:
        sujet_text = meilleur_texte_mention(sujet_tok)
        objet_text = meilleur_texte_mention(objet_tok)

        sujet_text = normalisation.get(sujet_text, sujet_text)
        objet_text = normalisation.get(objet_text, objet_text)

        if est_verbe_ou_adjectif(sujet_text, doc) or est_verbe_ou_adjectif(objet_text, doc):
            continue

        def get_or_create_uri(text: str):
            if text in person_uris:
                return person_uris[text]
            if text in lieu_uris:
                return lieu_uris[text]
            if text in org_uris:
                return org_uris[text]
            if text in concept_uris:
                return concept_uris[text]
            if est_verbe_ou_adjectif(text, doc):
                return None
            uri_local = EX[nettoyer_nom(text)]
            concept_uris[text] = uri_local
            g.add((uri_local, RDF.type, SCHEMA.Thing))
            g.add((uri_local, SCHEMA.name, Literal(text)))
            return uri_local

        sujet_uri = get_or_create_uri(sujet_text)
        objet_uri = get_or_create_uri(objet_text)
        if sujet_uri is None or objet_uri is None:
            continue

        vlemma = verbe_tok.lemma_.lower()
        verbe_uri = EX[nettoyer_nom(vlemma)]
        if vlemma not in verbes_declares:
            g.add((verbe_uri, RDF.type, RDF.Property))
            g.add((verbe_uri, RDFS.label, Literal(vlemma, lang="fr")))
            verbes_declares.add(vlemma)

        g.add((sujet_uri, verbe_uri, objet_uri))

    return g

# =====================================================================
# MAIN (exemple de test : à adapter ou remplacer par ton texte)
# =====================================================================

if __name__ == "__main__":
    texte = """
    Depuis 2021, le service de gériatrie du CHU de Bordeaux suit régulièrement des patients âgés atteints d’insuffisance cardiaque avancée. Le Dr Dupont coordonne une équipe pluridisciplinaire composée de cardiologues, d’infirmiers d’éducation thérapeutique, de kinésithérapeutes et d’une psychologue. L’équipe travaille en étroite collaboration avec les médecins généralistes de la région et les infirmiers libéraux pour adapter les traitements et organiser le retour à domicile. Lorsqu’un patient présente une décompensation aiguë, le service l’hospitalise en unité de soins intensifs et initie rapidement une perfusion de diurétiques et d’inotropes. Les cardiologues analysent ensuite les résultats des examens biologiques et d’imagerie, ajustent finement les médicaments et expliquent aux patients ainsi qu’à leurs proches les mesures à suivre pour prévenir les rechutes. Grâce à cette prise en charge coordonnée et à un programme structuré d’éducation thérapeutique, l’hôpital réduit significativement le nombre de réhospitalisations précoces et améliore la qualité de vie des patients fragiles. Selon le dernier audit interne, le service a aussi diminué la durée moyenne de séjour et augmenté l’adhésion des patients aux traitements prescrits.
    """.strip()

    log("=== [1/3] Nettoyage texte ===")
    texte = nettoyer_texte_pour_spacy(texte)
    log(f"Texte nettoyé : {texte}")

    log("=== [2/3] Annotation du texte ===")
    doc = annoter_texte(texte, patterns_path="patterns.jsonl")
    log(f"Doc annoté : {len(doc)} tokens | {len(list(doc.sents))} phrases | {len(doc.ents)} entités")
    log(f"Entités : {[(e.text, e.label_) for e in doc.ents]}")

    log("=== [3/3] Extraction des triplets ===")
    triplets = extraire_triplets_complets(doc)

    print("[MAIN]   Entités typées :", triplets["entites_typees"])
    print("[MAIN]   Rôles :", triplets["roles"])
    print("[MAIN]   Relations SVO :", [
        (meilleur_texte_mention(s), v.lemma_, meilleur_texte_mention(o))
        for (s, v, o) in triplets["relations_svo"]
    ])
    print("[MAIN]   Localisations :", triplets["localisations"])

    log("=== Construction du graphe RDF ===")
    g = construire_graphe_rdf_generique(triplets, doc)

    fichier_ttl = "graph_final.ttl"
    g.serialize(fichier_ttl, format="turtle")
    log(f"Graphe sauvegardé: {fichier_ttl}")

    visualiser_rdf_graphviz(g, output_file="graph_final", out_format="svg")
    log("Visualisation sauvegardée: graph_final.svg")

    from collections import Counter
    types_count = Counter()
    for s, p, o in g.triples((None, RDF.type, None)):
        types_count[str(o)] += 1

    log("=== Statistiques des entités créées ===")
    for type_uri, count in types_count.most_common():
        type_name = type_uri.split("/")[-1]
        log(f"  {type_name}: {count}")
