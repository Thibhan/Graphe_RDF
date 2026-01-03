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
    """Toujours prendre le texte de l'entité complète si possible."""
    if isinstance(token_or_text, str):
        return token_or_text.strip()

    tok = token_or_text
    try:
        doc = tok.doc
        for ent in doc.ents:
            if ent.start <= tok.i < ent.end:
                return ent.text.strip()
    except Exception:
        pass
    return str(tok.text).strip()


def normaliser_mention_personne(m: str) -> str:
    m = (m or "").strip()
    m = m.strip("\"'«»()[]{}")
    m = re.sub(r"^[,;:.!?]+", "", m)
    m = re.sub(r"[,;:.!?]+$", "", m)
    m = " ".join(m.split())
    return m


def est_verbe_ou_adjectif(text: str, doc) -> bool:
    """Détecte si un texte est un verbe/adjectif isolé (pas une entité)."""
    text_lower = text.lower().strip()

    # Si le texte correspond exactement à une entité → ne PAS le traiter comme verbe
    for ent in doc.ents:
        if ent.text.strip().lower() == text_lower:
            return False

    # Verbes vraiment à ignorer (pas des concepts)
    verbes_ignores = {
        "lancer", "intensifier", "appuyer", "coordonner",
        "financer", "tester", "relier", "cofinancer", "utiliser",
        "rappeler", "engager", "soutenir", "garantir",
        "participer", "optimiser", "experimenter", "etendre", "associer"
    }
    if text_lower in verbes_ignores:
        return True

    # Chercher un token isolé correspondant
    for token in doc:
        if token.text.lower() == text_lower:
            if token.ent_type_ != "":
                return False
            if token.pos_ in ("VERB", "AUX", "ADJ"):
                return True

    return False


def construire_graphe_rdf_generique(
    triplets_extraits: Dict[str, Any],
    doc
) -> Graph:
    """Construit le graphe RDF à partir des triplets extraits."""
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
        roles_liste = roles.get(nom_final, []) + roles.get(nom_propre, [])

        uri = EX[nettoyer_nom(nom_final)]
        person_uris[nom_propre] = uri
        person_uris[nom_final] = uri

        g.add((uri, RDF.type, SCHEMA.Person))
        g.add((uri, SCHEMA.name, Literal(nom_final)))

        for role in roles_liste:
            if role.startswith("nationalité:"):
                nat = role.split(":", 1)[1]
                country_name = nat.capitalize()
                country_uri = EX[nettoyer_nom(f"Pays_{country_name}")]
                g.add((country_uri, RDF.type, SCHEMA.Country))
                g.add((country_uri, SCHEMA.name, Literal(country_name)))
                g.add((uri, SCHEMA.nationality, country_uri))
            elif not role.startswith(("worksFor:", "memberOf:")):
                g.add((uri, SCHEMA.jobTitle, Literal(role)))

    # 1bis) Liens personne → organisation (worksFor / memberOf)
    for nom in set(personnes):
        nom_propre = nom.strip()
        nom_final = normalisation.get(nom_propre, nom_propre)
        roles_liste = roles.get(nom_final, []) + roles.get(nom_propre, [])
        person_uri = person_uris.get(nom_final) or person_uris.get(nom_propre)
        if person_uri is None:
            continue

        for role in roles_liste:
            if role.startswith("worksFor:"):
                org_name = role.split(":", 1)[1].strip()
                org_uri = org_uris.get(org_name)
                if org_uri is None:
                    org_uri = EX[nettoyer_nom(org_name)]
                    org_uris[org_name] = org_uri
                    g.add((org_uri, RDF.type, SCHEMA.Organization))
                    g.add((org_uri, SCHEMA.name, Literal(org_name)))
                g.add((person_uri, SCHEMA.worksFor, org_uri))

            elif role.startswith("memberOf:"):
                org_name = role.split(":", 1)[1].strip()
                org_uri = org_uris.get(org_name)
                if org_uri is None:
                    org_uri = EX[nettoyer_nom(org_name)]
                    org_uris[org_name] = org_uri
                    g.add((org_uri, RDF.type, SCHEMA.Organization))
                    g.add((org_uri, SCHEMA.name, Literal(org_name)))
                g.add((person_uri, SCHEMA.memberOf, org_uri))

    # 2) LIEUX ET PAYS
    lieux = entites.get("LOC", []) + entites.get("GPE", [])
    pays_connus = {
        "france", "allemagne", "italie", "espagne", "belgique",
        "portugal", "pays-bas", "luxembourg", "royaume-uni"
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

    # 3) ORGANISATIONS
    for nom_org in set(entites.get("ORG", [])):
        nom_propre = nom_org.strip()
        uri = EX[nettoyer_nom(nom_propre)]
        org_uris[nom_propre] = uri
        g.add((uri, RDF.type, SCHEMA.Organization))
        g.add((uri, SCHEMA.name, Literal(nom_propre)))

    # 3bis) Autres entités nommées → Thing
    for label, valeurs in entites.items():
        if label in ("PERSON", "PER", "ORG", "LOC", "GPE"):
            continue
        for nom_autre in valeurs:
            nom_propre = nom_autre.strip()
            if nom_propre in concept_uris:
                continue
            uri = EX[nettoyer_nom(nom_propre)]
            concept_uris[nom_propre] = uri
            g.add((uri, RDF.type, SCHEMA.Thing))
            g.add((uri, SCHEMA.name, Literal(nom_propre)))

    # 4) RELATIONS SVO
    verbes_declares = set()

    for sujet_tok, verbe_tok, objet_tok in triplets_extraits["relations_svo"]:
        sujet_text = meilleur_texte_mention(sujet_tok)
        objet_text = meilleur_texte_mention(objet_tok)
        sujet_text = normalisation.get(sujet_text, sujet_text)
        objet_text = normalisation.get(objet_text, objet_text)

        # Skip si sujet ou objet est un verbe isolé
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

            # Créer Thing si ce n'est pas un verbe isolé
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

        verbe_lemma = verbe_tok.lemma_.lower()
        verbe_uri = EX[nettoyer_nom(verbe_lemma)]
        if verbe_lemma not in verbes_declares:
            g.add((verbe_uri, RDF.type, RDF.Property))
            g.add((verbe_uri, RDFS.label, Literal(verbe_lemma, lang="fr")))
            verbes_declares.add(verbe_lemma)

        g.add((sujet_uri, verbe_uri, objet_uri))

    return g


if __name__ == "__main__":
    texte = """
    Depuis 2022, la France a renforcé sa stratégie pour les véhicules automatisés et connectés en lançant de nouveaux appels à projets financés par le plan France 2030. Plusieurs démonstrateurs de navettes autonomes ont été déployés dans des villes pilotes comme Lyon, Toulouse et Nice, en partenariat avec des industriels européens spécialisés dans l’IA embarquée. La Commission européenne, via le partenariat CCAM et différents programmes Horizon Europe, cofinance également des corridors 5G transfrontaliers afin de tester des services de mobilité partagée et de logistique urbaine basés sur des véhicules sans conducteur.
    """.strip()

    texte = nettoyer_texte_pour_spacy(texte)

    print("=" * 60)
    print("EXTRACTION RDF CORRIGÉE")
    print("=" * 60)

    print("\n[1/3] Annotation du texte...")
    doc = annoter_texte(texte, patterns_path="patterns.jsonl")
    print(f" ✓ {len(doc)} tokens | {len(list(doc.sents))} phrases | {len(doc.ents)} entités")

    print("\n[2/3] Extraction des triplets...")
    triplets = extraire_triplets_complets(doc)
    print(f" ✓ {len(triplets['relations_svo'])} relations SVO")

    print("\n[3/3] Construction du graphe RDF...")
    g = construire_graphe_rdf_generique(triplets, doc)
    print(f" ✓ {len(g)} triplets RDF générés")

    g.serialize("graph_final.ttl", format="turtle")
    print("\n✓ Graphe sauvegardé: graph_final.ttl")

    visualiser_rdf_graphviz(g, output_file="graph_final", out_format="svg")
    print("✓ Visualisation: graph_final.svg")

    print("\n📊 Statistiques des entités créées:")
    from collections import Counter
    types_count = Counter()
    for s, p, o in g.triples((None, RDF.type, None)):
        types_count[str(o)] += 1
    for type_uri, count in types_count.most_common():
        type_name = type_uri.split("/")[-1]
        print(f"   {type_name}: {count}")
