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

    # apostrophes typographiques + classiques
    s = s.replace("’", "").replace("'", "")

    # espaces / tirets -> underscore
    s = s.replace(" ", "_").replace("-", "_")

    # enlever accents
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))

    # garder [A-Za-z0-9_]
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
    """Token spaCy -> texte d'entité si possible (sinon token.text)."""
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

    # enlever quotes/parenthèses fréquentes
    m = m.strip("“”\"'«»()[]{}")

    # enlever ponctuation en début/fin
    m = re.sub(r"^[,;:.!?]+", "", m)
    m = re.sub(r"[,;:.!?]+$", "", m)

    # normaliser espaces
    m = " ".join(m.split())
    return m


def resoudre_alias_personne(mention: str, person_uris: Dict[str, Any]) -> str:
    """
    Résout :
    - mention exacte déjà connue
    - prénom seul -> unique nom complet connu commençant par "Prénom "
    """
    m = normaliser_mention_personne(mention)

    if m in person_uris:
        return m

    candidats = [
        full for full in person_uris.keys()
        if full.lower().startswith(m.lower() + " ")
    ]
    uniques = list(dict.fromkeys(candidats))
    if len(uniques) == 1:
        return uniques[0]
    return m


def lemma_pref(tok) -> str:
    ctx = getattr(tok._, "ctx_lemma", None)
    if ctx:
        return str(ctx).strip()
    return str(tok.lemma_).strip()


def normaliser_predicat(verbe_tok, objet_text: str, lieu_uris: Dict[str, Any]) -> str:
    verbe = lemma_pref(verbe_tok)

    # "vit" + lieu => "vivre"
    if verbe_tok.text.lower() == "vit" and objet_text in lieu_uris:
        verbe = "vivre"

    # normalisation simple
    if verbe_tok.text.lower() == "présente":
        verbe = "présenter"

    return verbe


def get_or_create_ressource(
    g: Graph,
    texte: str,
    person_uris: Dict[str, Any],
    lieu_uris: Dict[str, Any],
    org_uris: Dict[str, Any],
    concept_uris: Dict[str, Any],
    schema_type=None,
):
    if texte in person_uris:
        return person_uris[texte]
    if texte in lieu_uris:
        return lieu_uris[texte]
    if texte in org_uris:
        return org_uris[texte]

    if texte not in concept_uris:
        uri = EX[nettoyer_nom(texte)]
        concept_uris[texte] = uri

        if schema_type is None:
            schema_type = SCHEMA.Thing

        g.add((uri, RDF.type, schema_type))
        g.add((uri, SCHEMA.name, Literal(texte)))

    return concept_uris[texte]

def ressemble_a_valeur_ou_code(x: str) -> bool:
    x = (x or "").strip()
    if any(c.isdigit() for c in x):
        return True
    if len(x) <= 2:
        return True
    if re.search(r"(mg|ml|mmol|ng|%|°c|l/min)", x.lower()):
        return True
    return False


def ressemble_a_organisation(nom: str) -> bool:
    nom = (nom or "").strip()
    if len(nom.split()) >= 2:
        return True
    return bool(re.fullmatch(r"[A-Z]{3,6}", nom))  # acronyme plausible

def score_confiance_personne(mention: str, roles_liste: list[str]) -> int:
    """
    Score générique pour décider Person vs Thing.
    Objectif: éviter de typer Person des acronymes/termes techniques (HBPM, DFG, Kafka, Doppler, etc.)
    tout en gardant les vrais "Prénom Nom" (Nadia Khelifi, Paul Durieux, Dr L. Khelifi...).

    Seuil conseillé: Person si score >= 2
    """
    m = normaliser_mention_personne(mention)
    tokens = [t for t in m.split() if t]
    score = 0

    # Rejets rapides (valeurs / codes / dates)
    if any(c.isdigit() for c in m):
        return -10
    if len(m) <= 2:
        return -10

    # Titres médicaux (aide les "Dr X" / "Pr Y")
    if tokens and tokens[0].lower().strip(".") in {"dr", "pr", "mme", "m", "mr"}:
        score += 2

    # Format typique personne: au moins 2 tokens
    if len(tokens) >= 2:
        score += 3
    else:
        score -= 2  # 1 token = suspect (Kafka, Doppler...)

    # Acronymes (tout en majuscules) => pas une personne en général
    if m.isupper():
        score -= 4

    # Beaucoup de caractères non alphabétiques => suspect
    alpha = sum(ch.isalpha() for ch in m)
    if alpha / max(1, len(m)) < 0.6:
        score -= 3

    # Indice de rôle/nationalité détecté autour de la mention
    if roles_liste:
        score += 1

    return score



def construire_graphe_rdf(triplets_extraits: Dict[str, Any]) -> Graph:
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

    # 1) Personnes (avec "garde-fou" générique)
    personnes = entites.get("PERSON", []) + entites.get("PER", [])
    personnes_vues = set()

    for nom in set(personnes):
        nom_propre = nom.strip()
        nom_final = normalisation.get(nom_propre, nom_propre)

        if nom_final in personnes_vues:
            if nom_propre != nom_final and nom_final in person_uris:
                person_uris[nom_propre] = person_uris[nom_final]
            continue

        # rôle/profession détecté pour cette mention
        roles_liste = roles.get(nom_final, []) + roles.get(nom_propre, [])

        # décider si c'est une Person ou pas (fallback Thing)
        sc = score_confiance_personne(nom_final, roles_liste)
        schema_type = SCHEMA.Person if sc >= 2 else SCHEMA.Thing


        personnes_vues.add(nom_final)
        uri = EX[nettoyer_nom(nom_final)]
        person_uris[nom_propre] = uri
        person_uris[nom_final] = uri

        g.add((uri, RDF.type, schema_type))
        g.add((uri, SCHEMA.name, Literal(nom_final)))

        # n'ajouter jobTitle/nationalité que si on a décidé que c'est bien une Person
        if schema_type == SCHEMA.Person:
            for role in roles_liste:
                if role.startswith("nationalité:"):
                    nat = role.split(":", 1)[1]
                    g.add((uri, EX.nationalite, Literal(nat)))
                else:
                    g.add((uri, SCHEMA.jobTitle, Literal(role)))

    # 2) Lieux
    # 2) Lieux (garde-fou anti HR_122 / O2 / dates / etc.)
    lieux = entites.get("LOC", []) + entites.get("GPE", [])
    for nom in set(lieux):
        nom_propre = nom.strip()

        if ressemble_a_valeur_ou_code(nom_propre):
            # on évite de typer Place, on met Thing
            get_or_create_ressource(
                g, nom_propre, person_uris, lieu_uris, org_uris, concept_uris, schema_type=SCHEMA.Thing
            )
            continue

        uri = EX[nettoyer_nom(nom_propre)]
        lieu_uris[nom_propre] = uri
        g.add((uri, RDF.type, SCHEMA.Place))
        g.add((uri, SCHEMA.name, Literal(nom_propre)))


    # 3) Organisations
    # 3) Organisations (garde-fou: si pas plausible => Thing)
    for nom_org in set(entites.get("ORG", [])):
        nom_propre = nom_org.strip()
        uri = EX[nettoyer_nom(nom_propre)]
        org_uris[nom_propre] = uri

        schema_type = SCHEMA.Organization if ressemble_a_organisation(nom_propre) else SCHEMA.Thing
        g.add((uri, RDF.type, schema_type))
        g.add((uri, SCHEMA.name, Literal(nom_propre)))


    # 4) Personne -> lieu (co-occurrence)
    localisations = triplets_extraits["localisations"]
    for personne, lieux_list in localisations.items():
        pers = normalisation.get(personne, personne)
        pers = resoudre_alias_personne(pers, person_uris)

        pers_uri = person_uris.get(pers) or person_uris.get(personne)
        if not pers_uri:
            pers_uri = get_or_create_ressource(
                g,
                pers,
                person_uris,
                lieu_uris,
                org_uris,
                concept_uris,
                schema_type=SCHEMA.Thing,
            )

        for lieu in lieux_list:
            lieu_uri = lieu_uris.get(lieu)
            if not lieu_uri:
                lieu_uri = get_or_create_ressource(
                    g,
                    lieu,
                    person_uris,
                    lieu_uris,
                    org_uris,
                    concept_uris,
                    schema_type=SCHEMA.Thing,
                )
            g.add((pers_uri, EX.associeA, lieu_uri))

    # 5) Relations SVO
    pronoms_a_ignorer = {"il", "elle", "ils", "elles", "qui", "que", "dont", "où"}

    for sujet_tok, verbe_tok, objet_tok in triplets_extraits["relations_svo"]:
        sujet_text_raw = meilleur_texte_mention(sujet_tok)
        objet_text_raw = meilleur_texte_mention(objet_tok)

        sujet_text = normalisation.get(sujet_text_raw, sujet_text_raw)
        objet_text = normalisation.get(objet_text_raw, objet_text_raw)

        sujet_text = normaliser_mention_personne(sujet_text)
        objet_text = normaliser_mention_personne(objet_text)

        if sujet_text.lower() in pronoms_a_ignorer:
            continue
        if objet_text.lower() in pronoms_a_ignorer:
            continue

        sujet_text = resoudre_alias_personne(sujet_text, person_uris)
        objet_text = resoudre_alias_personne(objet_text, person_uris)

        verbe = normaliser_predicat(verbe_tok, objet_text, lieu_uris)
        verbe_uri = EX[nettoyer_nom(verbe)]

        sujet_uri = get_or_create_ressource(
            g,
            sujet_text,
            person_uris,
            lieu_uris,
            org_uris,
            concept_uris,
            schema_type=SCHEMA.Thing,
        )
        objet_uri = get_or_create_ressource(
            g,
            objet_text,
            person_uris,
            lieu_uris,
            org_uris,
            concept_uris,
            schema_type=SCHEMA.Thing,
        )

        g.add((sujet_uri, verbe_uri, objet_uri))
        g.add((verbe_uri, RDFS.label, Literal(verbe)))

        # mapping Schema.org bonus
        if verbe == "travailler" and objet_text in org_uris:
            g.add((sujet_uri, SCHEMA.worksFor, objet_uri))

    return g


if __name__ == "__main__":
    texte = """
    À Marseille, la chercheuse franco-algérienne Nadia Khelifi rejoint l’équipe “Data & IA” d’Airbus Helicopters, après un passage chez l’INRIA.
    Le même jour, elle rencontre Paul Durieux, directeur de programme, qui travaille à Airbus depuis 2018 et coordonne un partenariat avec l’Université Paris-Saclay.
    Paul Durieux vit à Aix-en-Provence, mais il se rend souvent à Paris pour des réunions où Nadia Khelifi présente un prototype de détection de fraude à la Banque de France.
    Pendant la visite, Nadia discute avec Lamine Diallo, ingénieur sénégalais chez Capgemini, qui conseille l’équipe sur Kafka et Spark.
    À Lyon, Sophie Martin signe un accord avec Orange, puis elle annonce que l’entreprise finance un laboratoire commun à Grenoble.
    Plus tard, Paul Durieux écrit à Nadia Khelifi et lui demande d’appeler Karim Benali, car ce dernier connaît bien les contraintes de sécurité de Microsoft France.
    Karim Benali quitte Bordeaux en train, arrive à Paris en soirée et rencontre Sophie Martin près de la gare, où ils planifient une démonstration publique.
    Le lendemain, Nadia Khelifi visite le musée d’Orsay avec Paul Durieux, puis elle rejoint Lamine Diallo à Nantes pour tester l’API sur des données réelles.
    Enfin, l’équipe publie un rapport interne, et Airbus déclare que le projet sera étendu à Toulouse si les résultats confirment les hypothèses.
    """.strip()

    texte = nettoyer_texte_pour_spacy(texte)

    print("=" * 60)
    print("EXTRACTION DE TRIPLETS RDF DEPUIS TEXTE NATUREL")
    print("=" * 60)

    print("\n[1/5] Annotation du texte avec spaCy...")
    doc = annoter_texte(texte, patterns_path="patterns.jsonl")

    print("\n--- DEBUG ctx_lemma ---")
    for t in doc:
        if t.text.lower() in ("vit", "présente", "presentе", "présenter"):
            print("DBG", t.text, "| spacy=", t.lemma_, "| ctx=", getattr(t._, "ctx_lemma", None), "| pos=", t.pos_)

    print(f" ✓ {len(doc)} tokens analysés")
    print(f" ✓ {len(list(doc.sents))} phrases détectées")
    print(f" ✓ {len(doc.ents)} entités nommées trouvées")

    print("\n--- ENTITÉS spaCy ---")
    for ent in doc.ents:
        print(f" • {ent.text} -> {ent.label_}")

    print("\n[2/5] Extraction des triplets...")
    triplets = extraire_triplets_complets(doc)

    print("\n[3/5] Relations Sujet-Verbe-Objet (SVO) ---")
    if not triplets["relations_svo"]:
        print(" (aucune relation SVO)")
    else:
        lieux_set = set(triplets["entites_typees"].get("LOC", []) + triplets["entites_typees"].get("GPE", []))
        lieu_uris_fake = {l: True for l in lieux_set}
        for s, v, o in triplets["relations_svo"]:
            subj_txt = meilleur_texte_mention(s)
            obj_txt = meilleur_texte_mention(o)
            vlemma = normaliser_predicat(v, obj_txt, lieu_uris_fake)
            print(f" • {subj_txt} --[{vlemma}]--> {obj_txt}")

    print("\n[4/5] Construction du graphe RDF...")
    g = construire_graphe_rdf(triplets)
    print(f" ✓ {len(g)} triplets RDF générés")

    print("\n[5/5] Sauvegarde et visualisation...")
    g.serialize("graph_ameliore.ttl", format="turtle")
    print(" ✓ Graphe sauvegardé dans 'graph_ameliore.ttl'")

    visualiser_rdf_graphviz(g, output_file="graph_rdf_ameliore", out_format="svg")
    print(" ✓ Visualisation générée: 'graph_rdf_ameliore.svg'")
