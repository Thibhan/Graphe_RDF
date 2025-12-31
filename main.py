from rdflib import Graph, Namespace, Literal, URIRef
from rdflib.namespace import RDF, RDFS
from Transform_Text_Bruit import annoter_texte
from Rdf import extraire_triplets_complets
from vis import visualiser_rdf_graphviz


EX = Namespace("http://projetextract.org/")
SCHEMA = Namespace("http://schema.org/")


def nettoyer_nom(nom: str) -> str:
    """Nettoie un nom pour créer une URI valide."""
    return nom.strip().replace(" ", "_").replace("'", "").replace("-", "_")


def construire_graphe_rdf(triplets_extraits):
    """
    Construit un graphe RDF à partir des triplets extraits par spaCy.
    Version améliorée avec normalisation et rôles multiples.
    """
    g = Graph()
    g.bind("ex", EX)
    g.bind("schema", SCHEMA)
    g.bind("rdfs", RDFS)
    
    # Dictionnaires pour stocker les URIs
    person_uris = {}
    lieu_uris = {}
    org_uris = {}
    
    # Récupérer la normalisation des personnes
    normalisation = triplets_extraits.get("normalisation_personnes", {})
    entites = triplets_extraits["entites_typees"]
    roles = triplets_extraits["roles"]
    
    # 1. Ajouter les personnes avec leurs rôles et nationalités
    if "PERSON" in entites or "PER" in entites:
        personnes = entites.get("PERSON", []) + entites.get("PER", [])
        personnes_vues = set()  # Pour éviter les doublons après normalisation
        
        for nom in set(personnes):
            nom_propre = nom.strip()
            
            # Utiliser le nom normalisé si disponible
            nom_final = normalisation.get(nom_propre, nom_propre)
            
            # Éviter de créer plusieurs fois la même entité normalisée
            if nom_final in personnes_vues:
                # Juste créer le mapping pour les variantes
                if nom_propre != nom_final:
                    person_uris[nom_propre] = person_uris[nom_final]
                continue
            
            personnes_vues.add(nom_final)
            uri = EX[nettoyer_nom(nom_final)]
            
            # Mapper toutes les variantes vers la même URI
            person_uris[nom_propre] = uri
            if nom_final != nom_propre:
                person_uris[nom_final] = uri
            
            g.add((uri, RDF.type, SCHEMA.Person))
            g.add((uri, SCHEMA.name, Literal(nom_final)))
            
            # Ajouter TOUS les rôles (roles est maintenant un dict de listes)
            roles_liste = roles.get(nom_final, []) + roles.get(nom_propre, [])
            for role in roles_liste:
                if role.startswith("nationalité:"):
                    # Extraire la nationalité
                    nat = role.split(":", 1)[1]
                    g.add((uri, EX.nationality, Literal(nat)))
                else:
                    g.add((uri, SCHEMA.jobTitle, Literal(role)))
    
    # 2. Ajouter les lieux
    if "LOC" in entites or "GPE" in entites:
        lieux = entites.get("LOC", []) + entites.get("GPE", [])
        for nom in set(lieux):
            nom_propre = nom.strip()
            uri = EX[nettoyer_nom(nom_propre)]
            lieu_uris[nom_propre] = uri
            
            g.add((uri, RDF.type, SCHEMA.Place))
            g.add((uri, SCHEMA.name, Literal(nom_propre)))
    
    # 3. Ajouter les organisations
    if "ORG" in entites:
        for nom_org in set(entites["ORG"]):
            nom_propre = nom_org.strip()
            uri = EX[nettoyer_nom(nom_propre)]
            org_uris[nom_propre] = uri
            
            g.add((uri, RDF.type, SCHEMA.Organization))
            g.add((uri, SCHEMA.name, Literal(nom_propre)))
    
    # 4. Ajouter les relations personne -> lieu (basées sur l'analyse contextuelle)
    localisations = triplets_extraits["localisations"]
    for personne, lieux in localisations.items():
        # Récupérer l'URI de la personne (avec normalisation)
        pers_uri = person_uris.get(personne)
        if not pers_uri:
            # Essayer avec la version normalisée
            nom_norm = normalisation.get(personne, personne)
            pers_uri = person_uris.get(nom_norm)
        
        if pers_uri:
            for lieu in lieux:
                if lieu in lieu_uris:
                    lieu_uri = lieu_uris[lieu]
                    g.add((pers_uri, EX.associatedWith, lieu_uri))
    
    # 5. Ajouter les relations SVO (Sujet-Verbe-Objet)
    relations_svo = triplets_extraits["relations_svo"]
    for sujet_tok, verbe_tok, objet_tok in relations_svo:
        sujet_text = sujet_tok.text.strip()
        objet_text = objet_tok.text.strip()
        verbe = verbe_tok.lemma_
        
        # Chercher les URIs correspondantes (personnes, lieux ou organisations)
        sujet_uri = (person_uris.get(sujet_text) or 
                     lieu_uris.get(sujet_text) or 
                     org_uris.get(sujet_text))
        
        objet_uri = (person_uris.get(objet_text) or 
                     lieu_uris.get(objet_text) or 
                     org_uris.get(objet_text))
        
        if sujet_uri and objet_uri:
            # Créer une propriété basée sur le verbe
            predicat_uri = EX[nettoyer_nom(verbe)]
            g.add((sujet_uri, predicat_uri, objet_uri))
            
            # Ajouter un label pour le prédicat
            g.add((predicat_uri, RDFS.label, Literal(verbe)))
    
    # 6. Ajouter les événements temporels si disponibles
    dates_evenements = triplets_extraits.get("dates_evenements", [])
    for i, (date, contexte) in enumerate(dates_evenements):
        event_uri = EX[f"Event_{i+1}"]
        g.add((event_uri, RDF.type, SCHEMA.Event))
        g.add((event_uri, SCHEMA.startDate, Literal(date)))
        g.add((event_uri, SCHEMA.description, Literal(contexte[:200])))  # Limiter la longueur
    
    return g


def afficher_statistiques(triplets):
    """
    Affiche des statistiques sur les triplets extraits.
    """
    print("\n" + "="*60)
    print("STATISTIQUES D'EXTRACTION")
    print("="*60)
    
    # Relations SVO
    nb_svo = len(triplets["relations_svo"])
    print(f"\n✓ Relations SVO extraites: {nb_svo}")
    
    # Rôles
    nb_roles = sum(len(r) for r in triplets["roles"].values())
    print(f"✓ Rôles/professions extraits: {nb_roles}")
    
    # Localisations
    nb_loc = sum(len(lieux) for lieux in triplets["localisations"].values())
    print(f"✓ Relations géographiques: {nb_loc}")
    
    # Normalisation
    nb_norm = len(triplets.get("normalisation_personnes", {}))
    print(f"✓ Entités normalisées: {nb_norm}")
    
    # Entités par type
    print(f"\n✓ Entités par type:")
    for type_ent, liste in triplets["entites_typees"].items():
        print(f"  - {type_ent}: {len(set(liste))} uniques")


if __name__ == "__main__":
    texte = """
    La semaine dernière à Bruxelles, le ministre français Jean-Claude Dupont a rencontré
    sa homologue allemande Angela Hoffmann ainsi que le diplomate marocain Youssef El-Fassi
    lors d'une conférence sur le climat. Pendant ce temps, à Tokyo, la scientifique
    japonaise Yuki Tanaka présentait ses recherches sur l'intelligence artificielle devant
    un public composé notamment du chercheur américain Robert Williams et de la professeure
    chinoise Li Wei, venue spécialement de Shanghai pour l'occasion.
    
    Le lendemain, Jean-Claude s'est envolé pour New York où il devait retrouver son ancien
    collègue Carlos Mendoza, maintenant établi à Buenos Aires mais de passage aux États-Unis.
    Ensemble, ils ont visité les bureaux de l'ONU et rencontré l'ambassadrice indienne
    Priya Sharma ainsi que le représentant nigérian Chukwuma Okonkwo.
    
    Angela, de son côté, est retournée à Berlin avant de partir pour Stockholm où l'attendait
    son ami d'enfance Lars Eriksson. Ils ont ensuite pris le train pour Copenhague afin
    d'assister au mariage de leur ancienne camarade d'université, la designer danoise
    Sophie Nielsen, qui épousait le musicien brésilien Paulo Santos, récemment installé
    à Rio de Janeiro.
    """
    
    print("="*60)
    print("EXTRACTION DE TRIPLETS RDF DEPUIS TEXTE NATUREL")
    print("="*60)
    
    print("\n[1/4] Annotation du texte avec spaCy...")
    doc = annoter_texte(texte)
    print(f"      ✓ {len(doc)} tokens analysés")
    print(f"      ✓ {len(list(doc.sents))} phrases détectées")
    print(f"      ✓ {len(doc.ents)} entités nommées trouvées")
    
    print("\n[2/4] Extraction des triplets...")
    triplets = extraire_triplets_complets(doc)
    
    # Afficher les détails de l'extraction
    print("\n--- Relations Sujet-Verbe-Objet ---")
    if triplets["relations_svo"]:
        for s, v, o in triplets["relations_svo"][:10]:  # Limiter à 10 pour la lisibilité
            print(f"  • {s.text} --[{v.lemma_}]--> {o.text}")
        if len(triplets["relations_svo"]) > 10:
            print(f"  ... et {len(triplets['relations_svo']) - 10} autres")
    else:
        print("  (aucune relation SVO détectée)")
    
    print("\n--- Rôles et Professions ---")
    if triplets["roles"]:
        for personne, roles_liste in triplets["roles"].items():
            print(f"  • {personne}: {', '.join(roles_liste)}")
    else:
        print("  (aucun rôle détecté)")
    
    print("\n--- Relations Géographiques ---")
    if triplets["localisations"]:
        for personne, lieux in triplets["localisations"].items():
            print(f"  • {personne} → {', '.join(lieux)}")
    else:
        print("  (aucune relation géographique détectée)")
    
    print("\n--- Normalisation des Entités ---")
    if triplets.get("normalisation_personnes"):
        for court, long in triplets["normalisation_personnes"].items():
            print(f"  • '{court}' → '{long}'")
    else:
        print("  (aucune normalisation nécessaire)")
    
    # Afficher les statistiques
    afficher_statistiques(triplets)
    
    print("\n[3/4] Construction du graphe RDF...")
    g = construire_graphe_rdf(triplets)
    print(f"      ✓ {len(g)} triplets RDF générés")
    
    print("\n[4/4] Sauvegarde et visualisation...")
    
    # Afficher un aperçu du graphe Turtle
    print("\n--- Aperçu du graphe (format Turtle) ---")
    turtle_output = g.serialize(format="turtle")
    lines = turtle_output.split('\n')
    preview_lines = [l for l in lines if l.strip() and not l.strip().startswith('@')][:20]
    print('\n'.join(preview_lines))
    if len(preview_lines) == 20:
        print("...")
    
    # Sauvegarde
    g.serialize("graph_ameliore.ttl", format="turtle")
    print(f"\n      ✓ Graphe sauvegardé dans 'graph_ameliore.ttl'")
    
    # Visualisation
    try:
        visualiser_rdf_graphviz(g, output_file="graph_rdf_ameliore")
        print(f"      ✓ Visualisation générée: 'graph_rdf_ameliore.pdf'")
    except Exception as e:
        print(f"      ⚠ Erreur lors de la visualisation: {e}")
    
    print("\n" + "="*60)
    print("EXTRACTION TERMINÉE AVEC SUCCÈS!")
    print("="*60)
    print(f"\nFichiers générés:")
    print(f"  • graph_ameliore.ttl (graphe RDF)")
    print(f"  • graph_rdf_ameliore.pdf (visualisation)")
    print()
