#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Évaluation d'une pipeline d'extraction RDF par rapport à un gold standard.

Métriques :
- Entités (style NER) : Precision / Recall / F1 sur (URI, type)
- Accuracy des types sur entités communes
- Triplets (s, p, o) : Precision / Recall / F1
"""

from rdflib import Graph, RDF
from rdflib.namespace import RDFS
from collections import defaultdict, Counter

GOLD_FILE = "ground_truth.ttl"
PRED_FILE = "graph_final.ttl"

# Types "hauts niveaux" pour l'éval
TYPE_ORG = "Organization"
TYPE_PER = "Person"
TYPE_PLACE = "Place"
TYPE_UNKNOWN = "Unknown"


def load_graph(path: str) -> Graph:
    g = Graph()
    g.parse(path, format="turtle")
    return g


def simplify_type_uri(uri) -> str:
    """
    Transforme un URI de type en étiquette lisible (Organization, Person, Place, Unknown).
    À adapter si tu utilises d'autres vocabulaires.
    """
    if uri is None:
        return TYPE_UNKNOWN
    u = str(uri)
    # Ex: .../Organization, .../Person, .../Place, ...
    tail = u.split("/")[-1].split("#")[-1]
    if "Organization" in tail:
        return TYPE_ORG
    if "Person" in tail:
        return TYPE_PER
    if "Place" in tail or "Country" in tail:
        return TYPE_PLACE
    return TYPE_UNKNOWN


def extract_entities_with_types(g: Graph):
    """
    Retourne:
      entities: dict[uri] -> type_simplifie
      labels:   dict[uri] -> label ou name (pour debug)
    """
    entities = {}
    labels = {}

    # Chercher tous les triples (s, rdf:type, o)
    for s, p, o in g.triples((None, RDF.type, None)):
        t = simplify_type_uri(o)
        entities[s] = t

    # Récupérer les labels / schema:name pour info
    for s, p, o in g.triples((None, None, None)):
        if p == RDFS.label:
            labels.setdefault(s, str(o))
        # schema:name (URI exacte dépend de ton code, ici on teste par suffixe)
        if str(p).endswith("/name"):
            labels.setdefault(s, str(o))

    return entities, labels


def precision_recall_f1(tp: int, fp: int, fn: int):
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    if prec + rec == 0:
        f1 = 0.0
    else:
        f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1


def eval_entities(entities_gold, entities_pred):
    """
    Évaluation style NER sur les entités (URI + type).
    - Une entité correcte = même URI et même type.
    """
    gold_uris = set(entities_gold.keys())
    pred_uris = set(entities_pred.keys())

    common_uris = gold_uris & pred_uris

    # TP = URI commune + type correct
    tp = 0
    for uri in common_uris:
        if entities_gold[uri] == entities_pred[uri]:
            tp += 1

    # FP = tout ce qui est prédit et n'est pas correct
    #  -> URIs prédites mais pas dans gold + URIs communes avec type faux
    fp = 0
    for uri in pred_uris:
        if uri not in gold_uris:
            fp += 1
        else:
            if entities_gold[uri] != entities_pred[uri]:
                fp += 1

    # FN = entités dans le gold sans prédiction correcte
    # -> URIs du gold non prédites + URIs communes avec type faux
    fn = 0
    for uri in gold_uris:
        if uri not in pred_uris:
            fn += 1
        else:
            if entities_gold[uri] != entities_pred[uri]:
                fn += 1

    prec, rec, f1 = precision_recall_f1(tp, fp, fn)
    return prec, rec, f1, common_uris


def accuracy_type_on_common(common_uris, entities_gold, entities_pred):
    """
    Accuracy du type sur les entités communes (URI présentes dans les deux graphes).
    """
    if not common_uris:
        return 0.0
    correct = 0
    total = 0
    for uri in common_uris:
        t_gold = entities_gold.get(uri, TYPE_UNKNOWN)
        t_pred = entities_pred.get(uri, TYPE_UNKNOWN)
        if t_gold == t_pred:
            correct += 1
        total += 1
    return correct / total if total > 0 else 0.0


def extract_relation_triplets(g: Graph, base_ns: str = "http://projetextract.org/"):
    """
    Extrait les triplets de relations (s, p, o) dans le namespace ex:
    On considère p dans base_ns comme des relations sémantiques (coordonner, suivre, etc.).
    """
    rel_triplets = set()
    for s, p, o in g.triples((None, None, None)):
        # on filtre uniquement les prédicats dans le namespace ex:
        if not str(p).startswith(base_ns):
            continue
        # on peut aussi filtrer pour éviter rdf:type, rdfs:label, schema:name, etc.
        if p == RDF.type:
            continue
        if p == RDFS.label:
            continue
        if str(p).endswith("/name"):
            continue
        rel_triplets.add((s, p, o))
    return rel_triplets


def eval_triplets(triplets_gold, triplets_pred):
    """
    F1 sur les triplets (s, p, o).
    """
    tp = len(triplets_gold & triplets_pred)
    fp = len(triplets_pred - triplets_gold)
    fn = len(triplets_gold - triplets_pred)
    return precision_recall_f1(tp, fp, fn)


def main():
    print("Chargement du graphe gold :", GOLD_FILE)
    g_gold = load_graph(GOLD_FILE)
    print("Chargement du graphe prédit :", PRED_FILE)
    g_pred = load_graph(PRED_FILE)

    print("\n" + "=" * 80)
    print("ÉVALUATION NIVEAU ENTITÉS (style NER)")
    print("=" * 80)

    entities_gold, labels_gold = extract_entities_with_types(g_gold)
    entities_pred, labels_pred = extract_entities_with_types(g_pred)

    prec_ent, rec_ent, f1_ent, common_uris = eval_entities(entities_gold, entities_pred)
    acc_types_common = accuracy_type_on_common(common_uris, entities_gold, entities_pred)

    print(f"Nombre d'entités (gold) : {len(entities_gold)}")
    print(f"Nombre d'entités (pred) : {len(entities_pred)}")
    print(f"URI communes           : {len(common_uris)}\n")

    print(f"Precision entités : {prec_ent*100:.1f} %")
    print(f"Recall entités    : {rec_ent*100:.1f} %")
    print(f"F1 entités        : {f1_ent*100:.1f} %\n")

    print(f"Accuracy type sur entités communes : {acc_types_common*100:.1f} %\n")

    # Optionnel : liste des URIs mal typées sur les communes
    mal_typees = []
    for uri in common_uris:
        tg = entities_gold[uri]
        tp = entities_pred[uri]
        if tg != tp:
            mal_typees.append((uri, tg, tp))
    if mal_typees:
        print("--- Entités communes mal typées ---")
        for uri, tg, tp in mal_typees:
            print(f"{uri} | gold={tg} / pred={tp}")
        print()

    print("=" * 80)
    print("ÉVALUATION NIVEAU TRIPLETS (s, p, o)")
    print("=" * 80)

    trip_gold = extract_relation_triplets(g_gold, base_ns="http://projetextract.org/")
    trip_pred = extract_relation_triplets(g_pred, base_ns="http://projetextract.org/")

    print(f"Triplets (gold) : {len(trip_gold)}")
    print(f"Triplets (pred) : {len(trip_pred)}")

    prec_tr, rec_tr, f1_tr = eval_triplets(trip_gold, trip_pred)

    print(f"\nPrecision triplets : {prec_tr*100:.1f} %")
    print(f"Recall triplets    : {rec_tr*100:.1f} %")
    print(f"F1 triplets        : {f1_tr*100:.1f} %\n")

    # Optionnel : diagnostics
    only_gold = trip_gold - trip_pred
    only_pred = trip_pred - trip_gold

    if only_gold:
        print("--- Triplets manquants (gold, pas dans pred) ---")
        for s, p, o in list(only_gold)[:20]:
            print(s, p, o)
        if len(only_gold) > 20:
            print(f"... ({len(only_gold) - 20} supplémentaires)\n")

    if only_pred:
        print("--- Triplets en trop (pred, pas dans gold) ---")
        for s, p, o in list(only_pred)[:20]:
            print(s, p, o)
        if len(only_pred) > 20:
            print(f"... ({len(only_pred) - 20} supplémentaires)\n")


if __name__ == "__main__":
    main()
