from __future__ import annotations

from typing import Dict, Tuple, List
from collections import Counter

from rdflib import Graph, URIRef, Namespace
from rdflib.namespace import RDF

SCHEMA = Namespace("http://schema.org/")
EX = Namespace("http://projetextract.org/")

# --- Mapping des types Schema.org (ÉTENDU POUR LE MÉDICAL) ---
TYPE_LABELS = {
    # Types généraux
    SCHEMA.Person: "Person",
    SCHEMA.Organization: "Organization",
    SCHEMA.Place: "Place",
    SCHEMA.Country: "Country",
    SCHEMA.Thing: "Thing",
    # Types médicaux
    SCHEMA.Hospital: "Hospital",
    SCHEMA.Drug: "Drug",
    SCHEMA.MedicalCondition: "MedicalCondition",
    SCHEMA.MedicalTherapy: "MedicalTherapy",
    SCHEMA.MedicalProcedure: "MedicalProcedure",
}

# Ordre de priorité (du plus spécifique au plus général)
TYPE_PRIORITY = [
    # Médical en premier (plus spécifique)
    SCHEMA.Drug,
    SCHEMA.MedicalCondition,
    SCHEMA.Hospital,
    SCHEMA.MedicalTherapy,
    SCHEMA.MedicalProcedure,
    # Ensuite types généraux
    SCHEMA.Person,
    SCHEMA.Organization,
    SCHEMA.Country,
    SCHEMA.Place,
    SCHEMA.Thing,
]


def get_main_type_label(g: Graph, s: URIRef) -> str:
    """Retourne un label de type simplifié basé sur RDF.type et TYPE_PRIORITY."""
    types = list(g.objects(s, RDF.type))
    if not types:
        return "Unknown"
    for t in TYPE_PRIORITY:
        if t in types:
            return TYPE_LABELS.get(t, "Unknown")
    for t in types:
        if t in TYPE_LABELS:
            return TYPE_LABELS[t]
    return "Unknown"


def load_graph(path: str) -> Graph:
    g = Graph()
    g.parse(path, format="turtle")
    return g


def evaluate_types(
    gold_graph: Graph,
    pred_graph: Graph,
) -> Tuple[float, Dict[Tuple[str, str], int]]:
    """Compare les types des ressources communes entre gold et prédiction."""
    confusion = Counter()
    total = 0
    correct = 0

    gold_subjects = {
        s for s in gold_graph.subjects()
        if isinstance(s, URIRef) and str(s).startswith(str(EX))
    }
    pred_subjects = {
        s for s in pred_graph.subjects()
        if isinstance(s, URIRef) and str(s).startswith(str(EX))
    }
    common_subjects = gold_subjects & pred_subjects

    for s in common_subjects:
        gold_label = get_main_type_label(gold_graph, s)
        pred_label = get_main_type_label(pred_graph, s)
        confusion[(gold_label, pred_label)] += 1
        total += 1
        if gold_label == pred_label:
            correct += 1

    accuracy = correct / total if total > 0 else 0.0
    return accuracy, dict(confusion)


def print_confusion_matrix(confusion: Dict[Tuple[str, str], int]) -> None:
    """Affiche une matrice de confusion simple."""
    labels = sorted({g for (g, _) in confusion.keys()} | {p for (_, p) in confusion.keys()})
    if not labels:
        print("Aucune donnée pour la matrice de confusion.")
        return

    print("\nMatrice de confusion (gold en lignes, prédiction en colonnes):")
    print(" " * 20 + " ".join(f"{lbl:>15}" for lbl in labels))
    for gold_lbl in labels:
        row_counts = []
        for pred_lbl in labels:
            row_counts.append(confusion.get((gold_lbl, pred_lbl), 0))
        row_str = " ".join(f"{c:>15}" for c in row_counts)
        print(f"{gold_lbl:>20} {row_str}")


def compute_precision_recall_f1(confusion: Dict[Tuple[str, str], int], label: str) -> Dict[str, float]:
    """Calcule précision, rappel et F1 pour un label donné."""
    tp = confusion.get((label, label), 0)
    fp = sum(confusion.get((gold, label), 0) for gold in set(g for g, _ in confusion.keys()) if gold != label)
    fn = sum(confusion.get((label, pred), 0) for pred in set(p for _, p in confusion.keys()) if pred != label)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def print_detailed_metrics(confusion: Dict[Tuple[str, str], int]) -> None:
    """Affiche précision/rappel/F1 par classe + macro moyenne."""
    labels = sorted({g for (g, _) in confusion.keys()} | {p for (_, p) in confusion.keys()})
    print("\n" + "=" * 80)
    print("MÉTRIQUES DÉTAILLÉES PAR CLASSE")
    print("=" * 80)
    print(f"{'Classe':<20} {'Précision':>12} {'Rappel':>12} {'F1-Score':>12}")
    print("-" * 80)

    all_metrics: Dict[str, Dict[str, float]] = {}
    for label in labels:
        metrics = compute_precision_recall_f1(confusion, label)
        all_metrics[label] = metrics
        print(f"{label:<20} {metrics['precision']:>12.3f} {metrics['recall']:>12.3f} {metrics['f1']:>12.3f}")

    avg_precision = sum(m["precision"] for m in all_metrics.values()) / len(all_metrics)
    avg_recall = sum(m["recall"] for m in all_metrics.values()) / len(all_metrics)
    avg_f1 = sum(m["f1"] for m in all_metrics.values()) / len(all_metrics)

    print("-" * 80)
    print(f"{'MACRO MOYENNE':<20} {avg_precision:>12.3f} {avg_recall:>12.3f} {avg_f1:>12.3f}")
    print("=" * 80)


def compute_coverage_metrics(gold_graph, pred_graph):
    """Calcule la couverture : combien d'entités du gold sont prédites."""
    gold_subjects = {
        s for s in gold_graph.subjects()
        if isinstance(s, URIRef) and str(s).startswith(str(EX))
    }
    pred_subjects = {
        s for s in pred_graph.subjects()
        if isinstance(s, URIRef) and str(s).startswith(str(EX))
    }

    common = gold_subjects & pred_subjects
    only_gold = gold_subjects - pred_subjects
    only_pred = pred_subjects - gold_subjects

    recall = len(common) / len(gold_subjects) if gold_subjects else 0
    precision = len(common) / len(pred_subjects) if pred_subjects else 0

    return {
        "gold_total": len(gold_subjects),
        "pred_total": len(pred_subjects),
        "common": len(common),
        "only_gold": len(only_gold),
        "only_pred": len(only_pred),
        "recall": recall,
        "precision": precision,
    }


def lister_entites_uniques(graph: Graph, other_graph: Graph, titre: str):
    """Affiche les entités EX présentes uniquement dans graph."""
    gold_subjects = {
        s for s in graph.subjects()
        if isinstance(s, URIRef) and str(s).startswith(str(EX))
    }
    other_subjects = {
        s for s in other_graph.subjects()
        if isinstance(s, URIRef) and str(s).startswith(str(EX))
    }
    only = gold_subjects - other_subjects
    print(f"\n--- {titre} ({len(only)}) ---")
    for s in sorted(only, key=str):
        label = next(graph.objects(s, SCHEMA.name), None)
        print(f"{s}  |  {label}")


if __name__ == "__main__":
    gold_path = "ground_truth.ttl"
    pred_path = "graph_final.ttl"

    print(f"Chargement du graphe gold : {gold_path}")
    gold_g = load_graph(gold_path)
    print(f"Chargement du graphe prédit : {pred_path}")
    pred_g = load_graph(pred_path)

    print("\n" + "=" * 80)
    print("ÉVALUATION COMPLÈTE DES GRAPHES RDF")
    print("=" * 80)

    # Couverture
    coverage = compute_coverage_metrics(gold_g, pred_g)
    print(f"\n📊 COUVERTURE DES ENTITÉS:")
    print(f"   Gold: {coverage['gold_total']} entités")
    print(f"   Pred: {coverage['pred_total']} entités")
    print(f"   Communes: {coverage['common']} entités")
    print(f"   Manquantes (dans gold, pas dans pred): {coverage['only_gold']}")
    print(f"   En trop (dans pred, pas dans gold): {coverage['only_pred']}")
    print()
    print(f"   📈 Recall (couverture du gold): {coverage['recall']:.1%}")
    print(f"   📈 Precision (entités prédites utiles): {coverage['precision']:.1%}")

    # Liste des entités uniques
    lister_entites_uniques(gold_g, pred_g, "Entités uniquement dans le GOLD")
    lister_entites_uniques(pred_g, gold_g, "Entités uniquement dans le PRED")

    # Accuracy sur les types
    accuracy, confusion = evaluate_types(gold_g, pred_g)
    print(f"\n🎯 ACCURACY SUR LES TYPES:")
    print(f"   {accuracy:.1%} ({coverage['common']} entités comparées)")
    if coverage["common"] < coverage["gold_total"] * 0.5:
        print(f"   ⚠ ATTENTION: Seulement {coverage['common']}/{coverage['gold_total']} entités comparées!")
        print(f"   → Accuracy non représentative car {coverage['only_gold']} entités manquantes")

    print_confusion_matrix(confusion)
    print_detailed_metrics(confusion)
